"""Train one fresh LoRA variant on one bottleneck from each ResNet stage."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ...conv_lora import get_named_lora_modules
from ...online_hpsr import (
    _normalize_imagenet,
    _synthetic_transform,
    capture_rng_state,
    restore_rng_state,
    seed_all,
)
from ...synthetic_dataset import SyntheticClassDataset
from ..targets import STAGE_BLOCKS, block_target_names

if TYPE_CHECKING:
    from .variant_only.hpsr_aligned.model_layer_strategies import (
        ModelLayerStrategy,
        RefreshLayerSelection,
    )


@dataclass(frozen=True)
class BatchDiversityMetrics:
    clean_disagreement: float
    adversarial_disagreement: float
    clean_js: float
    adversarial_js: float
    base_clean_pseudo_accuracy: float
    variant_clean_pseudo_accuracy: float
    base_adversarial_pseudo_accuracy: float
    variant_adversarial_pseudo_accuracy: float
    base_clean_folder_accuracy: float
    variant_clean_folder_accuracy: float


@dataclass(frozen=True)
class MultiRefreshMetrics:
    refresh_index: int
    active_blocks: tuple[str, ...]
    target_names: tuple[str, ...]
    active_parameters: int
    relative_updates: dict[str, float]
    clean_loss: float
    adversarial_loss: float
    total_loss: float
    train: BatchDiversityMetrics
    probe: BatchDiversityMetrics | None


def _js_divergence(first_logits: torch.Tensor, second_logits: torch.Tensor) -> float:
    first_log = F.log_softmax(first_logits, dim=1)
    second_log = F.log_softmax(second_logits, dim=1)
    first = first_log.exp()
    second = second_log.exp()
    mixture = 0.5 * (first + second)
    mixture_log = torch.log(mixture.clamp_min(1e-12))
    value = 0.5 * (
        (first * (first_log - mixture_log)).sum(dim=1)
        + (second * (second_log - mixture_log)).sum(dim=1)
    )
    return float(value.mean().item())


def _batch_metrics(
    base_clean: torch.Tensor,
    base_adversarial: torch.Tensor,
    variant_clean: torch.Tensor,
    variant_adversarial: torch.Tensor,
    folder_labels: torch.Tensor,
) -> BatchDiversityMetrics:
    pseudo_labels = base_clean.argmax(dim=1)
    base_clean_predictions = pseudo_labels
    base_adversarial_predictions = base_adversarial.argmax(dim=1)
    variant_clean_predictions = variant_clean.argmax(dim=1)
    variant_adversarial_predictions = variant_adversarial.argmax(dim=1)

    def mean_equal(first: torch.Tensor, second: torch.Tensor) -> float:
        return float(first.eq(second).float().mean().item())

    return BatchDiversityMetrics(
        clean_disagreement=1.0
        - mean_equal(base_clean_predictions, variant_clean_predictions),
        adversarial_disagreement=1.0
        - mean_equal(base_adversarial_predictions, variant_adversarial_predictions),
        clean_js=_js_divergence(base_clean, variant_clean),
        adversarial_js=_js_divergence(base_adversarial, variant_adversarial),
        base_clean_pseudo_accuracy=1.0,
        variant_clean_pseudo_accuracy=mean_equal(
            variant_clean_predictions, pseudo_labels
        ),
        base_adversarial_pseudo_accuracy=mean_equal(
            base_adversarial_predictions, pseudo_labels
        ),
        variant_adversarial_pseudo_accuracy=mean_equal(
            variant_adversarial_predictions, pseudo_labels
        ),
        base_clean_folder_accuracy=mean_equal(base_clean_predictions, folder_labels),
        variant_clean_folder_accuracy=mean_equal(
            variant_clean_predictions, folder_labels
        ),
    )


class DynamicMultiBottleneckTrainer:
    """Refresh three LoRA bottlenecks while preserving HPSR's RNG stream."""

    def __init__(
        self,
        base_model: nn.Module,
        variant_model: nn.Module,
        all_target_names: list[str],
        data_root: str | Path,
        device: torch.device,
        seed: int,
        batch_size: int,
        inner_steps: int,
        learning_rate: float,
        weight_decay: float,
        clean_weight: float,
        adversarial_weight: float,
        val_fraction: float = 0.2,
        probe_batch_size: int = 64,
        probe_interval: int = 10,
        selection_strategy: ModelLayerStrategy | None = None,
    ) -> None:
        if batch_size <= 0 or inner_steps <= 0:
            raise ValueError("LoRA batch size and inner steps must be positive")
        if probe_batch_size <= 0 or probe_interval <= 0:
            raise ValueError("Probe batch size and interval must be positive")
        if learning_rate <= 0:
            raise ValueError("LoRA learning rate must be positive")
        if clean_weight < 0 or adversarial_weight < 0:
            raise ValueError("LoRA loss weights must be non-negative")
        weight_sum = clean_weight + adversarial_weight
        if weight_sum <= 0:
            raise ValueError("At least one LoRA loss weight must be positive")

        self.base_model = base_model
        self.variant_model = variant_model
        self.all_target_names = list(all_target_names)
        self.selection_strategy = selection_strategy
        self.active_selection: RefreshLayerSelection | None = None
        if selection_strategy is not None:
            if tuple(self.all_target_names) != selection_strategy.registered_target_names:
                raise ValueError("Registered LoRA targets do not match the selection strategy")
        self.device = device
        self.inner_steps = int(inner_steps)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.clean_weight = float(clean_weight) / weight_sum
        self.adversarial_weight = float(adversarial_weight) / weight_sum
        self.probe_interval = int(probe_interval)
        self.refresh_index = 0
        self.active_blocks: list[tuple[str, int]] = []
        self.active_target_names: list[str] = []
        self._block_decks: dict[str, list[int]] = {
            stage: [] for stage in STAGE_BLOCKS
        }
        self._last_block: dict[str, int | None] = {
            stage: None for stage in STAGE_BLOCKS
        }

        train_dataset = SyntheticClassDataset(
            data_root,
            split="train",
            transform=_synthetic_transform(),
            val_fraction=val_fraction,
            split_seed=seed,
        )
        self.dataset_summary = train_dataset.summary()
        self.loader_generator = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=self.loader_generator,
            num_workers=0,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        self.loader_iterator = iter(self.loader)

        # Cache one held-out synthetic probe once. It is never used by the
        # optimizer, and every later variant is evaluated on exactly these
        # pixels and folder labels.
        hpsr_state = capture_rng_state()
        seed_all(seed)
        probe_dataset = SyntheticClassDataset(
            data_root,
            split="val",
            transform=_synthetic_transform(),
            val_fraction=val_fraction,
            split_seed=seed,
        )
        probe_loader = DataLoader(
            probe_dataset,
            batch_size=min(probe_batch_size, len(probe_dataset)),
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + 1),
            num_workers=0,
            drop_last=False,
        )
        self.probe_pixels, self.probe_folder_labels = next(iter(probe_loader))
        self.probe_summary = probe_dataset.summary()
        self.lora_rng_state = capture_rng_state()
        restore_rng_state(hpsr_state)

        modules = get_named_lora_modules(self.variant_model, self.all_target_names)
        for module in modules.values():
            module.enabled = False
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)

    def _next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            return next(self.loader_iterator)
        except StopIteration:
            self.loader_iterator = iter(self.loader)
            return next(self.loader_iterator)

    def _draw_one_per_stage(self) -> list[tuple[str, int]]:#选择三个bottleneck
        selected: list[tuple[str, int]] = []
        for stage, eligible_blocks in STAGE_BLOCKS.items():
            if not self._block_decks[stage]:
                self._block_decks[stage] = list(eligible_blocks)
                random.shuffle(self._block_decks[stage])
            block_index = self._block_decks[stage].pop()
            if (
                block_index == self._last_block[stage]
                and self._block_decks[stage]
            ):
                other_index = self._block_decks[stage].pop()
                self._block_decks[stage].append(block_index)
                block_index = other_index
            self._last_block[stage] = block_index
            selected.append((stage, block_index))
        return selected

    def _activate_fresh_blocks(self) -> list[nn.Parameter]:#先关闭所有旧 LoRA，再从 layer1/layer2/layer3 各选择一个新 bottleneck，重新初始化这三个 bottleneck 的 LoRA，并返回给优化器
        modules = get_named_lora_modules(self.variant_model, self.all_target_names)
        for module in modules.values():
            module.enabled = False
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)
            module.lora_A.grad = None
            module.lora_B.grad = None

        if self.selection_strategy is None:
            self.active_blocks = self._draw_one_per_stage()
            self.active_target_names = [#生成这三个 bottleneck 对应的卷积层名称列表。
                target
                for stage, block_index in self.active_blocks
                for target in block_target_names(stage, block_index)
            ]
        else:
            # Runs inside refresh()'s isolated LoRA RNG stream.
            self.active_selection = self.selection_strategy.select_for_refresh()
            self.active_target_names = list(self.active_selection.target_names)
        active_modules = get_named_lora_modules(
            self.variant_model, self.active_target_names
        )#重新初始化新 LoRA
        parameters: list[nn.Parameter] = []
        for module in active_modules.values():
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
            module.enabled = True
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
            parameters.extend((module.lora_A, module.lora_B))
        return parameters

    def _relative_updates(self) -> dict[str, float]:
        if self.selection_strategy is not None:
            return self._strategy_relative_updates()
        result: dict[str, float] = {}
        for stage, block_index in self.active_blocks:
            block_name = f"{stage}.{block_index}"
            modules = get_named_lora_modules(
                self.variant_model, block_target_names(stage, block_index)
            )
            update_squared = 0.0
            base_squared = 0.0
            for target_name, adapter in modules.items():
                conv = self.variant_model.get_submodule(target_name)
                base_weight = conv.parametrizations.weight.original
                update = adapter.scaling * (adapter.lora_B @ adapter.lora_A)
                update_squared += float(update.detach().square().sum().item())
                base_squared += float(base_weight.detach().square().sum().item())
            result[block_name] = math.sqrt(update_squared) / (
                math.sqrt(base_squared) + 1e-12
            )
        return result

    def _strategy_relative_updates(self) -> dict[str, float]:
        """Measure ||LoRA weight update|| / ||base weight|| per active unit."""

        if self.active_selection is None:
            raise RuntimeError("Select active LoRA layers before measuring updates")
        result: dict[str, float] = {}
        for unit_name, target_names in self.active_selection.targets_by_unit:
            modules = get_named_lora_modules(self.variant_model, target_names)
            update_squared = 0.0
            base_squared = 0.0
            for target_name, adapter in modules.items():
                conv = self.variant_model.get_submodule(target_name)
                base_weight = conv.parametrizations.weight.original
                update = adapter.scaling * (adapter.lora_B @ adapter.lora_A)
                update_squared += float(update.detach().square().sum().item())
                base_squared += float(base_weight.detach().square().sum().item())
            result[unit_name] = math.sqrt(update_squared) / (
                math.sqrt(base_squared) + 1e-12
            )
        return result

    @torch.no_grad()
    def _evaluate_pixels(
        self,
        pixels: torch.Tensor,
        folder_labels: torch.Tensor,
        delta: torch.Tensor,
        chunk_size: int = 16,
    ) -> BatchDiversityMetrics:
        pixels = pixels.to(self.device, non_blocking=True)
        folder_labels = folder_labels.to(self.device, non_blocking=True)
        adversarial_pixels = torch.clamp(pixels + delta.detach(), 0.0, 1.0)
        clean_images = _normalize_imagenet(pixels)
        adversarial_images = _normalize_imagenet(adversarial_pixels)

        def forward_chunks(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
            outputs = [
                model(images[start : start + chunk_size])
                for start in range(0, images.size(0), chunk_size)
            ]
            return torch.cat(outputs, dim=0)

        self.base_model.eval()
        self.variant_model.eval()
        return _batch_metrics(
            forward_chunks(self.base_model, clean_images),
            forward_chunks(self.base_model, adversarial_images),
            forward_chunks(self.variant_model, clean_images),
            forward_chunks(self.variant_model, adversarial_images),
            folder_labels,
        )

    def refresh(self, delta: torch.Tensor) -> MultiRefreshMetrics:#当前 UAP 构造合成对抗图像，选择三个新的 bottleneck，训练它们的 LoRA 参数 K 步，然后冻结 LoRA，供接下来的 UAP 迭代使用。
        """Train three fresh bottleneck adapters on one new synthetic batch."""

        hpsr_rng_state = capture_rng_state()#保存当前 HPSR 的随机状态，防止 LoRA 训练使用随机数后改变 HPSR 的 prior、裁剪和增强序列
        restore_rng_state(self.lora_rng_state)
        try:
            self.refresh_index += 1
            parameters = self._activate_fresh_blocks()#选出三个
            optimizer = torch.optim.AdamW(
                parameters,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            pixels, folder_labels = self._next_batch()#新取batch
            pixels = pixels.to(self.device, non_blocking=True)
            folder_labels = folder_labels.to(self.device, non_blocking=True)
            adversarial_pixels = torch.clamp(pixels + delta.detach(), 0.0, 1.0)
            clean_images = _normalize_imagenet(pixels)
            adversarial_images = _normalize_imagenet(adversarial_pixels)

            self.base_model.eval()
            self.variant_model.eval()
            with torch.no_grad():
                pseudo_labels = self.base_model(clean_images).argmax(dim=1)#用 base 模型对干净图像预测类别，并将最大 logit 的类别作为伪标签

            clean_loss = adversarial_loss = total_loss = None
            # The same newly sampled batch is reused for all K inner steps,
            # matching the existing single-block experiment.
            for _ in range(self.inner_steps):#5次lora参数更新
                optimizer.zero_grad(set_to_none=True)
                clean_logits = self.variant_model(clean_images)
                adversarial_logits = self.variant_model(adversarial_images)
                clean_loss = F.cross_entropy(clean_logits, pseudo_labels)
                adversarial_loss = F.cross_entropy(adversarial_logits, pseudo_labels)
                total_loss = (
                    self.clean_weight * clean_loss
                    + self.adversarial_weight * adversarial_loss
                )
                total_loss.backward()
                optimizer.step()
#诊断
            train_metrics = self._evaluate_pixels(
                pixels.detach().cpu(), folder_labels.detach().cpu(), delta
            )
            probe_metrics = None
            if self.refresh_index % self.probe_interval == 0:#每隔指定次数的 refresh 才计算固定 probe
                probe_metrics = self._evaluate_pixels(#在固定、留出的合成验证图像上计算 base/variant 差异。
                    self.probe_pixels, self.probe_folder_labels, delta
                )

            relative_updates = self._relative_updates()
            active_parameters = sum(parameter.numel() for parameter in parameters)
            for parameter in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            self.variant_model.zero_grad(set_to_none=True)
#整理日志
            metrics = MultiRefreshMetrics(
                refresh_index=self.refresh_index,
                active_blocks=(
                    tuple(
                        f"{stage}.{block_index}"
                        for stage, block_index in self.active_blocks
                    )
                    if self.selection_strategy is None
                    else self.active_selection.active_units
                ),
                target_names=tuple(self.active_target_names),
                active_parameters=active_parameters,
                relative_updates=relative_updates,
                clean_loss=float(clean_loss.detach().item()),
                adversarial_loss=float(adversarial_loss.detach().item()),
                total_loss=float(total_loss.detach().item()),
                train=train_metrics,
                probe=probe_metrics,
            )
        finally:
            self.lora_rng_state = capture_rng_state()
            restore_rng_state(hpsr_rng_state)
        return metrics


__all__ = [
    "BatchDiversityMetrics",
    "DynamicMultiBottleneckTrainer",
    "MultiRefreshMetrics",
]
