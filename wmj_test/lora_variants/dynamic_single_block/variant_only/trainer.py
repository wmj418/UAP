"""Single-bottleneck LoRA trainer with diagnostics matched to variant-only multi."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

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
from ..multi_bottleneck.trainer import BatchDiversityMetrics, _batch_metrics
from ..targets import block_target_names
from ..trainer import DynamicSingleBlockTrainer


@dataclass(frozen=True)
class SingleVariantOnlyRefreshMetrics:
    refresh_index: int
    stage: str
    block_index: int
    active_blocks: tuple[str, ...]
    target_names: tuple[str, ...]
    active_parameters: int
    relative_updates: dict[str, float]
    clean_loss: float
    adversarial_loss: float
    total_loss: float
    train: BatchDiversityMetrics
    probe: BatchDiversityMetrics | None


class DynamicSingleBlockVariantOnlyTrainer(DynamicSingleBlockTrainer):
    """Train one fresh block and expose the same diagnostics as multi-bottleneck."""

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
    ) -> None:
        if probe_batch_size <= 0 or probe_interval <= 0:
            raise ValueError("Probe batch size and interval must be positive")
        super().__init__(
            base_model=base_model,
            variant_model=variant_model,
            all_target_names=all_target_names,
            data_root=data_root,
            device=device,
            seed=seed,
            batch_size=batch_size,
            inner_steps=inner_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clean_weight=clean_weight,
            adversarial_weight=adversarial_weight,
            val_fraction=val_fraction,
        )
        self.probe_interval = int(probe_interval)

        # Match the multi-bottleneck variant-only diagnostic setup. The probe
        # is fixed, held out, and never participates in optimization.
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

    def _relative_updates(self) -> dict[str, float]:
        if self.active_stage is None or self.active_block_index is None:
            raise RuntimeError("No active single LoRA block")
        block_name = f"{self.active_stage}.{self.active_block_index}"
        modules = get_named_lora_modules(
            self.variant_model,
            block_target_names(self.active_stage, self.active_block_index),
        )
        update_squared = 0.0
        base_squared = 0.0
        for target_name, adapter in modules.items():
            conv = self.variant_model.get_submodule(target_name)
            base_weight = conv.parametrizations.weight.original
            update = adapter.scaling * (adapter.lora_B @ adapter.lora_A)
            update_squared += float(update.detach().square().sum().item())
            base_squared += float(base_weight.detach().square().sum().item())
        return {
            block_name: math.sqrt(update_squared) / (
                math.sqrt(base_squared) + 1e-12
            )
        }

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

    def refresh(self, delta: torch.Tensor) -> SingleVariantOnlyRefreshMetrics:
        """Train one fresh bottleneck on one newly sampled synthetic batch."""

        hpsr_rng_state = capture_rng_state()
        restore_rng_state(self.lora_rng_state)
        try:
            self.refresh_index += 1
            parameters = self._activate_fresh_block()
            optimizer = torch.optim.AdamW(
                parameters,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            pixels, folder_labels = self._next_batch()
            pixels = pixels.to(self.device, non_blocking=True)
            folder_labels = folder_labels.to(self.device, non_blocking=True)
            adversarial_pixels = torch.clamp(pixels + delta.detach(), 0.0, 1.0)
            clean_images = _normalize_imagenet(pixels)
            adversarial_images = _normalize_imagenet(adversarial_pixels)

            self.base_model.eval()
            self.variant_model.eval()
            with torch.no_grad():
                pseudo_labels = self.base_model(clean_images).argmax(dim=1)

            clean_loss = adversarial_loss = total_loss = None
            for _ in range(self.inner_steps):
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

            train_metrics = self._evaluate_pixels(
                pixels.detach().cpu(), folder_labels.detach().cpu(), delta
            )
            probe_metrics = None
            if self.refresh_index % self.probe_interval == 0:
                probe_metrics = self._evaluate_pixels(
                    self.probe_pixels, self.probe_folder_labels, delta
                )

            relative_updates = self._relative_updates()
            active_parameters = sum(parameter.numel() for parameter in parameters)
            for parameter in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            self.variant_model.zero_grad(set_to_none=True)

            if self.active_stage is None or self.active_block_index is None:
                raise RuntimeError("No active single LoRA block after refresh")
            block_name = f"{self.active_stage}.{self.active_block_index}"
            metrics = SingleVariantOnlyRefreshMetrics(
                refresh_index=self.refresh_index,
                stage=self.active_stage,
                block_index=self.active_block_index,
                active_blocks=(block_name,),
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
    "DynamicSingleBlockVariantOnlyTrainer",
    "SingleVariantOnlyRefreshMetrics",
]
