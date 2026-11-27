"""Train a fresh LoRA update on one ResNet bottleneck per refresh."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..conv_lora import get_named_lora_modules
from ..online_hpsr import (
    _normalize_imagenet,
    _synthetic_transform,
    capture_rng_state,
    restore_rng_state,
    seed_all,
)
from ..synthetic_dataset import SyntheticClassDataset
from .targets import STAGE_BLOCKS, block_target_names


@dataclass(frozen=True)
class DynamicRefreshMetrics:
    refresh_index: int
    stage: str
    block_index: int
    target_names: tuple[str, ...]
    active_parameters: int
    clean_loss: float
    adversarial_loss: float
    total_loss: float
    clean_agreement: float
    folder_agreement: float


class DynamicSingleBlockTrainer:
    """Use balanced stage/block decks and discard each adapter after R steps."""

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
    ) -> None:
        if batch_size <= 0 or inner_steps <= 0:
            raise ValueError("LoRA batch size and inner steps must be positive")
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
        self.device = device
        self.inner_steps = int(inner_steps)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.clean_weight = float(clean_weight) / weight_sum
        self.adversarial_weight = float(adversarial_weight) / weight_sum
        self.refresh_index = 0
        self.active_stage: str | None = None
        self.active_block_index: int | None = None
        self.active_target_names: list[str] = []
        self._stage_deck: list[str] = []
        self._block_decks: dict[str, list[int]] = {
            stage: [] for stage in STAGE_BLOCKS
        }
        self._last_block: tuple[str, int] | None = None

        dataset = SyntheticClassDataset(
            data_root,
            split="train",
            transform=_synthetic_transform(),
            val_fraction=val_fraction,
            split_seed=seed,
        )
        self.dataset_summary = dataset.summary()
        self.loader_generator = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=self.loader_generator,
            num_workers=0,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        self.loader_iterator = iter(self.loader)

        # LoRA sampling/augmentation has a persistent RNG stream independent
        # of HPSR, so adding this method does not alter HPSR's prior sequence.
        hpsr_state = capture_rng_state()
        seed_all(seed)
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

    def _draw_block(self) -> tuple[str, int]:
        if not self._stage_deck:
            self._stage_deck = list(STAGE_BLOCKS)
            random.shuffle(self._stage_deck)
        stage = self._stage_deck.pop()

        if not self._block_decks[stage]:
            self._block_decks[stage] = list(STAGE_BLOCKS[stage])
            random.shuffle(self._block_decks[stage])
        block_index = self._block_decks[stage].pop()

        # This can only occur at a deck boundary. Swap with another remaining
        # block when possible, so two consecutive variants are not identical.
        if self._last_block == (stage, block_index) and self._block_decks[stage]:
            other_index = self._block_decks[stage].pop()
            self._block_decks[stage].append(block_index)
            block_index = other_index
        self._last_block = (stage, block_index)
        return stage, block_index

    def _activate_fresh_block(self) -> list[nn.Parameter]:
        modules = get_named_lora_modules(self.variant_model, self.all_target_names)
        for module in modules.values():
            module.enabled = False
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)
            module.lora_A.grad = None
            module.lora_B.grad = None

        stage, block_index = self._draw_block()
        target_names = block_target_names(stage, block_index)
        active_modules = get_named_lora_modules(self.variant_model, target_names)
        parameters: list[nn.Parameter] = []
        for module in active_modules.values():
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
            module.enabled = True
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
            parameters.extend((module.lora_A, module.lora_B))

        self.active_stage = stage
        self.active_block_index = block_index
        self.active_target_names = target_names
        return parameters

    def refresh(self, delta: torch.Tensor) -> DynamicRefreshMetrics:
        """Create and optimize one fresh single-block model variant."""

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
            adversarial_pixels = torch.clamp(
                pixels + delta.detach(), min=0.0, max=1.0
            )
            clean_images = _normalize_imagenet(pixels)
            adversarial_images = _normalize_imagenet(adversarial_pixels)

            self.base_model.eval()
            self.variant_model.eval()
            with torch.no_grad():
                base_logits = self.base_model(clean_images)
                pseudo_labels = base_logits.argmax(dim=1)
                folder_agreement = (
                    pseudo_labels.eq(folder_labels).float().mean().item()
                )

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

            with torch.no_grad():
                variant_predictions = self.variant_model(clean_images).argmax(dim=1)
                clean_agreement = (
                    variant_predictions.eq(pseudo_labels).float().mean().item()
                )

            for parameter in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            self.variant_model.zero_grad(set_to_none=True)
            assert self.active_stage is not None
            assert self.active_block_index is not None
            metrics = DynamicRefreshMetrics(
                refresh_index=self.refresh_index,
                stage=self.active_stage,
                block_index=self.active_block_index,
                target_names=tuple(self.active_target_names),
                active_parameters=sum(parameter.numel() for parameter in parameters),
                clean_loss=float(clean_loss.detach().item()),
                adversarial_loss=float(adversarial_loss.detach().item()),
                total_loss=float(total_loss.detach().item()),
                clean_agreement=float(clean_agreement),
                folder_agreement=float(folder_agreement),
            )
        finally:
            self.lora_rng_state = capture_rng_state()
            restore_rng_state(hpsr_rng_state)
        return metrics
