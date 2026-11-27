"""Dynamic VGG16 LoRA trainer: one convolution from each VGG block."""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn

from .....conv_lora import get_named_lora_modules
from ...trainer import DynamicMultiBottleneckTrainer
from .targets import VGG16_BLOCK_CONVS, conv_target_name


class DynamicVGG16BlockTrainer(DynamicMultiBottleneckTrainer):
    """Refresh five LoRA convolutions while reusing the existing diagnostics."""

    units_per_variant = len(VGG16_BLOCK_CONVS)
    variant_label = "dynamic_vgg16_one_conv_per_block_variant_only"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Replace the ResNet-specific sampling decks created by the parent.
        self._block_decks = {block: [] for block in VGG16_BLOCK_CONVS}
        self._last_block = {block: None for block in VGG16_BLOCK_CONVS}

    def _draw_one_per_stage(self) -> list[tuple[str, int]]:
        selected: list[tuple[str, int]] = []
        for block, eligible_indices in VGG16_BLOCK_CONVS.items():
            if not self._block_decks[block]:
                self._block_decks[block] = list(eligible_indices)
                random.shuffle(self._block_decks[block])
            feature_index = self._block_decks[block].pop()
            if (
                feature_index == self._last_block[block]
                and self._block_decks[block]
            ):
                other_index = self._block_decks[block].pop()
                self._block_decks[block].append(feature_index)
                feature_index = other_index
            self._last_block[block] = feature_index
            selected.append((block, feature_index))
        return selected

    def _activate_fresh_blocks(self) -> list[nn.Parameter]:
        modules = get_named_lora_modules(self.variant_model, self.all_target_names)
        for module in modules.values():
            module.enabled = False
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)
            module.lora_A.grad = None
            module.lora_B.grad = None

        self.active_blocks = self._draw_one_per_stage()
        self.active_target_names = [
            conv_target_name(feature_index)
            for _, feature_index in self.active_blocks
        ]
        active_modules = get_named_lora_modules(
            self.variant_model, self.active_target_names
        )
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
        result: dict[str, float] = {}
        modules = get_named_lora_modules(
            self.variant_model, self.active_target_names
        )
        for block, feature_index in self.active_blocks:
            target_name = conv_target_name(feature_index)
            adapter = modules[target_name]
            conv = self.variant_model.get_submodule(target_name)
            base_weight = conv.parametrizations.weight.original
            update = adapter.scaling * (adapter.lora_B @ adapter.lora_A)
            result[f"{block}.features.{feature_index}"] = float(
                torch.linalg.vector_norm(update.detach())
                / (torch.linalg.vector_norm(base_weight.detach()) + 1e-12)
            )
        return result


__all__ = ["DynamicVGG16BlockTrainer"]

