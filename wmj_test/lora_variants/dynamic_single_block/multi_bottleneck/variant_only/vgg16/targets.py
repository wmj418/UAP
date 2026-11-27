"""VGG16 convolution groups used by the dynamic LoRA variant."""

from __future__ import annotations

import torch.nn as nn


# Torchvision VGG16 contains 13 convolution layers arranged in five blocks.
# One convolution from every block is activated at each LoRA refresh.
VGG16_BLOCK_CONVS: dict[str, tuple[int, ...]] = {
    "block1": (0, 2),
    "block2": (5, 7),
    "block3": (10, 12, 14),
    "block4": (17, 19, 21),
    "block5": (24, 26, 28),
}


def conv_target_name(feature_index: int) -> str:
    return f"features.{feature_index}"


def all_target_names(model: nn.Module) -> list[str]:
    """Return and validate all 13 VGG16 convolution target names."""

    names = [
        conv_target_name(feature_index)
        for indices in VGG16_BLOCK_CONVS.values()
        for feature_index in indices
    ]
    if len(names) != 13 or len(set(names)) != 13:
        raise AssertionError(f"Expected 13 unique VGG16 targets, got {len(names)}")
    for name in names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"Target {name} is {type(module).__name__}, not Conv2d")
    return names


__all__ = ["VGG16_BLOCK_CONVS", "all_target_names", "conv_target_name"]

