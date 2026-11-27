"""Exact ResNet-152 ConvLoRA target definitions."""

from __future__ import annotations

import torch.nn as nn


VARIANT_LAYER12 = "layer12"
VARIANT_LAYER3_EARLY = "layer3_early"
SUPPORTED_VARIANTS = (VARIANT_LAYER12, VARIANT_LAYER3_EARLY)


def _bottleneck_conv_names(stage: str, block_indices: range) -> list[str]:
    return [
        f"{stage}.{block_index}.conv{conv_index}"
        for block_index in block_indices
        for conv_index in (1, 2, 3)
    ]


def get_resnet152_target_names(variant: str) -> list[str]:
    """Return the exact Conv2d module names for one proposed variant."""

    if variant == VARIANT_LAYER12:
        # ResNet-152 uses 3 Bottlenecks in layer1 and 8 in layer2.
        return _bottleneck_conv_names("layer1", range(3)) + _bottleneck_conv_names(
            "layer2", range(8)#layer1的3个bottleneck,layer2的8个bottleneck
        )
    if variant == VARIANT_LAYER3_EARLY:
        # Blocks 0..20 cover the early 21 of 36 layer3 Bottlenecks.
        return _bottleneck_conv_names("layer3", range(21))
    raise ValueError(f"Unsupported variant {variant!r}; choose one of {SUPPORTED_VARIANTS}")


def validate_resnet152_targets(model: nn.Module, variant: str) -> list[str]:
    target_names = get_resnet152_target_names(variant)
    expected_count = 33 if variant == VARIANT_LAYER12 else 63
    if len(target_names) != expected_count:
        raise AssertionError(
            f"Internal target definition error: expected {expected_count}, got {len(target_names)}"
        )

    for name in target_names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"Target {name} is {type(module).__name__}, not Conv2d")
        if "downsample" in name or name == "conv1" or name.startswith("layer4."):
            raise AssertionError(f"Unexpected target module: {name}")
    return target_names
