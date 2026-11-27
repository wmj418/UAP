"""Eligible ResNet-152 blocks for the dynamic single-block experiment."""

from __future__ import annotations

import torch.nn as nn


STAGE_BLOCKS: dict[str, tuple[int, ...]] = {
    "layer1": tuple(range(3)),
    "layer2": tuple(range(8)),
    # With p_rate=0.65, HPSR ends at layer3.20.conv3.
    "layer3": tuple(range(21)),
}


def block_target_names(stage: str, block_index: int) -> list[str]:
    if stage not in STAGE_BLOCKS:
        raise ValueError(f"Unsupported stage: {stage}")
    if block_index not in STAGE_BLOCKS[stage]:
        raise ValueError(f"Unsupported block: {stage}.{block_index}")
    return [f"{stage}.{block_index}.conv{index}" for index in (1, 2, 3)]


def all_target_names(model: nn.Module) -> list[str]:
    """Return and validate the 96 eligible convolution names (32 blocks)."""

    names = [
        name
        for stage, blocks in STAGE_BLOCKS.items()
        for block_index in blocks
        for name in block_target_names(stage, block_index)
    ]
    if len(names) != 96 or len(set(names)) != 96:
        raise AssertionError(f"Expected 96 unique targets, got {len(names)}")
    for name in names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"Target {name} is {type(module).__name__}, not Conv2d")
    return names

