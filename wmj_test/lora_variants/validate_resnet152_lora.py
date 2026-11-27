#!/usr/bin/env python3
"""Validate a ResNet-152 ConvLoRA checkpoint on the fixed synthetic split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lora_variants.adapter_io import load_lora_adapter
    from lora_variants.conv_lora import count_lora_parameters, set_lora_enabled
    from lora_variants.synthetic_dataset import SyntheticClassDataset
    from lora_variants.train_resnet152_lora import (
        DEFAULT_DATA_ROOT,
        build_transforms,
        load_resnet152,
        resolve_device,
    )
else:
    from .adapter_io import load_lora_adapter
    from .conv_lora import count_lora_parameters, set_lora_enabled
    from .synthetic_dataset import SyntheticClassDataset
    from .train_resnet152_lora import (
        DEFAULT_DATA_ROOT,
        build_transforms,
        load_resnet152,
        resolve_device,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=126)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def count_convs(model: nn.Module) -> int:
    return sum(isinstance(module, nn.Conv2d) for module in model.modules())


@torch.no_grad()
def evaluate(base, variant, loader, device) -> dict[str, float | int]:
    totals = {
        "samples": 0,
        "base_correct": 0,
        "lora_correct": 0,
        "agreement": 0,
        "logit_abs_sum": 0.0,
        "disabled_max_abs_diff": 0.0,
    }
    base.eval()
    variant.eval()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        base_logits = base(images)
        lora_logits = variant(images)

        set_lora_enabled(variant, False)
        disabled_logits = variant(images)
        set_lora_enabled(variant, True)

        batch_size = labels.size(0)
        totals["samples"] += batch_size
        totals["base_correct"] += (base_logits.argmax(1) == labels).sum().item()
        totals["lora_correct"] += (lora_logits.argmax(1) == labels).sum().item()
        totals["agreement"] += (base_logits.argmax(1) == lora_logits.argmax(1)).sum().item()
        totals["logit_abs_sum"] += (base_logits - lora_logits).abs().mean().item() * batch_size
        totals["disabled_max_abs_diff"] = max(
            totals["disabled_max_abs_diff"],
            (base_logits - disabled_logits).abs().max().item(),
        )

    samples = totals["samples"]
    return {
        "samples": samples,
        "base_accuracy": totals["base_correct"] / samples,
        "lora_accuracy": totals["lora_correct"] / samples,
        "base_lora_agreement": totals["agreement"] / samples,
        "mean_absolute_logit_difference": totals["logit_abs_sum"] / samples,
        "disabled_lora_max_absolute_difference": totals["disabled_max_abs_diff"],
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    _, val_transform = build_transforms()
    dataset = SyntheticClassDataset(
        args.data_root,
        split="val",
        transform=val_transform,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    base = load_resnet152(pretrained=not args.no_pretrained).to(device).eval()
    variant = load_resnet152(pretrained=not args.no_pretrained)
    checkpoint = load_lora_adapter(variant, args.checkpoint, map_location="cpu")
    variant.requires_grad_(False)
    variant.to(device).eval()

    results = {
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "variant": checkpoint["variant"],
        "rank": checkpoint["rank"],
        "lora_alpha": checkpoint["lora_alpha"],
        "target_count": len(checkpoint["target_modules"]),
        "lora_parameter_count": count_lora_parameters(variant),
        "base_conv_count": count_convs(base),
        "variant_conv_count": count_convs(variant),
        "dataset": dataset.summary(),
    }
    results.update(evaluate(base, variant, loader, device))
    print(json.dumps(results, ensure_ascii=False, indent=2))

    if results["base_conv_count"] != 155 or results["variant_conv_count"] != 155:
        raise RuntimeError("ResNet-152/ConvLoRA must expose exactly 155 Conv2d modules")
    if results["disabled_lora_max_absolute_difference"] > 1e-4:
        raise RuntimeError("Disabling LoRA does not recover the base model output")


if __name__ == "__main__":
    main()
