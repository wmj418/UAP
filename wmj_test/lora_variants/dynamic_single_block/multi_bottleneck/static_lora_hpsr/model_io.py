"""Save, merge, validate, and load an ordinary static ResNet-152."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from torchvision import models

from ....conv_lora import get_named_lora_modules


CHECKPOINT_VERSION = 1
MODEL_TYPE = "StaticLoRAResNet152"


def torch_load(path: str | Path, map_location: str | torch.device = "cpu"):
    source = Path(path).expanduser().resolve()
    try:
        return torch.load(source, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(source, map_location=map_location)


def merge_conv_lora_(model: nn.Module, target_names: list[str]) -> None:
    """Fold each enabled LoRA update into ``Conv2d.weight`` in place."""
    for name in target_names:
        module = model.get_submodule(name)
        if not isinstance(module, nn.Conv2d):
            raise TypeError(f"Expected Conv2d at {name}, got {type(module).__name__}")
        if not parametrize.is_parametrized(module, "weight"):
            raise ValueError(f"LoRA weight parametrization is missing at {name}")
        # leave_parametrized=True materializes W + (alpha/r)BA as the new
        # ordinary Parameter before removing the LoRA parametrization.
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)

    remaining = [
        name
        for name in target_names
        if parametrize.is_parametrized(model.get_submodule(name), "weight")
    ]
    if remaining:
        raise RuntimeError(f"Failed to merge LoRA at: {remaining[:5]}")


def relative_lora_updates(model: nn.Module, target_names: list[str]) -> dict[str, float]:
    """Return ||delta W||/||W|| summaries before merging."""
    named = get_named_lora_modules(model, target_names)
    per_stage_squared: dict[str, list[float]] = {}
    total_update = 0.0
    total_base = 0.0
    for name, adapter in named.items():
        conv = model.get_submodule(name)
        base = conv.parametrizations.weight.original
        update = adapter.scaling * (adapter.lora_B @ adapter.lora_A).view_as(base)
        stage = name.split(".", 1)[0]
        values = per_stage_squared.setdefault(stage, [0.0, 0.0])
        update_sq = float(update.detach().float().square().sum().item())
        base_sq = float(base.detach().float().square().sum().item())
        values[0] += update_sq
        values[1] += base_sq
        total_update += update_sq
        total_base += base_sq

    result = {
        stage: (update_sq**0.5) / (base_sq**0.5 + 1e-12)
        for stage, (update_sq, base_sq) in per_stage_squared.items()
    }
    result["all"] = (total_update**0.5) / (total_base**0.5 + 1e-12)
    return result


def save_static_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    target_names: list[str],
    rank: int,
    lora_alpha: float,
    metadata: dict[str, Any],
    merge_validation: dict[str, float],
) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_type": MODEL_TYPE,
        "architecture": "resnet152",
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "target_modules": list(target_names),
        "rank": int(rank),
        "lora_alpha": float(lora_alpha),
        "internal_normalizer": False,
        "metadata": metadata,
        "merge_validation": merge_validation,
    }
    torch.save(payload, destination)
    return destination


def load_static_lora_for_hpsr(
    path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Static LoRA checkpoint not found: {source}")
    payload = torch_load(source, "cpu")
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {payload.get('checkpoint_version')}")
    if payload.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Unsupported model type: {payload.get('model_type')!r}")
    if payload.get("architecture") != "resnet152":
        raise ValueError(f"Unsupported architecture: {payload.get('architecture')!r}")
    if payload.get("internal_normalizer") is not False:
        raise ValueError("Static LoRA surrogate must not contain an internal normalizer")

    model = models.resnet152(weights=None)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.requires_grad_(False)
    model = model.to(device).eval()
    return model, payload

