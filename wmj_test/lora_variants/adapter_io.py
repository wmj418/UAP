"""Save and load adapter-only ConvLoRA checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .conv_lora import get_named_lora_modules, register_conv_lora


CHECKPOINT_VERSION = 1


def _torch_load(path: Path, map_location: str | torch.device):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def save_lora_adapter(
    path: str | Path,
    model: nn.Module,
    *,
    architecture: str,
    variant: str,
    target_names: list[str],
    rank: int,
    lora_alpha: float,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save only LoRA A/B tensors and reproducibility metadata."""

    named_modules = get_named_lora_modules(model, target_names)
    adapter_state = {
        name: {
            "lora_A": lora.lora_A.detach().cpu(),
            "lora_B": lora.lora_B.detach().cpu(),
        }
        for name, lora in named_modules.items()
    }
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "architecture": architecture,
        "variant": variant,
        "rank": int(rank),
        "lora_alpha": float(lora_alpha),
        "target_modules": list(target_names),
        "adapter_state": adapter_state,
        "metadata": metadata or {},
    }

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    return destination


def load_lora_adapter(
    model: nn.Module,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_architecture: str = "resnet152",
) -> dict[str, Any]:
    """Register target parametrizations and load an adapter-only checkpoint."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"LoRA checkpoint does not exist: {source}")
    checkpoint = _torch_load(source, map_location=map_location)

    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version in {source}")
    if checkpoint.get("architecture") != expected_architecture:
        raise ValueError(
            f"Expected architecture {expected_architecture}, got {checkpoint.get('architecture')}"
        )

    target_names = list(checkpoint["target_modules"])
    rank = int(checkpoint["rank"])
    lora_alpha = float(checkpoint["lora_alpha"])
    register_conv_lora(model, target_names, rank=rank, alpha=lora_alpha)

    named_modules = get_named_lora_modules(model, target_names)
    saved_state = checkpoint["adapter_state"]
    if set(saved_state) != set(target_names):
        raise ValueError("Checkpoint target modules and adapter_state keys do not match")

    with torch.no_grad():
        for name, lora in named_modules.items():
            tensors = saved_state[name]
            if tuple(tensors["lora_A"].shape) != tuple(lora.lora_A.shape):
                raise ValueError(f"lora_A shape mismatch for {name}")
            if tuple(tensors["lora_B"].shape) != tuple(lora.lora_B.shape):
                raise ValueError(f"lora_B shape mismatch for {name}")
            lora.lora_A.copy_(tensors["lora_A"].to(lora.lora_A))
            lora.lora_B.copy_(tensors["lora_B"].to(lora.lora_B))

    return checkpoint
