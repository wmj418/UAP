"""Export trained AE-UAP auxiliary models as fixed inference graphs.

The first supported graph is the ResNet152 ``feature_skip+classifier`` model
at block index 39.  It replaces the generic hook-based feature lookup used by
``VariableForwardAuxModel`` with a fixed module graph while preserving logits.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .base_modules import NormalizeLayer


SUPPORTED_FEATURE_LAYER = 39
TARGET_LAYER3_BLOCK = 28


class StaticResNet152Layer39Aux(nn.Module):
    """Fixed form of the trained ResNet152 layer-39 AE auxiliary model."""

    def __init__(
        self,
        backbone: nn.Module,
        classifier: nn.Module,
        normalizer: nn.Module,
    ) -> None:
        super().__init__()
        if len(backbone.layer1) != 3 or len(backbone.layer2) != 8:
            raise ValueError("Expected a torchvision-style ResNet152 backbone")
        if len(backbone.layer3) <= TARGET_LAYER3_BLOCK:
            raise ValueError("ResNet layer3 does not contain target block 28")

        self.normalizer = copy.deepcopy(normalizer)
        self.conv1 = copy.deepcopy(backbone.conv1)
        self.bn1 = copy.deepcopy(backbone.bn1)
        self.relu = copy.deepcopy(backbone.relu)
        self.maxpool = copy.deepcopy(backbone.maxpool)
        self.layer1 = copy.deepcopy(backbone.layer1)
        self.layer2 = copy.deepcopy(backbone.layer2)
        self.layer3_before_target = nn.Sequential(
            *[
                copy.deepcopy(block)
                for block in list(backbone.layer3.children())[:TARGET_LAYER3_BLOCK]
            ]
        )
        self.target_block = copy.deepcopy(backbone.layer3[TARGET_LAYER3_BLOCK])
        self.avgpool = copy.deepcopy(backbone.avgpool)
        self.classifier = copy.deepcopy(classifier)

        self.feature_layer_idx = SUPPORTED_FEATURE_LAYER
        self.layers_type = "block"
        self.mode = "feature_skip+classifier_static"
        self.name = "resnet152_feature_skip_classifier_static_layer39"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.normalizer(x)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3_before_target(x)

        identity = x
        target_output = self.target_block(x)
        if self.target_block.downsample is not None:
            identity = self.target_block.downsample(identity)
        # Exactly reproduce get_model_output() for ResNet block features.
        x = target_output - identity

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def _validate_supported_source(aux_model: nn.Module) -> None:
    expected = {
        "feature_layer_idx": SUPPORTED_FEATURE_LAYER,
        "layers_type": "block",
        "mode": "feature_skip+classifier",
    }
    for attribute, expected_value in expected.items():
        actual = getattr(aux_model, attribute, None)
        if actual != expected_value:
            raise ValueError(
                "Static export currently supports only ResNet152 "
                "feature_skip+classifier at block 39; "
                f"{attribute}={actual!r}, expected {expected_value!r}"
            )
    if not hasattr(aux_model, "model") or not hasattr(aux_model, "new_classifier"):
        raise AttributeError("Auxiliary model lacks backbone or learned classifier")
    if not isinstance(aux_model.new_classifier, nn.Linear):
        raise TypeError("Static ResNet exporter requires a linear auxiliary classifier")
    if not isinstance(aux_model.normalizer, NormalizeLayer):
        raise TypeError(
            "Static export currently supports deterministic NormalizeLayer only; "
            f"got {type(aux_model.normalizer).__name__}"
        )


def build_static_from_aux(aux_model: nn.Module) -> StaticResNet152Layer39Aux:
    """Construct a fixed graph from an already-trained in-memory AE model."""
    _validate_supported_source(aux_model)
    return StaticResNet152Layer39Aux(
        backbone=aux_model.model,
        classifier=aux_model.new_classifier,
        normalizer=aux_model.normalizer,
    )


def _normalizer_metadata(normalizer: NormalizeLayer) -> Dict[str, object]:
    return {
        "type": "NormalizeLayer",
        "mean": normalizer.mean.detach().cpu().flatten().tolist(),
        "std": normalizer.std.detach().cpu().flatten().tolist(),
        "eps": float(normalizer.eps),
        "learnable": bool(normalizer.mean.requires_grad or normalizer.std.requires_grad),
    }


def _cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


@torch.no_grad()
def compare_dynamic_and_static(
    dynamic_model: nn.Module,
    static_model: nn.Module,
    trials: int = 3,
    batch_size: int = 1,
    seed: int = 126,
) -> Dict[str, object]:
    """Compare logits without advancing the caller's PyTorch RNG stream."""
    if trials <= 0 or batch_size <= 0:
        raise ValueError("trials and batch_size must be positive")

    device = next(dynamic_model.parameters()).device
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    dynamic_was_training = dynamic_model.training
    static_was_training = static_model.training
    dynamic_model.eval()
    static_model.eval()

    rows = []
    total_matches = 0
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            for trial in range(trials):
                inputs = torch.rand(batch_size, 3, 224, 224, device=device)
                dynamic_logits = dynamic_model(inputs)
                static_logits = static_model(inputs)
                difference = (dynamic_logits - static_logits).abs()
                cosine = F.cosine_similarity(dynamic_logits, static_logits, dim=1)
                matches = dynamic_logits.argmax(1).eq(static_logits.argmax(1))
                total_matches += int(matches.sum().item())
                rows.append(
                    {
                        "trial": trial,
                        "max_abs_error": float(difference.max().item()),
                        "mean_abs_error": float(difference.mean().item()),
                        "mean_cosine_similarity": float(cosine.mean().item()),
                        "top1_matches": int(matches.sum().item()),
                        "examples": batch_size,
                    }
                )
    finally:
        dynamic_model.train(dynamic_was_training)
        static_model.train(static_was_training)

    examples = trials * batch_size
    return {
        "trials": rows,
        "overall_max_abs_error": max(row["max_abs_error"] for row in rows),
        "overall_mean_abs_error": sum(row["mean_abs_error"] for row in rows) / trials,
        "minimum_cosine_similarity": min(row["mean_cosine_similarity"] for row in rows),
        "top1_agreement": total_matches / examples,
        "examples": examples,
    }


def export_static_aux_model(
    aux_model: nn.Module,
    output_path: Union[str, Path],
    source_description: str = "in-memory trained AE-UAP auxiliary model",
    validation_trials: int = 3,
    validation_batch_size: int = 1,
    validation_seed: int = 126,
    max_abs_tolerance: float = 1e-4,
    cosine_tolerance: float = 0.999999,
) -> Dict[str, object]:
    """Validate and atomically save the static state-dict checkpoint."""
    output_path = Path(output_path)
    static_model = build_static_from_aux(aux_model)
    static_model = static_model.to(next(aux_model.parameters()).device).eval()
    static_model.requires_grad_(False)

    report = compare_dynamic_and_static(
        aux_model,
        static_model,
        trials=validation_trials,
        batch_size=validation_batch_size,
        seed=validation_seed,
    )
    passed = (
        report["overall_max_abs_error"] <= max_abs_tolerance
        and report["minimum_cosine_similarity"] >= cosine_tolerance
        and report["top1_agreement"] == 1.0
    )
    if not passed:
        raise RuntimeError(
            "Static auxiliary export validation failed; no checkpoint written. "
            f"max_abs={report['overall_max_abs_error']}, "
            f"min_cosine={report['minimum_cosine_similarity']}, "
            f"top1={report['top1_agreement']}"
        )

    classifier = static_model.classifier
    payload = {
        "format_version": 1,
        "model_type": "StaticResNet152Layer39Aux",
        "source": source_description,
        "feature_layer_idx": SUPPORTED_FEATURE_LAYER,
        "target_stage": "layer3",
        "target_block_idx": TARGET_LAYER3_BLOCK,
        "classifier_in_features": classifier.in_features,
        "num_classes": classifier.out_features,
        "normalizer": _normalizer_metadata(static_model.normalizer),
        "state_dict": _cpu_state_dict(static_model),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, output_path)

    report.update(
        {
            "passed": True,
            "static_checkpoint": str(output_path.resolve()),
            "static_checkpoint_bytes": output_path.stat().st_size,
            "source": source_description,
        }
    )
    report_path = output_path.with_suffix(".validation.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_static_aux_model(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    freeze: bool = True,
) -> StaticResNet152Layer39Aux:
    """Rebuild and load a state-dict checkpoint produced by this module."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("model_type") != "StaticResNet152Layer39Aux":
        raise ValueError(f"Unsupported static checkpoint: {checkpoint_path}")
    normalizer_info = payload["normalizer"]
    if normalizer_info.get("type") != "NormalizeLayer":
        raise ValueError(f"Unsupported normalizer: {normalizer_info}")

    backbone = models.resnet152(weights=None)
    classifier = nn.Linear(
        int(payload["classifier_in_features"]),
        int(payload["num_classes"]),
    )
    normalizer = NormalizeLayer(
        normalizer_info["mean"],
        normalizer_info["std"],
        learnable=bool(normalizer_info["learnable"]),
        eps=float(normalizer_info["eps"]),
    )
    model = StaticResNet152Layer39Aux(backbone, classifier, normalizer)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.to(device).eval()
    if freeze:
        model.requires_grad_(False)
    return model

