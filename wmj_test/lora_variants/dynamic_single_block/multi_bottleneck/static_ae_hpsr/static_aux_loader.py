"""Load the exported layer-39 AE-UAP auxiliary model without the AE-UAP wrapper."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torchvision import models


SUPPORTED_MODEL_TYPE = "StaticResNet152Layer39Aux"
SUPPORTED_FEATURE_LAYER = 39
TARGET_LAYER3_BLOCK = 28


class NormalizeLayer(nn.Module):
    """State-dict-compatible copy of the AE-UAP ImageNet normalizer."""

    def __init__(self, mean, std, learnable: bool = False, eps: float = 1e-6):
        super().__init__()
        self.mean = nn.Parameter(
            torch.as_tensor(mean).view(1, -1, 1, 1),
            requires_grad=learnable,
        )
        self.std = nn.Parameter(
            torch.as_tensor(std).view(1, -1, 1, 1),
            requires_grad=learnable,
        )
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return (inputs - self.mean) / (self.std + self.eps)


class StaticResNet152Layer39Aux(nn.Module):
    """Fixed inference graph represented by the exported static checkpoint."""

    def __init__(
        self,
        backbone: nn.Module,
        classifier: nn.Module,
        normalizer: nn.Module,
    ) -> None:
        super().__init__()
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.normalizer(inputs)
        features = self.maxpool(self.relu(self.bn1(self.conv1(features))))
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3_before_target(features)

        identity = features
        target_output = self.target_block(features)
        if self.target_block.downsample is not None:
            identity = self.target_block.downsample(identity)
        features = target_output - identity

        features = self.avgpool(features)
        features = torch.flatten(features, 1)
        return self.classifier(features)


def count_convolutions(model: nn.Module) -> int:
    return sum(1 for module in model.modules() if isinstance(module, nn.Conv2d))


@dataclass(frozen=True)
class LayerBudget:
    reference_total: int
    reference_rate: float
    selected_layers: int
    static_total: int
    effective_static_rate: float


def load_static_aux_for_hpsr(
    checkpoint_path: Path,
    device: torch.device,
    reference_p_rate: float,
) -> tuple[nn.Module, LayerBudget]:
    """Load the static model with its trained internal ImageNet normalizer."""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Static auxiliary checkpoint not found: {checkpoint_path}")
    if not 0.0 < reference_p_rate <= 1.0:
        raise ValueError("reference_p_rate must be in (0, 1]")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("model_type") != SUPPORTED_MODEL_TYPE:
        raise ValueError(
            f"Unsupported static model type: {payload.get('model_type')!r}"
        )
    if int(payload.get("feature_layer_idx", -1)) != SUPPORTED_FEATURE_LAYER:
        raise ValueError(
            f"Expected feature layer {SUPPORTED_FEATURE_LAYER}, "
            f"got {payload.get('feature_layer_idx')!r}"
        )
    if int(payload.get("target_block_idx", -1)) != TARGET_LAYER3_BLOCK:
        raise ValueError(
            f"Expected layer3 block {TARGET_LAYER3_BLOCK}, "
            f"got {payload.get('target_block_idx')!r}"
        )

    normalizer_info = payload["normalizer"]
    if normalizer_info.get("type") != "NormalizeLayer":
        raise ValueError(f"Unsupported normalizer: {normalizer_info}")

    backbone = models.resnet152(weights=None)
    reference_total = count_convolutions(backbone)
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
    model.requires_grad_(False)

    static_total = count_convolutions(model)
    selected_layers = int(reference_total * reference_p_rate)
    if selected_layers <= 0 or selected_layers > static_total:
        raise ValueError(
            f"Reference layer budget {selected_layers} is invalid for "
            f"the static model with {static_total} convolution layers"
        )
    effective_rate = math.nextafter(
        selected_layers / static_total,
        math.inf,
    )
    if int(static_total * effective_rate) != selected_layers:
        raise RuntimeError("Failed to map the reference HPSR layer budget")

    budget = LayerBudget(
        reference_total=reference_total,
        reference_rate=reference_p_rate,
        selected_layers=selected_layers,
        static_total=static_total,
        effective_static_rate=effective_rate,
    )
    return model, budget
