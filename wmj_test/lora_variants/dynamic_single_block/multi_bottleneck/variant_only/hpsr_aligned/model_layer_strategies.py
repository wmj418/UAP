"""Model-specific LoRA layer selection for aligned HPSR experiments.

ResNet-152 deliberately has no strategy implementation in this module.  A
``None`` result for ResNet-152 tells the caller to keep using the existing
multi-bottleneck trainer and its original one-bottleneck-per-stage sampler.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch.nn as nn


RESNET152_MODEL_NAME = "resnet152"
NON_RESNET_MODEL_NAMES = ("alexnet", "vgg16", "vgg19", "googlenet")
SUPPORTED_MODEL_NAMES = (RESNET152_MODEL_NAME, *NON_RESNET_MODEL_NAMES)


ALEXNET_CONVOLUTIONS = (
    "features.0",
    "features.3",
    "features.6",
    "features.8",
    "features.10",
)

VGG16_CONVOLUTIONS = (
    "features.0",
    "features.2",
    "features.5",
    "features.7",
    "features.10",
    "features.12",
    "features.14",
    "features.17",
    "features.19",
    "features.21",
    "features.24",
    "features.26",
    "features.28",
)

VGG19_CONVOLUTIONS = (
    "features.0",
    "features.2",
    "features.5",
    "features.7",
    "features.10",
    "features.12",
    "features.14",
    "features.16",
    "features.19",
    "features.21",
    "features.23",
    "features.25",
    "features.28",
    "features.30",
    "features.32",
    "features.34",
)

GOOGLENET_STEM_CONVOLUTIONS = (
    "conv1.conv",
    "conv2.conv",
    "conv3.conv",
)

GOOGLENET_FULL_INCEPTION_SUFFIXES = (
    "branch1.conv",
    "branch2.0.conv",
    "branch2.1.conv",
    "branch3.0.conv",
    "branch3.1.conv",
    "branch4.1.conv",
)

# Original HPSR with p_rate=0.55 ends after inception4c.branch3.0.conv, so the
# final two convolutions in inception4c are intentionally excluded.
GOOGLENET_INCEPTION4C_SUFFIXES = (
    "branch1.conv",
    "branch2.0.conv",
    "branch2.1.conv",
    "branch3.0.conv",
)

GOOGLENET_SAMPLED_INCEPTION_UNITS = (
    "inception3a",
    "inception3b",
    "inception4a",
    "inception4b",
    "inception4c",
)


class SamplingRandom(Protocol):
    """Small protocol shared by ``random`` and ``random.Random``."""

    def sample(self, population: Sequence[str], k: int) -> list[str]: ...


@dataclass(frozen=True)
class RefreshLayerSelection:
    """The logical units and concrete Conv2d targets active for one refresh."""

    model_name: str
    active_units: tuple[str, ...]
    target_names: tuple[str, ...]
    targets_by_unit: tuple[tuple[str, tuple[str, ...]], ...]

    def targets_for_unit(self, unit_name: str) -> tuple[str, ...]:
        for name, targets in self.targets_by_unit:
            if name == unit_name:
                return targets
        raise KeyError(f"Unit {unit_name!r} is not active in this refresh")


@dataclass(frozen=True)
class ModelLayerStrategy:
    """Immutable layer groups plus the refresh-time sampling rule."""

    model_name: str
    unit_targets: tuple[tuple[str, tuple[str, ...]], ...]
    always_active_units: tuple[str, ...]
    sampled_units: tuple[str, ...] = ()
    sampled_unit_count: int = 0
    expects_all_model_convolutions: bool = False

    def __post_init__(self) -> None:
        unit_names = tuple(name for name, _ in self.unit_targets)
        if len(unit_names) != len(set(unit_names)):
            raise ValueError(f"Duplicate logical units in {self.model_name} strategy")

        known_units = set(unit_names)
        requested_units = (*self.always_active_units, *self.sampled_units)
        unknown = [name for name in requested_units if name not in known_units]
        if unknown:
            raise ValueError(
                f"Unknown units in {self.model_name} strategy: {unknown}"
            )
        if set(self.always_active_units).intersection(self.sampled_units):
            raise ValueError(
                f"Always-active and sampled units overlap for {self.model_name}"
            )
        if not 0 <= self.sampled_unit_count <= len(self.sampled_units):
            raise ValueError(
                f"Invalid sampled unit count for {self.model_name}: "
                f"{self.sampled_unit_count}"
            )

        target_names = self.registered_target_names
        if len(target_names) != len(set(target_names)):
            raise ValueError(f"Duplicate Conv2d targets in {self.model_name} strategy")

    @property
    def registered_target_names(self) -> tuple[str, ...]:
        return tuple(
            target
            for _, targets in self.unit_targets
            for target in targets
        )

    def validate_model(self, model: nn.Module) -> tuple[str, ...]:
        """Validate target names and return them in registration order."""

        target_names = self.registered_target_names
        for target_name in target_names:
            try:
                module = model.get_submodule(target_name)
            except AttributeError as error:
                raise ValueError(
                    f"{self.model_name} has no module named {target_name!r}"
                ) from error
            if not isinstance(module, nn.Conv2d):
                raise TypeError(
                    f"Target {target_name} is {type(module).__name__}, not Conv2d"
                )

        if self.expects_all_model_convolutions:
            actual_convolutions = tuple(
                name
                for name, module in model.named_modules()
                if isinstance(module, nn.Conv2d)
            )
            if target_names != actual_convolutions:
                missing = sorted(set(actual_convolutions) - set(target_names))
                extra = sorted(set(target_names) - set(actual_convolutions))
                raise AssertionError(
                    f"{self.model_name} strategy must contain every Conv2d in model "
                    f"order; missing={missing}, extra={extra}"
                )
        return target_names

    def select_for_refresh(
        self,
        rng: SamplingRandom = random,
    ) -> RefreshLayerSelection:
        """Select active units without replacement within this refresh."""

        sampled = tuple(rng.sample(self.sampled_units, self.sampled_unit_count))
        active_units = (*self.always_active_units, *sampled)
        target_lookup = dict(self.unit_targets)
        targets_by_unit = tuple(
            (unit_name, target_lookup[unit_name]) for unit_name in active_units
        )
        target_names = tuple(
            target
            for _, targets in targets_by_unit
            for target in targets
        )
        return RefreshLayerSelection(
            model_name=self.model_name,
            active_units=active_units,
            target_names=target_names,
            targets_by_unit=targets_by_unit,
        )


def _one_unit_per_convolution(
    names: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple((name, (name,)) for name in names)


def _googlenet_unit_targets() -> tuple[tuple[str, tuple[str, ...]], ...]:
    units: list[tuple[str, tuple[str, ...]]] = [
        ("stem", GOOGLENET_STEM_CONVOLUTIONS)
    ]
    for unit_name in GOOGLENET_SAMPLED_INCEPTION_UNITS:
        suffixes = (
            GOOGLENET_INCEPTION4C_SUFFIXES
            if unit_name == "inception4c"
            else GOOGLENET_FULL_INCEPTION_SUFFIXES
        )
        units.append(
            (
                unit_name,
                tuple(f"{unit_name}.{suffix}" for suffix in suffixes),
            )
        )
    return tuple(units)


MODEL_LAYER_STRATEGIES = {
    "alexnet": ModelLayerStrategy(
        model_name="alexnet",
        unit_targets=_one_unit_per_convolution(ALEXNET_CONVOLUTIONS),
        always_active_units=ALEXNET_CONVOLUTIONS,
        expects_all_model_convolutions=True,
    ),
    "vgg16": ModelLayerStrategy(
        model_name="vgg16",
        unit_targets=_one_unit_per_convolution(VGG16_CONVOLUTIONS),
        always_active_units=VGG16_CONVOLUTIONS,
        expects_all_model_convolutions=True,
    ),
    "vgg19": ModelLayerStrategy(
        model_name="vgg19",
        unit_targets=_one_unit_per_convolution(VGG19_CONVOLUTIONS),
        always_active_units=VGG19_CONVOLUTIONS,
        expects_all_model_convolutions=True,
    ),
    "googlenet": ModelLayerStrategy(
        model_name="googlenet",
        unit_targets=_googlenet_unit_targets(),
        always_active_units=("stem",),
        sampled_units=GOOGLENET_SAMPLED_INCEPTION_UNITS,
        sampled_unit_count=2,
    ),
}


def get_model_layer_strategy(model_name: str) -> ModelLayerStrategy | None:
    """Return ``None`` for ResNet-152 so its existing path remains untouched."""

    normalized_name = model_name.lower()
    if normalized_name == RESNET152_MODEL_NAME:
        return None
    try:
        return MODEL_LAYER_STRATEGIES[normalized_name]
    except KeyError as error:
        raise ValueError(
            f"Unsupported surrogate model {model_name!r}; "
            f"expected one of {SUPPORTED_MODEL_NAMES}"
        ) from error


def validate_non_resnet_configuration(args) -> None:
    """Validate aligned-HPSR arguments for the four new model strategies.

    ResNet-152 must continue to use the existing
    ``validate_multi_configuration`` function instead of this one.
    """

    model_name = str(args.surrogate_model).lower()
    if model_name not in NON_RESNET_MODEL_NAMES:
        raise ValueError(
            "validate_non_resnet_configuration only accepts "
            f"{NON_RESNET_MODEL_NAMES}, got {args.surrogate_model!r}"
        )
    if args.prior != "hybrid":
        raise ValueError("Aligned multi-model LoRA-HPSR supports hybrid prior only")

    for argument_name in (
        "batch_size",
        "patience_interval",
        "num_copies",
        "max_iter",
        "lora_rank",
        "lora_refresh_interval",
        "lora_inner_steps",
        "lora_batch_size",
        "probe_batch_size",
        "probe_interval",
    ):
        if getattr(args, argument_name) <= 0:
            raise ValueError(f"--{argument_name} must be positive")

    if args.checkpoint_interval < 0:
        raise ValueError("--checkpoint_interval must be non-negative")

    data_path = Path(args.data_path)
    if not data_path.is_dir():
        raise FileNotFoundError(f"ImageNet validation path not found: {data_path}")
    if args.uap_path is None:
        synthetic_data_root = Path(args.synthetic_data_root)
        if not synthetic_data_root.is_dir():
            raise FileNotFoundError(
                f"Synthetic data path not found: {synthetic_data_root}"
            )


__all__ = [
    "ALEXNET_CONVOLUTIONS",
    "GOOGLENET_INCEPTION4C_SUFFIXES",
    "GOOGLENET_SAMPLED_INCEPTION_UNITS",
    "GOOGLENET_STEM_CONVOLUTIONS",
    "MODEL_LAYER_STRATEGIES",
    "ModelLayerStrategy",
    "NON_RESNET_MODEL_NAMES",
    "RESNET152_MODEL_NAME",
    "RefreshLayerSelection",
    "SUPPORTED_MODEL_NAMES",
    "VGG16_CONVOLUTIONS",
    "VGG19_CONVOLUTIONS",
    "get_model_layer_strategy",
    "validate_non_resnet_configuration",
]
