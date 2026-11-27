"""Common base-vs-static-surrogate diagnostics for static HPSR experiments."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from functions import get_data_loader
from loss import get_fooling_rate, get_gauss_prior, get_jigsaw, get_perlin_prior
from strategy import (
    curriculum_strategy_gauss_resnet152,
    curriculum_strategy_jigsaw_resnet152,
    curriculum_strategy_perlin_resnet152,
)

from ...online_hpsr import (
    _build_semantic_inputs,
    _normalize_imagenet,
    _one_model_hpsr_losses,
    _synthetic_transform,
    capture_rng_state,
    restore_rng_state,
    seed_all,
)
from ...synthetic_dataset import SyntheticClassDataset
from .dynamic_hpsr import _format_diversity
from .trainer import _batch_metrics
from .variant_only.variant_only_hpsr import _gradient_diversity, _model_input_gradients
from .variant_only.hpsr_aligned.base_variant_diagnostics import (
    _base_component_values_and_gradients,
    _base_prior_weights,
    _combine_component_gradients,
    _gradient_metrics,
)


DEFAULT_SYNTHETIC_DATA = Path(
    "/mnt/experiment_data/tanzhi/PSP_UAP/wmj/"
    "artifitial_imgs1/focus_logit(max)/resnet152"
)


def add_static_diagnostic_arguments(parser) -> None:
    parser.add_argument(
        "--synthetic_data_root",
        type=Path,
        default=DEFAULT_SYNTHETIC_DATA,
        help="Held-out synthetic probe root; never used to update the static model",
    )
    parser.add_argument("--synthetic_val_fraction", type=float, default=0.2)
    parser.add_argument("--probe_batch_size", type=int, default=64)
    parser.add_argument("--diagnostic_seed", type=int, default=126)
    parser.add_argument(
        "--skip_static_diagnostics",
        action="store_true",
        help="Skip final base-vs-static prediction and HPSR-gradient diagnostics",
    )
    parser.add_argument(
        "--diagnostics_only",
        action="store_true",
        help="With --uap_path, print diagnostics without repeating target-model evaluation",
    )


def validate_static_diagnostic_arguments(args) -> None:
    args.synthetic_data_root = args.synthetic_data_root.expanduser().resolve()
    if args.probe_batch_size <= 0:
        raise ValueError("--probe_batch_size must be positive")
    if not 0.0 < args.synthetic_val_fraction < 1.0:
        raise ValueError("--synthetic_val_fraction must be in (0, 1)")
    if not args.skip_static_diagnostics and not args.synthetic_data_root.is_dir():
        raise FileNotFoundError(
            f"Synthetic diagnostic data not found: {args.synthetic_data_root}"
        )
    if args.diagnostics_only and args.uap_path is None:
        raise ValueError("--diagnostics_only requires --uap_path")


def _load_base_resnet152(device: torch.device) -> nn.Module:
    try:
        model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
    except (AttributeError, TypeError):
        model = models.resnet152(pretrained=True)
    return model.to(device).eval().requires_grad_(False)


def _fixed_probe(args):
    rng_state = capture_rng_state()
    seed_all(args.diagnostic_seed)
    try:
        dataset = SyntheticClassDataset(
            args.synthetic_data_root,
            split="val",
            transform=_synthetic_transform(),
            val_fraction=args.synthetic_val_fraction,
            split_seed=args.diagnostic_seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=min(args.probe_batch_size, len(dataset)),
            shuffle=True,
            generator=torch.Generator().manual_seed(args.diagnostic_seed + 1),
            num_workers=0,
            drop_last=False,
        )
        pixels, folder_labels = next(iter(loader))
    finally:
        restore_rng_state(rng_state)
    return pixels, folder_labels, dataset.summary()


@torch.no_grad()
def _prediction_metrics(
    base_model: nn.Module,
    variant_model: nn.Module,
    pixels: torch.Tensor,
    folder_labels: torch.Tensor,
    delta: torch.Tensor,
    device: torch.device,
    *,
    variant_has_internal_normalizer: bool,
    chunk_size: int = 16,
):
    pixels = pixels.to(device)
    folder_labels = folder_labels.to(device)
    adversarial_pixels = torch.clamp(pixels + delta.detach(), 0.0, 1.0)
    base_clean_inputs = _normalize_imagenet(pixels)
    base_adversarial_inputs = _normalize_imagenet(adversarial_pixels)
    if variant_has_internal_normalizer:
        variant_clean_inputs = pixels
        variant_adversarial_inputs = adversarial_pixels
    else:
        variant_clean_inputs = base_clean_inputs
        variant_adversarial_inputs = base_adversarial_inputs

    def chunks(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                model(inputs[start : start + chunk_size])
                for start in range(0, inputs.size(0), chunk_size)
            ],
            dim=0,
        )

    return _batch_metrics(
        chunks(base_model, base_clean_inputs),
        chunks(base_model, base_adversarial_inputs),
        chunks(variant_model, variant_clean_inputs),
        chunks(variant_model, variant_adversarial_inputs),
        folder_labels,
    )


@torch.no_grad()
def _variant_fooling_rate(
    model: nn.Module,
    delta: torch.Tensor,
    loader,
    device: torch.device,
    *,
    internal_normalizer: bool,
) -> float:
    flipped = 0
    total = 0
    for images, _ in loader:
        images = images.to(device)
        adversarial = torch.clamp(images + delta, 0.0, 1.0)
        if not internal_normalizer:
            images = _normalize_imagenet(images)
            adversarial = _normalize_imagenet(adversarial)
        clean_predictions = model(images).argmax(dim=1)
        adversarial_predictions = model(adversarial).argmax(dim=1)
        flipped += clean_predictions.ne(adversarial_predictions).sum().item()
        total += images.size(0)
    if total == 0:
        raise ValueError("Empty ImageNet diagnostic loader")
    return flipped / total


def _hybrid_gradient_metrics(
    base_model: nn.Module,
    variant_model: nn.Module,
    delta: torch.Tensor,
    args,
    device: torch.device,
    *,
    base_p_rate: float,
    variant_p_rate: float,
):
    if args.prior != "hybrid":
        raise ValueError("Static gradient diagnostics currently require hybrid prior")
    base_args = copy.deepcopy(args)
    variant_args = copy.deepcopy(args)
    base_args.p_rate = base_p_rate
    variant_args.p_rate = variant_p_rate

    base_prior_args = {
        "gauss": curriculum_strategy_gauss_resnet152(1, copy.deepcopy(base_args)),
        "jigsaw": curriculum_strategy_jigsaw_resnet152(1, copy.deepcopy(base_args)),
        "perlin": curriculum_strategy_perlin_resnet152(1, copy.deepcopy(base_args)),
    }
    variant_prior_args = {
        "gauss": curriculum_strategy_gauss_resnet152(1, copy.deepcopy(variant_args)),
        "jigsaw": curriculum_strategy_jigsaw_resnet152(1, copy.deepcopy(variant_args)),
        "perlin": curriculum_strategy_perlin_resnet152(1, copy.deepcopy(variant_args)),
    }

    gauss_batch = get_gauss_prior(args=variant_prior_args["gauss"])
    jigsaw_batch = get_jigsaw(delta, variant_prior_args["jigsaw"], filter=True)
    perlin_batch = get_perlin_prior(args=variant_prior_args["perlin"])
    if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
        raise RuntimeError("Failed to construct hybrid priors for static diagnostics")

    deltas = delta.repeat(args.num_copies * gauss_batch.size(0), 1, 1, 1)
    # A deterministic common neighboring point is used because the final UAP
    # checkpoint does not store HPSR's previous iteration gradient.
    delta_near = torch.clamp(
        delta - args.neighbor_step * delta.sign(),
        -args.epsilon,
        args.epsilon,
    )
    deltas_near = delta_near.repeat(args.num_copies * gauss_batch.size(0), 1, 1, 1)
    prior_inputs = {
        "gauss": _build_semantic_inputs(
            gauss_batch,
            deltas,
            deltas_near,
            variant_prior_args["gauss"],
            args.num_copies,
            device,
        ),
        "jigsaw": _build_semantic_inputs(
            jigsaw_batch,
            deltas,
            deltas_near,
            variant_prior_args["jigsaw"],
            args.num_copies,
            device,
        ),
        "perlin": _build_semantic_inputs(
            perlin_batch,
            deltas,
            deltas_near,
            variant_prior_args["perlin"],
            args.num_copies,
            device,
        ),
    }
    base_current, base_near, base_values = _model_input_gradients(
        base_model, prior_inputs, base_prior_args, base_args, device
    )
    variant_current, variant_near, variant_values = _model_input_gradients(
        variant_model, prior_inputs, variant_prior_args, variant_args, device
    )
    current_cosine, current_norm_ratio = _gradient_diversity(
        base_current, variant_current
    )
    near_cosine, near_norm_ratio = _gradient_diversity(base_near, variant_near)
    return {
        "current_cosine": current_cosine,
        "current_norm_ratio": current_norm_ratio,
        "near_cosine": near_cosine,
        "near_norm_ratio": near_norm_ratio,
        "base_loss": float(base_values[0].item()),
        "base_near_loss": float(base_values[1].item()),
        "variant_loss": float(variant_values[0].item()),
        "variant_near_loss": float(variant_values[1].item()),
    }


class StaticTrainingGradientDiagnostics:
    """Print aligned Base/Static-LoRA gradients at fooling-rate checks only."""

    def __init__(self, variant_model: nn.Module, args, device: torch.device) -> None:
        self.variant_model = variant_model
        self.args = args
        self.device = device
        self.base_model: nn.Module | None = None
        self.has_run = False

    def close(self) -> None:
        if self.base_model is not None:
            del self.base_model
            self.base_model = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def __call__(
        self,
        *,
        iteration: int,
        delta: torch.Tensor,
        previous_gradient: torch.Tensor,
    ) -> None:
        if self.args.prior != "hybrid":
            return

        rng_state = capture_rng_state()
        diagnostic_seed = self.args.diagnostic_seed + int(iteration)
        seed_all(diagnostic_seed)
        np.random.seed(diagnostic_seed)
        try:
            if self.base_model is None:
                self.base_model = _load_base_resnet152(self.device)
            metrics = self._compute(
                iteration=iteration,
                delta=delta,
                previous_gradient=previous_gradient,
            )
        finally:
            restore_rng_state(rng_state)
            # Do not keep the extra reference model resident between checks.
            self.close()

        self.has_run = True
        print(
            f"[Aligned Base/Static-LoRA gradient diagnostic @ UAP iter {iteration}] "
            "point=post_update_clamped_uap "
            "near=delta-neighbor_step*sign(latest_training_gradient) "
            "near_clamp=false"
        )
        print(
            "prior_weights(g/j/p): "
            f"variant={metrics['variant_weights']}, "
            f"base={metrics['base_weights']}"
        )
        print(
            "gradient_same_variant_weights: "
            f"cosine={metrics['same_cosine']:.6f}, "
            f"norm_ratio={metrics['same_norm_ratio']:.6f}"
        )
        print(
            "gradient_each_own_weights: "
            f"cosine={metrics['own_cosine']:.6f}, "
            f"norm_ratio={metrics['own_norm_ratio']:.6f}"
        )

    @staticmethod
    def _format_weights(weights: dict[str, float]) -> str:
        return "/".join(
            f"{weights[name]:.4f}" for name in ("gauss", "jigsaw", "perlin")
        )

    def _compute(
        self,
        *,
        iteration: int,
        delta: torch.Tensor,
        previous_gradient: torch.Tensor,
    ) -> dict[str, float | str]:
        # A fresh leaf preserves the trained UAP while allowing an exact
        # full-objective derivative with respect to delta for this diagnostic.
        diagnostic_delta = delta.detach().clone().requires_grad_(True)
        previous_gradient = previous_gradient.detach().to(diagnostic_delta)

        variant_args = copy.deepcopy(self.args)
        variant_args.p_rate = self.args.p_rate
        variant_prior_args = {
            "gauss": curriculum_strategy_gauss_resnet152(
                iteration, copy.deepcopy(variant_args)
            ),
            "jigsaw": curriculum_strategy_jigsaw_resnet152(
                iteration, copy.deepcopy(variant_args)
            ),
            "perlin": curriculum_strategy_perlin_resnet152(
                iteration, copy.deepcopy(variant_args)
            ),
        }

        gauss_batch = get_gauss_prior(args=variant_prior_args["gauss"])
        jigsaw_batch = get_jigsaw(
            diagnostic_delta, variant_prior_args["jigsaw"], filter=True
        )
        perlin_batch = get_perlin_prior(args=variant_prior_args["perlin"])
        if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
            raise RuntimeError("Failed to construct aligned static diagnostic priors")

        copies = self.args.num_copies * gauss_batch.size(0)
        deltas = diagnostic_delta.repeat(copies, 1, 1, 1)
        # Match original/aligned HPSR: use the real latest training gradient and
        # deliberately do not clamp the temporary neighboring point.
        delta_near = diagnostic_delta - (
            self.args.neighbor_step * previous_gradient.sign()
        )
        deltas_near = delta_near.repeat(copies, 1, 1, 1)
        prior_inputs = {
            "gauss": _build_semantic_inputs(
                gauss_batch,
                deltas,
                deltas_near,
                variant_prior_args["gauss"],
                self.args.num_copies,
                self.device,
            ),
            "jigsaw": _build_semantic_inputs(
                jigsaw_batch,
                deltas,
                deltas_near,
                variant_prior_args["jigsaw"],
                self.args.num_copies,
                self.device,
            ),
            "perlin": _build_semantic_inputs(
                perlin_batch,
                deltas,
                deltas_near,
                variant_prior_args["perlin"],
                self.args.num_copies,
                self.device,
            ),
        }
        semantic_inputs = {
            name: (current, near, clean, variant_prior_args[name])
            for name, (current, clean, near) in prior_inputs.items()
        }

        variant_loss, variant_near_loss, variant_weights, variant_near_weights = (
            _one_model_hpsr_losses(
                self.variant_model,
                prior_inputs,
                variant_prior_args,
                self.args.num_copies,
                self.device,
                self.args.sharpness,
                self.args.re_weight,
            )
        )
        variant_total = variant_loss + self.args.alpha * torch.abs(
            variant_loss - variant_near_loss
        )
        variant_gradient = torch.autograd.grad(
            variant_total,
            diagnostic_delta,
            retain_graph=True,
            create_graph=False,
        )[0]

        assert self.base_model is not None
        base_weights, base_near_weights = _base_prior_weights(
            self.base_model,
            semantic_inputs,
            sharpness=self.args.sharpness,
        )
        (
            base_values,
            base_near_values,
            base_gradients,
            base_near_gradients,
        ) = _base_component_values_and_gradients(
            self.base_model,
            diagnostic_delta,
            semantic_inputs,
            self.args.num_copies,
            self.device,
            re_weight=bool(self.args.re_weight),
        )
        base_same_gradient = _combine_component_gradients(
            base_values,
            base_near_values,
            base_gradients,
            base_near_gradients,
            variant_weights,
            variant_near_weights,
            self.args.alpha,
        )
        base_own_gradient = _combine_component_gradients(
            base_values,
            base_near_values,
            base_gradients,
            base_near_gradients,
            base_weights,
            base_near_weights,
            self.args.alpha,
        )
        same_cosine, same_norm_ratio = _gradient_metrics(
            base_same_gradient, variant_gradient
        )
        own_cosine, own_norm_ratio = _gradient_metrics(
            base_own_gradient, variant_gradient
        )
        return {
            "variant_weights": self._format_weights(variant_weights),
            "base_weights": self._format_weights(base_weights),
            "same_cosine": same_cosine,
            "same_norm_ratio": same_norm_ratio,
            "own_cosine": own_cosine,
            "own_norm_ratio": own_norm_ratio,
        }


def run_static_diagnostics(
    variant_model: nn.Module,
    delta: torch.Tensor,
    args,
    device: torch.device,
    *,
    variant_name: str,
    variant_has_internal_normalizer: bool,
    base_p_rate: float,
    variant_p_rate: float,
    skip_gradient_metrics: bool = False,
) -> None:
    """Print variant-only-compatible diagnostics without changing UAP training."""
    if args.skip_static_diagnostics:
        print("[Static diagnostics] skipped by --skip_static_diagnostics")
        return
    print(
        f"[Static diagnostics] variant={variant_name} reference=pretrained_resnet152 "
        f"base_p_rate={base_p_rate} variant_p_rate={variant_p_rate}"
    )
    base_model = _load_base_resnet152(device)
    try:
        pixels, folder_labels, summary = _fixed_probe(args)
        print(f"Synthetic fixed probe: {summary}")
        metrics = _prediction_metrics(
            base_model,
            variant_model,
            pixels,
            folder_labels,
            delta,
            device,
            variant_has_internal_normalizer=variant_has_internal_normalizer,
        )
        print(_format_diversity("Fixed probe diversity", metrics))

        diagnostic_loader, _ = get_data_loader(
            args.val_dataset_name,
            str(args.data_path),
            surrogate_model="resnet152",
            batch_size=args.batch_size,
            shuffle=False,
            analyze=False,
            seed=args.diagnostic_seed,
        )
        base_fooling_rate = get_fooling_rate(
            base_model,
            torch.clamp(delta, -args.epsilon, args.epsilon),
            diagnostic_loader,
            device,
        )
        # Rebuild the loader because iterating the first loader may consume its
        # sampler state and we want both models evaluated on the identical split.
        diagnostic_loader, _ = get_data_loader(
            args.val_dataset_name,
            str(args.data_path),
            surrogate_model="resnet152",
            batch_size=args.batch_size,
            shuffle=False,
            analyze=False,
            seed=args.diagnostic_seed,
        )
        variant_fooling_rate = _variant_fooling_rate(
            variant_model,
            torch.clamp(delta, -args.epsilon, args.epsilon),
            diagnostic_loader,
            device,
            internal_normalizer=variant_has_internal_normalizer,
        )
        print(
            "[Static diagnostic fooling rates] "
            f"base={base_fooling_rate:.8f} variant={variant_fooling_rate:.8f}"
        )

        if skip_gradient_metrics:
            print(
                "[Static gradient diagnostic] aligned full-objective metrics "
                "were printed at the UAP fooling-rate checks; legacy "
                "post-hoc input-gradient metrics were skipped."
            )
        else:
            gradient = _hybrid_gradient_metrics(
                base_model,
                variant_model,
                delta,
                args,
                device,
                base_p_rate=base_p_rate,
                variant_p_rate=variant_p_rate,
            )
            print(
                "[base diagnostic only] "
                f"loss={gradient['base_loss']:.6f} "
                f"near={gradient['base_near_loss']:.6f}"
            )
            print(
                f"[{variant_name} objective diagnostic only] "
                f"loss={gradient['variant_loss']:.6f} "
                f"near={gradient['variant_near_loss']:.6f}"
            )
            print(
                "[Legacy post-hoc input-gradient diagnostic only] "
                "point=final_uap_fixed_hybrid_priors "
                f"current_cosine={gradient['current_cosine']:.8f} "
                f"current_norm_ratio={gradient['current_norm_ratio']:.8f} "
                f"near_cosine={gradient['near_cosine']:.8f} "
                f"near_norm_ratio={gradient['near_norm_ratio']:.8f}"
            )
    finally:
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
