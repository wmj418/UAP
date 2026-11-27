"""Diagnostics comparing the untouched base model with the current LoRA variant.

All diagnostic computations live here so the aligned HPSR loop only needs to
pass the tensors that it already created for the real UAP update.  Diagnostic
gradients are obtained with ``torch.autograd.grad`` and are never accumulated
into ``delta.grad``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from loss import kd_loss, l2_layer_loss, l2_layer_loss_weight


PRIOR_NAMES = ("gauss", "jigsaw", "perlin")
DEFAULT_DIAGNOSTIC_INTERVAL = 50


def should_run_diagnostics(
    iteration_index: int,
    refresh_metrics: Any,
    interval: int = DEFAULT_DIAGNOSTIC_INTERVAL,
) -> bool:
    """Run after the fresh LoRA updates at UAP iterations 1, 51, 101, ..."""

    return refresh_metrics is not None and iteration_index % interval == 0


def _dynamic_prior_weights(
    values: Mapping[str, torch.Tensor],
    sharpness: float,
) -> dict[str, float]:
    """Pure equivalent of HPSR ``compute_prior_weights`` without printing."""

    value_tensor = torch.tensor(
        [float(values[name].detach().mean().item()) for name in PRIOR_NAMES],
        dtype=torch.float32,
    )
    mean = value_tensor.mean()
    normalized_difference = (value_tensor - mean).abs().clamp(min=1e-3)
    scores = (1.0 / normalized_difference) ** sharpness
    normalized_scores = scores / scores.sum()
    return {
        name: float(normalized_scores[index].item())
        for index, name in enumerate(PRIOR_NAMES)
    }


@torch.no_grad()
def _base_prior_weights(
    base_model,
    semantic_inputs: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]],
    sharpness: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Let the base model compute its own weights on the exact current inputs."""

    main_differences: dict[str, torch.Tensor] = {}
    near_differences: dict[str, torch.Tensor] = {}
    base_model.eval()
    for name in PRIOR_NAMES:
        semantic_delta, semantic_delta_near, semantic_prior, prior_args = (
            semantic_inputs[name]
        )
        prior_logits = base_model(semantic_prior)
        main_differences[name] = kd_loss(
            base_model(semantic_delta), prior_logits, T=prior_args.temper
        )
        near_differences[name] = kd_loss(
            base_model(semantic_delta_near), prior_logits, T=prior_args.temper
        )
    return (
        _dynamic_prior_weights(main_differences, sharpness),
        _dynamic_prior_weights(near_differences, sharpness),
    )


def _one_hpsr_loss(
    model,
    semantic_delta: torch.Tensor,
    semantic_prior: torch.Tensor,
    prior_args,
    num_copies: int,
    device: torch.device,
    re_weight: bool,
) -> torch.Tensor:
    if re_weight:
        return l2_layer_loss_weight(
            model,
            semantic_delta,
            semantic_prior,
            prior_args,
            num_copies,
            device,
        )
    return l2_layer_loss(model, semantic_delta, prior_args, device)


def _base_component_values_and_gradients(
    model,
    delta: torch.Tensor,
    semantic_inputs: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]],
    num_copies: int,
    device: torch.device,
    re_weight: bool,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    """Evaluate base components one at a time to limit diagnostic GPU memory."""

    values: dict[str, float] = {}
    near_values: dict[str, float] = {}
    gradients: dict[str, torch.Tensor] = {}
    near_gradients: dict[str, torch.Tensor] = {}
    for name in PRIOR_NAMES:
        semantic_delta, semantic_delta_near, semantic_prior, prior_args = (
            semantic_inputs[name]
        )
        component = _one_hpsr_loss(
            model,
            semantic_delta,
            semantic_prior,
            prior_args,
            num_copies,
            device,
            re_weight,
        )
        values[name] = float(component.detach().item())
        gradients[name] = torch.autograd.grad(
            component, delta, retain_graph=True, create_graph=False
        )[0].detach()
        del component

        near_component = _one_hpsr_loss(
            model,
            semantic_delta_near,
            semantic_prior,
            prior_args,
            num_copies,
            device,
            re_weight,
        )
        near_values[name] = float(near_component.detach().item())
        near_gradients[name] = torch.autograd.grad(
            near_component, delta, retain_graph=True, create_graph=False
        )[0].detach()
        del near_component
    return values, near_values, gradients, near_gradients


def _combine_component_gradients(
    values: Mapping[str, float],
    near_values: Mapping[str, float],
    gradients: Mapping[str, torch.Tensor],
    near_gradients: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    near_weights: Mapping[str, float],
    alpha: float,
) -> torch.Tensor:
    loss_value = sum(values[name] * weights[name] for name in PRIOR_NAMES)
    near_loss_value = sum(
        near_values[name] * near_weights[name] for name in PRIOR_NAMES
    )
    loss_gradient = sum(
        (gradients[name] * weights[name] for name in PRIOR_NAMES),
        torch.zeros_like(next(iter(gradients.values()))),
    )
    near_loss_gradient = sum(
        (near_gradients[name] * near_weights[name] for name in PRIOR_NAMES),
        torch.zeros_like(next(iter(near_gradients.values()))),
    )
    difference = loss_value - near_loss_value
    difference_sign = 1.0 if difference > 0 else -1.0 if difference < 0 else 0.0
    return loss_gradient + alpha * difference_sign * (
        loss_gradient - near_loss_gradient
    )


def _gradient_metrics(
    base_gradient: torch.Tensor,
    variant_gradient: torch.Tensor,
) -> tuple[float, float]:
    base_flat = base_gradient.detach().reshape(1, -1)
    variant_flat = variant_gradient.detach().reshape(1, -1)
    cosine = F.cosine_similarity(base_flat, variant_flat, dim=1, eps=1e-12)
    norm_ratio = variant_flat.norm(p=2) / base_flat.norm(p=2).clamp_min(1e-12)
    return float(cosine.item()), float(norm_ratio.item())


def _format_weights(weights: Mapping[str, float]) -> str:
    return "/".join(f"{weights[name]:.4f}" for name in PRIOR_NAMES)


def compare_base_variant(
    *,
    iteration_index: int,
    controller,
    refresh_metrics,
    delta: torch.Tensor,
    variant_loss_total: torch.Tensor,
    semantic_inputs: Mapping[
        str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]
    ],
    variant_weights: Mapping[str, float],
    variant_near_weights: Mapping[str, float],
    num_copies: int,
    args,
    device: torch.device,
) -> None:
    """Print one base/variant diagnostic record without changing UAP gradients."""

    base_model = controller.base_model
    trainer = controller.trainer

    # A fixed held-out synthetic probe makes results comparable over time.  The
    # perturbation is the current UAP before this iteration's optimizer step.
    probe = trainer._evaluate_pixels(
        trainer.probe_pixels,
        trainer.probe_folder_labels,
        delta,
    )

    base_weights, base_near_weights = _base_prior_weights(
        base_model,
        semantic_inputs,
        sharpness=args.sharpness,
    )
    (
        base_values,
        base_near_values,
        base_gradients,
        base_near_gradients,
    ) = _base_component_values_and_gradients(
        base_model,
        delta,
        semantic_inputs,
        num_copies,
        device,
        re_weight=bool(args.re_weight),
    )
    base_same_gradient = _combine_component_gradients(
        base_values,
        base_near_values,
        base_gradients,
        base_near_gradients,
        variant_weights,
        variant_near_weights,
        args.alpha,
    )
    base_self_gradient = _combine_component_gradients(
        base_values,
        base_near_values,
        base_gradients,
        base_near_gradients,
        base_weights,
        base_near_weights,
        args.alpha,
    )

    # retain_graph=True keeps the original aligned ``loss_total.backward()``
    # immediately after this diagnostic call unchanged.
    variant_gradient = torch.autograd.grad(
        variant_loss_total,
        delta,
        retain_graph=True,
        create_graph=False,
    )[0]
    same_cosine, same_norm_ratio = _gradient_metrics(
        base_same_gradient, variant_gradient
    )
    self_cosine, self_norm_ratio = _gradient_metrics(
        base_self_gradient, variant_gradient
    )
    relative_updates = ",".join(
        f"{name}={value:.6f}"
        for name, value in refresh_metrics.relative_updates.items()
    )

    print(f"[Base/Variant diagnostic @ UAP iter {iteration_index + 1}]")
    print(f"blocks={','.join(refresh_metrics.active_blocks)}")
    print(
        "lora_loss: "
        f"clean={refresh_metrics.clean_loss:.6f}, "
        f"adv={refresh_metrics.adversarial_loss:.6f}, "
        f"total={refresh_metrics.total_loss:.6f}"
    )
    print(f"relative_update: {relative_updates}")
    print(
        "probe_disagreement: "
        f"clean={probe.clean_disagreement:.6f}, "
        f"adv={probe.adversarial_disagreement:.6f}"
    )
    print(
        "prior_weights(g/j/p): "
        f"variant={_format_weights(variant_weights)}, "
        f"base={_format_weights(base_weights)}"
    )
    print(
        "gradient_same_variant_weights: "
        f"cosine={same_cosine:.6f}, norm_ratio={same_norm_ratio:.6f}"
    )
    print(
        "gradient_each_own_weights: "
        f"cosine={self_cosine:.6f}, norm_ratio={self_norm_ratio:.6f}"
    )


__all__ = ["compare_base_variant", "should_run_diagnostics"]
