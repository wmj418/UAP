"""HPSR loop using only the current dynamic single-block LoRA variant."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from functions import get_data_loader
from loss import (
    get_fooling_rate,
    get_gauss_prior,
    get_jigsaw,
    get_perlin_prior,
    get_rate_of_saturation,
)
from strategy import (
    curriculum_strategy_gauss_resnet152,
    curriculum_strategy_jigsaw_resnet152,
    curriculum_strategy_perlin_resnet152,
)

from ...online_hpsr import _build_semantic_inputs
from ..multi_bottleneck.dynamic_hpsr import _format_diversity
from ..multi_bottleneck.variant_only.variant_only_hpsr import (
    _gradient_diversity,
    _model_input_gradients,
)
from .trainer import DynamicSingleBlockVariantOnlyTrainer


def psp_uap_dynamic_single_block_variant_only(
    base_model: nn.Module,
    variant_model: nn.Module,
    lora_trainer: DynamicSingleBlockVariantOnlyTrainer,
    args,
    device: torch.device,
) -> torch.Tensor:
    """Train HPSR-UAP using only the current one-bottleneck variant."""

    if args.prior != "hybrid":
        raise ValueError("Variant-only single-block LoRA-HPSR supports hybrid only")
    if args.lora_refresh_interval <= 0:
        raise ValueError("--lora_refresh_interval must be positive")

    base_model = base_model.to(device).eval().requires_grad_(False)
    variant_model = variant_model.to(device).eval().requires_grad_(False)

    max_iter = int(args.max_iter)
    xi_min, xi_max = -args.epsilon, args.epsilon
    delta = (xi_min - xi_max) * torch.rand(
        (1, 3, args.delta_size, args.delta_size), device=device
    ) + xi_max
    delta.requires_grad_(True)
    prev_grad = torch.zeros_like(delta)
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    print(
        "UAP objective: base_weight=0, dynamic_variant_weight=1; "
        "early_stop=dynamic_variant_only; "
        f"blocks_per_variant=1, R={args.lora_refresh_interval}, "
        f"K={args.lora_inner_steps}, probe_interval={args.probe_interval}"
    )

    val_loader, _ = get_data_loader(
        args.val_dataset_name,
        args.data_path,
        args.surrogate_model,
        batch_size=args.batch_size,
    )
    gauss_args = copy.deepcopy(args)
    jigsaw_args = copy.deepcopy(args)
    perlin_args = copy.deepcopy(args)
    prior_args = {
        "gauss": gauss_args,
        "jigsaw": jigsaw_args,
        "perlin": perlin_args,
    }

    sat_threshold = 0.00001
    sat_min = 0.5
    sat = 0.0
    sat_should_rescale = False
    iter_since_last_fooling = 0
    variant_no_improve_count = 0
    best_variant_fooling_rate = 0.0

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "midState" / (
        f"model={args.surrogate_model}_time={args.run_timestamp}_"
        "variant=dynamic_single_block_variant_only_"
        f"K={args.lora_inner_steps}_R={args.lora_refresh_interval}_"
        "base_weight=0_variant_weight=1_stop=variant_only"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint directory: {checkpoint_dir}")

    for iteration_index in tqdm(
        range(max_iter), desc="VariantOnly-SingleBlock-HPSR"
    ):
        iter_num = iteration_index + 1
        iter_since_last_fooling += 1
        refreshed_this_iteration = (
            iteration_index % args.lora_refresh_interval == 0
        )

        if refreshed_this_iteration:
            metrics = lora_trainer.refresh(delta)
            print(
                f"[LoRA refresh {metrics.refresh_index} @ UAP iter {iter_num}] "
                f"block={metrics.stage}.{metrics.block_index} "
                f"targets={','.join(metrics.target_names)} "
                f"active_params={metrics.active_parameters:,} "
                f"clean={metrics.clean_loss:.6f} "
                f"adv={metrics.adversarial_loss:.6f} "
                f"total={metrics.total_loss:.6f}"
            )
            print(_format_diversity("Train diversity", metrics.train))
            print(
                "[LoRA relative updates] "
                + " ".join(
                    f"{block}={value:.8f}"
                    for block, value in metrics.relative_updates.items()
                )
            )
            if metrics.probe is not None:
                print(_format_diversity("Fixed probe diversity", metrics.probe))

        optimizer.zero_grad(set_to_none=True)
        gauss_args = curriculum_strategy_gauss_resnet152(iter_num, gauss_args)
        jigsaw_args = curriculum_strategy_jigsaw_resnet152(iter_num, jigsaw_args)
        perlin_args = curriculum_strategy_perlin_resnet152(iter_num, perlin_args)
        prior_args = {
            "gauss": gauss_args,
            "jigsaw": jigsaw_args,
            "perlin": perlin_args,
        }
        gauss_batch = get_gauss_prior(args=gauss_args)
        jigsaw_batch = get_jigsaw(delta, jigsaw_args, filter=True)
        perlin_batch = get_perlin_prior(args=perlin_args)
        if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
            raise RuntimeError("Failed to generate one or more hybrid priors")

        deltas = delta.repeat(args.num_copies * gauss_batch.size(0), 1, 1, 1)
        delta_near = delta - args.neighbor_step * prev_grad.sign()
        deltas_near = delta_near.repeat(
            args.num_copies * gauss_batch.size(0), 1, 1, 1
        )
        prior_inputs = {
            "gauss": _build_semantic_inputs(
                gauss_batch,
                deltas,
                deltas_near,
                gauss_args,
                args.num_copies,
                device,
            ),
            "jigsaw": _build_semantic_inputs(
                jigsaw_batch,
                deltas,
                deltas_near,
                jigsaw_args,
                args.num_copies,
                device,
            ),
            "perlin": _build_semantic_inputs(
                perlin_batch,
                deltas,
                deltas_near,
                perlin_args,
                args.num_copies,
                device,
            ),
        }

        base_current_grads = None
        base_near_grads = None
        if refreshed_this_iteration:
            base_current_grads, base_near_grads, base_values = (
                _model_input_gradients(
                    base_model, prior_inputs, prior_args, args, device
                )
            )
            base_loss, base_near_loss, base_weights, base_near_weights = base_values
            print(
                f"[base diagnostic only] loss={base_loss.item():.6f} "
                f"near={base_near_loss.item():.6f} "
                f"weights={base_weights} near_weights={base_near_weights}"
            )

        variant_current_grads, variant_near_grads, variant_values = (
            _model_input_gradients(
                variant_model, prior_inputs, prior_args, args, device
            )
        )
        variant_loss, variant_near_loss, variant_weights, variant_near_weights = (
            variant_values
        )
        print(
            f"[dynamic_variant objective] loss={variant_loss.item():.6f} "
            f"near={variant_near_loss.item():.6f} "
            f"weights={variant_weights} near_weights={variant_near_weights}"
        )

        if refreshed_this_iteration:
            current_cosine, current_norm_ratio = _gradient_diversity(
                base_current_grads, variant_current_grads
            )
            near_cosine, near_norm_ratio = _gradient_diversity(
                base_near_grads, variant_near_grads
            )
            print(
                "[UAP gradient diversity diagnostic only] "
                f"refresh={lora_trainer.refresh_index} "
                f"block={lora_trainer.active_stage}."
                f"{lora_trainer.active_block_index} "
                f"current_cosine={current_cosine:.8f} "
                f"current_norm_ratio={current_norm_ratio:.8f} "
                f"near_cosine={near_cosine:.8f} "
                f"near_norm_ratio={near_norm_ratio:.8f}"
            )
            del base_current_grads, base_near_grads

        difference_sign = float(
            torch.sign(variant_loss - variant_near_loss).item()
        )
        current_coefficient = 1.0 + args.alpha * difference_sign
        near_coefficient = -args.alpha * difference_sign
        loss_total = variant_loss + args.alpha * torch.abs(
            variant_loss - variant_near_loss
        )
        print(
            f"variant_only loss_total={loss_total.item():.6f}, "
            f"loss={variant_loss.item():.6f}, near={variant_near_loss.item():.6f}"
        )

        backward_tensors = []
        backward_gradients = []
        for prior_index, prior_name in enumerate(("gauss", "jigsaw", "perlin")):
            current_input, _, near_input = prior_inputs[prior_name]
            backward_tensors.extend((current_input, near_input))
            backward_gradients.extend(
                (
                    current_coefficient * variant_current_grads[prior_index],
                    near_coefficient * variant_near_grads[prior_index],
                )
            )
        torch.autograd.backward(backward_tensors, backward_gradients)
        if delta.grad is None:
            raise RuntimeError("UAP gradient is None")
        prev_grad = delta.grad.detach().clone()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        del variant_current_grads, variant_near_grads

        sat_previous = sat
        sat = get_rate_of_saturation(delta.detach().cpu().numpy(), xi_max)
        if abs(sat - sat_previous) < sat_threshold and sat > sat_min:
            sat_should_rescale = True

        if (
            args.checkpoint_interval > 0
            and iteration_index % args.checkpoint_interval == 0
        ):
            checkpoint_path = checkpoint_dir / (
                f"{args.surrogate_model}_{args.prior}_"
                "dynamic_single_block_variant_only_"
                f"K{args.lora_inner_steps}_R{args.lora_refresh_interval}_"
                f"iter_{iteration_index}.npy"
            )
            np.save(checkpoint_path, delta.detach().cpu().numpy())

        if iter_since_last_fooling > 400 or (
            sat_should_rescale and iter_since_last_fooling > 200
        ):
            iter_since_last_fooling = 0
            current_base_fooling_rate = get_fooling_rate(
                base_model,
                torch.clamp(delta, xi_min, xi_max),
                val_loader,
                device,
            )
            current_variant_fooling_rate = get_fooling_rate(
                variant_model,
                torch.clamp(delta, xi_min, xi_max),
                val_loader,
                device,
            )
            active_block = (
                f"{lora_trainer.active_stage}."
                f"{lora_trainer.active_block_index}"
            )
            print(
                "Latest base fooling rate (monitor only): "
                f"{current_base_fooling_rate}"
            )
            print(
                "Latest dynamic variant fooling rate (early-stop metric): "
                f"{current_variant_fooling_rate} (block={active_block})"
            )

            if current_variant_fooling_rate > best_variant_fooling_rate:
                best_variant_fooling_rate = current_variant_fooling_rate
                print(
                    "Best dynamic variant fooling rate thus far: "
                    f"{best_variant_fooling_rate}"
                )
            else:
                variant_no_improve_count += 1

            print(
                "Cumulative no-improvement count: "
                f"dynamic_variant={variant_no_improve_count}, "
                f"patience={args.patience_interval}; "
                "base_not_used_for_stopping=True"
            )
            if variant_no_improve_count >= args.patience_interval:
                print(
                    "Early stopping: dynamic variant cumulative no-improvement "
                    "count reached patience; base monitor did not control stopping."
                )
                break

        if sat_should_rescale:
            with torch.no_grad():
                if variant_no_improve_count < args.patience_interval - 1:
                    delta.div_(2.0)
                else:
                    delta.mul_(0.8)
            sat_should_rescale = False

    return delta.detach().clone()


__all__ = ["psp_uap_dynamic_single_block_variant_only"]
