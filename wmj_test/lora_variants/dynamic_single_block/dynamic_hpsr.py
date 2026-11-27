"""HPSR loop using the base model and one dynamic single-block variant."""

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

from ..online_hpsr import (
    _accumulate_gradients,
    _build_semantic_inputs,
    _make_leaf_inputs,
    _one_model_hpsr_losses,
)
from .targets import STAGE_BLOCKS
from .trainer import DynamicSingleBlockTrainer


def psp_uap_dynamic_single_block(
    base_model: nn.Module,
    variant_model: nn.Module,
    lora_trainer: DynamicSingleBlockTrainer,
    args,
    device: torch.device,
) -> torch.Tensor:
    """Train HPSR-UAP; only the model-gradient ensemble is method-specific."""

    if args.prior != "hybrid":
        raise ValueError("Dynamic single-block LoRA-HPSR supports hybrid prior only")
    if args.lora_refresh_interval <= 0:
        raise ValueError("--lora_refresh_interval must be positive")

    models = [base_model.to(device).eval(), variant_model.to(device).eval()]
    model_names = ("base", "dynamic_single_block")
    model_weights = (0.5, 0.5)
    for model in models:
        model.requires_grad_(False)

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
        "Model ensemble: base=0.5, dynamic_single_block=0.5; "
        f"refresh R={args.lora_refresh_interval}, K={args.lora_inner_steps}"
    )

    # Identical ImageNet loader and checking cadence to the HPSR baseline.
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
    base_no_improve_count = 0
    variant_no_improve_count = 0
    best_base_fooling_rate = 0.0
    best_variant_fooling_rates = {stage: 0.0 for stage in STAGE_BLOCKS}

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "midState" / (
        f"model={args.surrogate_model}_time={args.run_timestamp}_"
        f"variant=dynamic_single_block_K={args.lora_inner_steps}_"
        f"R={args.lora_refresh_interval}_stop=base_and_lora"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint directory: {checkpoint_dir}")

    for iteration_index in tqdm(range(max_iter), desc="DynamicBlock-LoRA-HPSR"):
        iter_num = iteration_index + 1
        iter_since_last_fooling += 1

        if iteration_index % args.lora_refresh_interval == 0:
            metrics = lora_trainer.refresh(delta)
            print(
                f"[LoRA refresh {metrics.refresh_index} @ UAP iter {iter_num}] "
                f"block={metrics.stage}.{metrics.block_index} "
                f"targets={','.join(metrics.target_names)} "
                f"active_params={metrics.active_parameters:,} "
                f"clean={metrics.clean_loss:.6f} "
                f"adv={metrics.adversarial_loss:.6f} "
                f"total={metrics.total_loss:.6f} "
                f"clean_agreement={100 * metrics.clean_agreement:.2f}% "
                f"folder_agreement={100 * metrics.folder_agreement:.2f}%"
            )

        optimizer.zero_grad(set_to_none=True)

        # Reuse the exact ResNet-152 hybrid curriculum from HPSR.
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

        ensemble_current_grads = None
        ensemble_near_grads = None
        model_loss_values = []
        model_near_loss_values = []
        for name, model, member_weight in zip(model_names, models, model_weights):
            leaf_inputs, current_leaves, near_leaves = _make_leaf_inputs(prior_inputs)
            model_loss, model_near_loss, weights, weights_near = (
                _one_model_hpsr_losses(
                    model,
                    leaf_inputs,
                    prior_args,
                    args.num_copies,
                    device,
                    args.sharpness,
                    args.re_weight,
                )
            )
            current_grads = torch.autograd.grad(model_loss, current_leaves)
            near_grads = torch.autograd.grad(model_near_loss, near_leaves)
            ensemble_current_grads = _accumulate_gradients(
                ensemble_current_grads, current_grads, member_weight
            )
            ensemble_near_grads = _accumulate_gradients(
                ensemble_near_grads, near_grads, member_weight
            )
            model_loss_values.append(model_loss.detach())
            model_near_loss_values.append(model_near_loss.detach())
            print(
                f"[{name}] loss={model_loss.item():.6f} "
                f"near={model_near_loss.item():.6f} "
                f"weights={weights} near_weights={weights_near}"
            )
            del leaf_inputs, current_leaves, near_leaves
            del current_grads, near_grads, model_loss, model_near_loss

        loss = 0.5 * model_loss_values[0] + 0.5 * model_loss_values[1]
        loss_near = 0.5 * model_near_loss_values[0] + 0.5 * model_near_loss_values[1]
        difference_sign = float(torch.sign(loss - loss_near).item())
        current_coefficient = 1.0 + args.alpha * difference_sign
        near_coefficient = -args.alpha * difference_sign
        loss_total = loss + args.alpha * torch.abs(loss - loss_near)
        print(
            f"ensemble loss_total={loss_total.item():.6f}, "
            f"loss={loss.item():.6f}, near={loss_near.item():.6f}"
        )

        backward_tensors = []
        backward_gradients = []
        for prior_index, prior_name in enumerate(("gauss", "jigsaw", "perlin")):
            current_input, _, near_input = prior_inputs[prior_name]
            backward_tensors.extend((current_input, near_input))
            backward_gradients.extend(
                (
                    current_coefficient * ensemble_current_grads[prior_index],
                    near_coefficient * ensemble_near_grads[prior_index],
                )
            )
        torch.autograd.backward(backward_tensors, backward_gradients)
        if delta.grad is None:
            raise RuntimeError("UAP gradient is None")
        prev_grad = delta.grad.detach().clone()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        sat_previous = sat
        sat = get_rate_of_saturation(delta.detach().cpu().numpy(), xi_max)
        if abs(sat - sat_previous) < sat_threshold and sat > sat_min:
            sat_should_rescale = True

        if (
            args.checkpoint_interval > 0
            and iteration_index % args.checkpoint_interval == 0
        ):
            checkpoint_path = checkpoint_dir / (
                f"{args.surrogate_model}_{args.prior}_dynamic_single_block_"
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
            active_stage = lora_trainer.active_stage
            active_block = lora_trainer.active_block_index
            if active_stage is None or active_block is None:
                raise RuntimeError("No active LoRA block during fooling-rate check")
            print(f"Latest base fooling rate: {current_base_fooling_rate}")
            print(
                "Latest dynamic variant fooling rate: "
                f"{current_variant_fooling_rate} "
                f"(block={active_stage}.{active_block})"
            )

            # Preserve the original HPSR cumulative (not consecutive) rule.
            if current_base_fooling_rate > best_base_fooling_rate:
                best_base_fooling_rate = current_base_fooling_rate
                print(f"Best base fooling rate thus far: {best_base_fooling_rate}")
            else:
                base_no_improve_count += 1

            stage_best = best_variant_fooling_rates[active_stage]
            if current_variant_fooling_rate > stage_best:
                best_variant_fooling_rates[active_stage] = current_variant_fooling_rate
                print(
                    f"Best {active_stage} variant fooling rate thus far: "
                    f"{current_variant_fooling_rate}"
                )
            else:
                variant_no_improve_count += 1

            print(
                "Stage variant bests: "
                + ", ".join(
                    f"{stage}={value:.6f}"
                    for stage, value in best_variant_fooling_rates.items()
                )
            )
            print(
                "Cumulative no-improvement counts: "
                f"base={base_no_improve_count}, "
                f"dynamic_variant={variant_no_improve_count}, "
                f"patience={args.patience_interval}"
            )
            if (
                base_no_improve_count >= args.patience_interval
                and variant_no_improve_count >= args.patience_interval
            ):
                print(
                    "Early stopping: both base and dynamic variant cumulative "
                    "no-improvement counts reached patience."
                )
                break

        # Keep the baseline saturation-rescaling decision tied to the base.
        if sat_should_rescale:
            with torch.no_grad():
                if base_no_improve_count < args.patience_interval - 1:
                    delta.div_(2.0)
                else:
                    delta.mul_(0.8)
            sat_should_rescale = False

    # As in HPSR, return the perturbation at stopping time, not a best snapshot.
    return delta.detach().clone()


__all__ = ["psp_uap_dynamic_single_block"]
