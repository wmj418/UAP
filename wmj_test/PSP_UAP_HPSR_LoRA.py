"""Multi-model HPSR for a base ResNet-152 and two frozen LoRA variants."""

from __future__ import annotations

import copy
import os
import random

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from PSP_UAP_HPSR import compute_prior_weights, save_diverse_deltas
from functions import get_data_loader
from lora_hpsr_diagnostics import (
    JsonlLogger,
    collect_model_behavior,
    gradient_diversity,
    normalized_weight_entropy,
    print_startup_diagnostics,
    uap_statistics,
)
from loss import (
    get_fooling_rate,
    get_gauss_prior,
    get_jigsaw,
    get_perlin_prior,
    get_rate_of_saturation,
    kd_loss,
    l2_layer_loss,
    l2_layer_loss_weight,
)
from semantic_aug import (
    random_crop_and_resize,
    rotate_fill_prior,
    scaling_transform,
    shuffle_only,
)
from strategy import (
    curriculum_strategy_gauss_resnet152,
    curriculum_strategy_jigsaw_resnet152,
    curriculum_strategy_perlin_resnet152,
)


def _apply_input_transform(
    semantic_delta,
    semantic_prior,
    semantic_delta_near,
    args,
    random_batch,
    device,
):
    """Apply the same sampled transform to current, clean, and near inputs."""

    if not args.input_transform:
        return semantic_delta, semantic_prior, semantic_delta_near

    for index in range(semantic_delta.size(0)):
        probability = torch.rand(1).item()
        if probability < 1.0 / 3.0:
            transformed = rotate_fill_prior(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                args,
                random_batch,
                device,
            )
        elif probability < 2.0 / 3.0:
            transformed = scaling_transform(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                args,
                device,
            )
        else:
            transformed = shuffle_only(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                num_block=args.shuffle_block,
            )
        semantic_delta[index], semantic_prior[index], semantic_delta_near[index] = transformed
    return semantic_delta, semantic_prior, semantic_delta_near


def _build_semantic_inputs(
    prior_batch,
    deltas,
    deltas_near,
    args,
    num_copies,
    device,
):
    """Reproduce the current HPSR pseudo-semantic construction once per prior."""

    prior = prior_batch.detach().to(device)
    prior_expanded = prior.repeat(num_copies, 1, 1, 1)
    semantic_priors = (prior_expanded + deltas).to(device)
    for index in range(semantic_priors.size(0)):
        semantic_priors[index] = random_crop_and_resize(
            semantic_priors[index].unsqueeze(0),
            prior=prior_batch,
            scale_crop=(0.08, 1.0),
            ratio_crop=(3.0 / 4.0, 4.0 / 3.0),
        ).squeeze(0)

    semantic_delta = semantic_priors.detach() + deltas
    semantic_delta_near = semantic_priors.detach() + deltas_near
    semantic_prior = semantic_priors.detach()
    return _apply_input_transform(
        semantic_delta,
        semantic_prior,
        semantic_delta_near,
        args,
        prior_batch,
        device,
    )


@torch.no_grad()
def _prior_discrepancies(model, inputs, temperature):
    semantic_delta, semantic_prior, semantic_delta_near = inputs
    model.eval()
    clean_logits = model(semantic_prior)
    current_logits = model(semantic_delta)
    near_logits = model(semantic_delta_near)
    current = kd_loss(current_logits, clean_logits, T=temperature)
    near = kd_loss(near_logits, clean_logits, T=temperature)
    return current, near


def _one_model_hpsr_losses(
    model,
    prior_inputs,
    prior_args,
    num_copies,
    device,
    sharpness,
    re_weight,
):
    discrepancies = {}
    discrepancies_near = {}
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current, near = _prior_discrepancies(
            model,
            prior_inputs[prior_name],
            prior_args[prior_name].temper,
        )
        discrepancies[prior_name] = current
        discrepancies_near[prior_name] = near

    weights, weights_near = compute_prior_weights(
        discrepancies["gauss"],
        discrepancies["jigsaw"],
        discrepancies["perlin"],
        discrepancies_near["gauss"],
        discrepancies_near["jigsaw"],
        discrepancies_near["perlin"],
        sharpness=sharpness,
    )

    model_loss = torch.zeros((), device=device)
    model_near_loss = torch.zeros((), device=device)
    per_prior_losses = {}
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current_input, clean_input, near_input = prior_inputs[prior_name]
        current_args = prior_args[prior_name]
        if re_weight:
            current_loss = l2_layer_loss_weight(
                model,
                current_input,
                clean_input,
                current_args,
                num_copies,
                device,
            )
            near_loss = l2_layer_loss_weight(
                model,
                near_input,
                clean_input,
                current_args,
                num_copies,
                device,
            )
        else:
            current_loss = l2_layer_loss(model, current_input, current_args, device)
            near_loss = l2_layer_loss(model, near_input, current_args, device)

        model_loss = model_loss + weights[prior_name] * current_loss
        model_near_loss = model_near_loss + weights_near[prior_name] * near_loss
        per_prior_losses[prior_name] = (current_loss.detach().item(), near_loss.detach().item())
    return model_loss, model_near_loss, weights, weights_near, per_prior_losses


def _normalize_ensemble_weights(raw_weights, model_count, device):
    if raw_weights is None:
        return torch.full((model_count,), 1.0 / model_count, device=device)
    if len(raw_weights) != model_count:
        raise ValueError(
            f"Expected {model_count} model ensemble weights, got {len(raw_weights)}"
        )
    weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
    if torch.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Model ensemble weights must be non-negative with a positive sum")
    return weights / weights.sum()


def _make_leaf_inputs(prior_inputs):
    """Detach model inputs so one member's activation graph can be freed early."""

    leaf_inputs = {}
    current_leaves = []
    near_leaves = []
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current_input, clean_input, near_input = prior_inputs[prior_name]
        current_leaf = current_input.detach().requires_grad_(True)
        near_leaf = near_input.detach().requires_grad_(True)
        leaf_inputs[prior_name] = (current_leaf, clean_input.detach(), near_leaf)
        current_leaves.append(current_leaf)
        near_leaves.append(near_leaf)
    return leaf_inputs, current_leaves, near_leaves


def _accumulate_input_gradients(accumulator, gradients, weight):
    if accumulator is None:
        return [weight * gradient.detach() for gradient in gradients]
    for index, gradient in enumerate(gradients):
        accumulator[index].add_(gradient.detach(), alpha=weight)
    return accumulator


def _capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def psp_uap(models, args, device, prior="hybrid"):
    """Optimize one shared UAP against the base and both frozen LoRA variants."""

    if prior != "hybrid":
        raise ValueError("The first LoRA-HPSR implementation supports --prior hybrid only")
    if not isinstance(models, (list, tuple)) or len(models) < 2:
        raise ValueError("models must contain the base model and at least one LoRA variant")

    models = [model.to(device).eval() for model in models]
    for model in models:
        model.requires_grad_(False)
    model_weights = _normalize_ensemble_weights(
        getattr(args, "model_ensemble_weights", None), len(models), device
    )
    model_names = getattr(args, "ensemble_model_names", [f"model_{i}" for i in range(len(models))])
    if len(model_names) != len(models):
        raise ValueError("ensemble_model_names and models must have the same length")
    print("Model ensemble:", list(zip(model_names, model_weights.detach().cpu().tolist())))

    max_iter = getattr(args, "max_iter", 10000)
    size = args.delta_size
    num_copies = args.num_copies
    xi_min, xi_max = -args.epsilon, args.epsilon
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad_(True)
    prev_grad = torch.zeros_like(delta)
    prev_grad_flat = None
    grad_sims = []
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    # Keep the baseline's fixed validation subset and base-only early stopping.
    val_loader, _ = get_data_loader(
        args.val_dataset_name,
        args.data_path,
        args.surrogate_model,
        batch_size=args.batch_size,
    )
    base_model = models[0]
    diagnostics_enabled = not getattr(args, "disable_diagnostics", False)
    diagnostic_logger = None
    if diagnostics_enabled:
        startup_rng_state = _capture_rng_state()
        diagnostic_path = os.path.join(
            args.output_dir,
            "diagnostics",
            f"resnet152_lora_hpsr_seed={args.seed}.jsonl",
        )
        diagnostic_logger = JsonlLogger(diagnostic_path)
        try:
            diagnostic_loader, _ = get_data_loader(
                args.val_dataset_name,
                args.data_path,
                args.surrogate_model,
                batch_size=args.diagnostic_batch_size,
            )
            behavior = collect_model_behavior(
                models,
                model_names,
                diagnostic_loader,
                device,
                max_samples=args.diagnostic_samples,
            )
        finally:
            _restore_rng_state(startup_rng_state)
        lora_summaries = getattr(args, "lora_update_summaries", {})
        print_startup_diagnostics(lora_summaries, behavior)
        diagnostic_logger.write(
            "startup",
            seed=args.seed,
            model_names=list(model_names),
            model_weights=model_weights.detach().cpu().tolist(),
            lora_updates=lora_summaries,
            model_behavior=behavior,
            configuration={
                "epsilon": args.epsilon,
                "uap_lr": args.uap_lr,
                "neighbor_step": args.neighbor_step,
                "hpsr_alpha": args.alpha,
                "sharpness": args.sharpness,
                "p_rate": args.p_rate,
                "diagnostic_interval": args.diagnostic_interval,
            },
        )
        print(f"[Diagnostics] structured log: {diagnostic_path}")
    gauss_args = copy.deepcopy(args)
    jigsaw_args = copy.deepcopy(args)
    perlin_args = copy.deepcopy(args)
    prior_args = {"gauss": gauss_args, "jigsaw": jigsaw_args, "perlin": perlin_args}

    sat_threshold = 0.00001
    sat_min = 0.5
    sat = 0.0
    sat_should_rescale = False
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = -1.0
    best_uap = delta.detach().clone()
    loss_branch_counts = {
        "loss_lt_near": 0,
        "loss_gt_near": 0,
        "loss_eq_near": 0,
        "nonfinite": 0,
    }
    prior_max_counts = {
        name: {"gauss": 0, "jigsaw": 0, "perlin": 0} for name in model_names
    }

    checkpoint_dir = os.path.join(args.output_dir, "midState")
    analysis_dir = os.path.join(args.output_dir, "analysis")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)

    for iteration_index in tqdm(range(max_iter), desc="LoRA-HPSR"):
        optimizer.zero_grad(set_to_none=True)
        iter_num = iteration_index + 1
        iter_since_last_fooling += 1

        gauss_args = curriculum_strategy_gauss_resnet152(iter_num, gauss_args)
        jigsaw_args = curriculum_strategy_jigsaw_resnet152(iter_num, jigsaw_args)
        perlin_args = curriculum_strategy_perlin_resnet152(iter_num, perlin_args)
        prior_args = {"gauss": gauss_args, "jigsaw": jigsaw_args, "perlin": perlin_args}

        gauss_batch = get_gauss_prior(args=gauss_args)
        jigsaw_batch = get_jigsaw(delta, jigsaw_args, filter=True)
        perlin_batch = get_perlin_prior(args=perlin_args)
        if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
            raise RuntimeError("Failed to generate one or more hybrid priors")

        deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
        delta_near = delta - args.neighbor_step * prev_grad.sign()
        deltas_near = delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

        prior_inputs = {
            "gauss": _build_semantic_inputs(
                gauss_batch, deltas, deltas_near, gauss_args, num_copies, device
            ),
            "jigsaw": _build_semantic_inputs(
                jigsaw_batch, deltas, deltas_near, jigsaw_args, num_copies, device
            ),
            "perlin": _build_semantic_inputs(
                perlin_batch, deltas, deltas_near, perlin_args, num_copies, device
            ),
        }

        # A direct ensemble graph retains the first 100 convolution activations
        # of all three ResNet-152 models until backward and can easily exhaust
        # GPU memory. Compute exact gradients with respect to detached input
        # leaves one model at a time, accumulate those small input gradients,
        # then propagate the ensemble gradient through the shared transforms.
        model_loss_values = []
        model_near_loss_values = []
        ensemble_current_grads = None
        ensemble_near_grads = None
        iteration_model_records = {}
        collect_gradient_diagnostics = diagnostics_enabled and (
            iter_num == 1 or iter_num % args.diagnostic_interval == 0
        )
        model_current_delta_gradients = []
        model_near_delta_gradients = []
        for model_index, (model_name, model) in enumerate(zip(model_names, models)):
            leaf_inputs, current_leaves, near_leaves = _make_leaf_inputs(prior_inputs)
            model_loss, model_near_loss, weights, weights_near, prior_losses = (
                _one_model_hpsr_losses(
                    model,
                    leaf_inputs,
                    prior_args,
                    num_copies,
                    device,
                    sharpness=args.sharpness,
                    re_weight=args.re_weight,
                )
            )
            current_grads = torch.autograd.grad(model_loss, current_leaves)
            near_grads = torch.autograd.grad(model_near_loss, near_leaves)
            member_weight = float(model_weights[model_index].item())
            ensemble_current_grads = _accumulate_input_gradients(
                ensemble_current_grads, current_grads, member_weight
            )
            ensemble_near_grads = _accumulate_input_gradients(
                ensemble_near_grads, near_grads, member_weight
            )
            if collect_gradient_diagnostics:
                original_current_inputs = [
                    prior_inputs[prior_name][0]
                    for prior_name in ("gauss", "jigsaw", "perlin")
                ]
                original_near_inputs = [
                    prior_inputs[prior_name][2]
                    for prior_name in ("gauss", "jigsaw", "perlin")
                ]
                model_current_delta_gradient = torch.autograd.grad(
                    original_current_inputs,
                    delta,
                    grad_outputs=current_grads,
                    retain_graph=True,
                )[0]
                model_near_delta_gradient = torch.autograd.grad(
                    original_near_inputs,
                    delta,
                    grad_outputs=near_grads,
                    retain_graph=True,
                )[0]
                model_current_delta_gradients.append(
                    model_current_delta_gradient.detach()
                )
                model_near_delta_gradients.append(model_near_delta_gradient.detach())
            model_loss_values.append(model_loss.detach())
            model_near_loss_values.append(model_near_loss.detach())
            max_prior = max(weights, key=weights.get)
            prior_max_counts[model_name][max_prior] += 1
            iteration_model_records[model_name] = {
                "loss": float(model_loss.detach().item()),
                "near_loss": float(model_near_loss.detach().item()),
                "weights": {name: float(value) for name, value in weights.items()},
                "near_weights": {
                    name: float(value) for name, value in weights_near.items()
                },
                "weight_entropy": normalized_weight_entropy(weights),
                "near_weight_entropy": normalized_weight_entropy(weights_near),
                "prior_losses": {
                    name: {"current": float(values[0]), "near": float(values[1])}
                    for name, values in prior_losses.items()
                },
            }
            print(
                f"[{model_name}] loss={model_loss.item():.6f} "
                f"near={model_near_loss.item():.6f} weights={weights} "
                f"near_weights={weights_near} prior_losses={prior_losses}"
            )
            del leaf_inputs, current_leaves, near_leaves
            del current_grads, near_grads, model_loss, model_near_loss

        stacked_losses = torch.stack(model_loss_values)
        stacked_near_losses = torch.stack(model_near_loss_values)
        loss = torch.sum(model_weights * stacked_losses)
        loss_near = torch.sum(model_weights * stacked_near_losses)
        loss_total = loss + args.alpha * torch.abs(loss - loss_near)
        if not torch.isfinite(loss) or not torch.isfinite(loss_near):
            loss_branch_counts["nonfinite"] += 1
            print(
                f"[Diagnostics warning] non-finite ensemble loss at iteration {iter_num}: "
                f"loss={loss.item()}, near={loss_near.item()}"
            )
        elif loss < loss_near:
            loss_branch_counts["loss_lt_near"] += 1
        elif loss > loss_near:
            loss_branch_counts["loss_gt_near"] += 1
        else:
            loss_branch_counts["loss_eq_near"] += 1
        print(
            f"ensemble loss_total={loss_total.item():.6f}, "
            f"loss={loss.item():.6f}, near={loss_near.item():.6f}"
        )

        difference_sign = float(torch.sign(loss - loss_near).item())
        current_coefficient = 1.0 + args.alpha * difference_sign
        near_coefficient = -args.alpha * difference_sign
        if collect_gradient_diagnostics:
            # Per-member gradient of the same complete objective that updates
            # delta: L + alpha * |L - L_near|. The absolute-value branch is
            # determined by the ensemble loss, exactly as in the real update.
            model_delta_gradients = [
                current_coefficient * current_gradient
                + near_coefficient * near_gradient
                for current_gradient, near_gradient in zip(
                    model_current_delta_gradients, model_near_delta_gradients
                )
            ]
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
        grad_flat = prev_grad.view(-1)
        temporal_grad_cosine = None
        if prev_grad_flat is not None:
            temporal_grad_cosine = torch.nn.functional.cosine_similarity(
                grad_flat.unsqueeze(0), prev_grad_flat.unsqueeze(0), dim=1
            ).item()
            grad_sims.append(temporal_grad_cosine)
        delta_before_update = delta.detach().clone()
        final_gradient_norm = float(prev_grad.float().norm().item())
        final_gradient_linf = float(prev_grad.float().abs().max().item())
        prev_grad_flat = grad_flat.clone()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)
        update_norm = float((delta.detach() - delta_before_update).float().norm().item())

        sat_previous = sat
        sat = get_rate_of_saturation(delta.detach().cpu().numpy(), xi_max)
        if abs(sat - sat_previous) < sat_threshold and sat > sat_min:
            sat_should_rescale = True

        if diagnostics_enabled and (
            iter_num == 1 or iter_num % args.diagnostic_interval == 0
        ):
            gradient_metrics = gradient_diversity(
                model_delta_gradients,
                model_names,
                model_weights.detach().cpu().tolist(),
            )
            current_loss_value = float(loss.item())
            near_loss_value = float(loss_near.item())
            gap = abs(current_loss_value - near_loss_value)
            relative_gap = gap / (abs(current_loss_value) + 1e-12)
            branch_fractions = {
                name: count / iter_num for name, count in loss_branch_counts.items()
            }
            delta_stats = uap_statistics(delta, args.epsilon)
            print(
                f"[Diagnostics iter={iter_num}] grad_norms={gradient_metrics['norm']} "
                f"pairwise_cos={gradient_metrics['pairwise_cosine']} "
                f"cancel_ratio={gradient_metrics['cancellation_ratio']:.6f} "
                f"align={gradient_metrics['alignment_to_ensemble']}"
            )
            print(
                f"[Diagnostics iter={iter_num}] gap={gap:.6f} "
                f"relative_gap={relative_gap:.6e} branches={branch_fractions} "
                f"uap={delta_stats} grad_norm={final_gradient_norm:.6f} "
                f"grad_linf={final_gradient_linf:.6f} "
                f"temporal_grad_cos={temporal_grad_cosine} update_norm={update_norm:.6f}"
            )
            diagnostic_logger.write(
                "iteration",
                iteration=iter_num,
                models=iteration_model_records,
                ensemble={
                    "loss": current_loss_value,
                    "near_loss": near_loss_value,
                    "total_loss": float(loss_total.item()),
                    "sharpness_gap": gap,
                    "relative_gap": relative_gap,
                    "regularization_ratio": args.alpha * relative_gap,
                    "difference_sign": difference_sign,
                },
                gradient_diversity=gradient_metrics,
                final_gradient={
                    "l2": final_gradient_norm,
                    "linf": final_gradient_linf,
                    "temporal_cosine": temporal_grad_cosine,
                },
                optimizer_update_l2=update_norm,
                uap=delta_stats,
                original_saturation_metric=float(sat),
                loss_branch_counts=dict(loss_branch_counts),
                loss_branch_fractions=branch_fractions,
                prior_max_counts=prior_max_counts,
            )

        checkpoint_interval = getattr(args, "checkpoint_interval", 200)
        if checkpoint_interval > 0 and iter_num % checkpoint_interval == 0:
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f"{args.surrogate_model}_{args.prior}_lora_ensemble_iter_{iter_num}.npy",
            )
            np.save(checkpoint_path, delta.detach().cpu().numpy())
            print(f"[Checkpoint] Saved at iter {iter_num}: {checkpoint_path}")

        if iter_since_last_fooling > 400 or (
            sat_should_rescale and iter_since_last_fooling > 200
        ):
            iter_since_last_fooling = 0
            fooling_rates = {}
            print(f"Getting latest fooling rate for {model_names[0]}...")
            fooling_rates[model_names[0]] = float(
                get_fooling_rate(
                    base_model,
                    torch.clamp(delta, xi_min, xi_max),
                    val_loader,
                    device,
                )
            )
            if diagnostics_enabled:
                # Preserve the exact post-Base-evaluation RNG state. Extra
                # diagnostic passes must not alter subsequent prior sampling.
                post_base_fr_rng_state = _capture_rng_state()
                try:
                    for evaluation_name, evaluation_model in zip(
                        model_names[1:], models[1:]
                    ):
                        print(f"Getting latest fooling rate for {evaluation_name}...")
                        fooling_rates[evaluation_name] = float(
                            get_fooling_rate(
                                evaluation_model,
                                torch.clamp(delta, xi_min, xi_max),
                                val_loader,
                                device,
                            )
                        )
                finally:
                    _restore_rng_state(post_base_fr_rng_state)
            current_fooling_rate = fooling_rates[model_names[0]]
            print(f"Latest base fooling rate: {current_fooling_rate}")
            if diagnostics_enabled:
                print(f"[Diagnostics iter={iter_num}] model fooling rates={fooling_rates}")
                diagnostic_logger.write(
                    "fooling_rate",
                    iteration=iter_num,
                    rates=fooling_rates,
                    mean=float(sum(fooling_rates.values()) / len(fooling_rates)),
                    early_stopping_model=model_names[0],
                )
            if current_fooling_rate > best_fooling_rate:
                best_fooling_rate = current_fooling_rate
                best_uap = delta.detach().clone()
                iter_since_last_best = 0
                print(f"New best fooling rate: {best_fooling_rate}")
            else:
                iter_since_last_best += 1
                print(f"Evaluations since last best: {iter_since_last_best}")
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            with torch.no_grad():
                if iter_since_last_best < args.patience_interval - 1:
                    delta.div_(2.0)
                else:
                    delta.mul_(0.8)
            sat_should_rescale = False

    if grad_sims:
        plt.figure(figsize=(7, 4))
        plt.plot(grad_sims, linewidth=1.5)
        plt.xlabel("Iteration")
        plt.ylabel("Cosine Similarity of Gradients")
        plt.title("LoRA Ensemble HPSR Gradient Consistency")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                analysis_dir,
                f"grad_similarity_{args.surrogate_model}_{args.prior}_lora_ensemble.png",
            ),
            dpi=300,
        )
        plt.close()

    if max_iter <= 400 and best_fooling_rate < 0:
        # Short smoke tests intentionally finish before the first FR evaluation.
        best_uap = delta.detach().clone()
    if diagnostics_enabled:
        diagnostic_logger.write(
            "summary",
            completed_iterations=iter_num,
            best_base_fooling_rate=float(best_fooling_rate),
            loss_branch_counts=dict(loss_branch_counts),
            loss_branch_fractions={
                name: count / iter_num for name, count in loss_branch_counts.items()
            },
            prior_max_counts=prior_max_counts,
            final_uap=uap_statistics(best_uap, args.epsilon),
            mean_temporal_gradient_cosine=(
                float(sum(grad_sims) / len(grad_sims)) if grad_sims else None
            ),
        )
        diagnostic_logger.close()
    return best_uap


__all__ = ["get_fooling_rate", "psp_uap", "save_diverse_deltas"]
