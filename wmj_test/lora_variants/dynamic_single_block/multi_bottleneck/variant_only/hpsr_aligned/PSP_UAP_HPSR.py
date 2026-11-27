"""Original PSP_UAP_HPSR loop with one explicit dynamic-LoRA insertion.

This file deliberately keeps the original HPSR variable names, operation
order and direct ``loss_total.backward()`` style.  Search for
``[LoRA ADDITION]`` to see the method-specific changes.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from functions import get_data_loader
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
from PSP_UAP_HPSR import compute_prior_weights, save_diverse_deltas
from semantic_aug import (
    random_crop_and_resize,
    rotate_fill_prior,
    scaling_transform,
    shuffle_only,
)
from strategy import (
    curriculum_strategy_gauss,
    curriculum_strategy_gauss_resnet152,
    curriculum_strategy_jigsaw,
    curriculum_strategy_jigsaw_resnet152,
    curriculum_strategy_perlin,
    curriculum_strategy_perlin_resnet152,
)

if TYPE_CHECKING:
    from .lora_variant import DynamicLoRAVariantController

from .base_variant_diagnostics import (
    compare_base_variant,
    should_run_diagnostics,
)


def psp_uap(
    model,
    args,
    device,
    prior=False,
    lora_controller: "DynamicLoRAVariantController | None" = None,
):
    """Train UAP with the original HPSR loop using ``model`` as surrogate.

    Compared with ``wmj_test/PSP_UAP_HPSR.py::psp_uap``:

    1. ``model`` is the LoRA variant rather than the untouched base model.
    2. One marked callback refreshes that model every R UAP iterations.
    3. Paths/max-iteration handling are made configurable for safe experiments.
    """

    if prior != "hybrid":
        raise ValueError("The aligned LoRA version currently supports hybrid prior only")

    global apply_input_transform
    # [ENGINEERING DIFFERENCE] Original HPSR hard-codes 10000 here.
    max_iter = int(args.max_iter)
    size = args.delta_size
    countgauss = 0
    countjigsaw = 0
    countperlin = 0
    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False
    num_copies = args.num_copies
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    xi_min = -args.epsilon
    xi_max = args.epsilon
    iter_num = 0
    max_angle = args.angle
    ema_grad = None
    beta = 0.9
    delta = (xi_min - xi_max) * torch.rand(
        (1, 3, size, size), device=device
    ) + xi_max
    delta.requires_grad = True
    prev_grad = torch.zeros_like(delta)
    grad_sims = []
    prev_grad_flat = None
    # [ENGINEERING DIFFERENCE] Avoid an undefined return in short smoke runs.
    best_uap = delta.detach().clone()
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(
        args.val_dataset_name,
        args.data_path,
        args.surrogate_model,
        batch_size=args.batch_size,
    )
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    model = model.to(device).eval()
#在为当前实验创建一个独立的中间 UAP 保存目录：
    checkpoint_dir = Path(args.output_dir) / "midState" / (
        f"aligned_model={args.surrogate_model}_time={args.run_timestamp}_"
        f"K={args.lora_inner_steps}_R={args.lora_refresh_interval}"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(max_iter), desc="HPSR-aligned-variant-only"):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1
        random_batch = None

        # [LoRA ADDITION] The rest of this iteration sees the refreshed model.
        # The controller trains adapters with delta.detach(), then freezes them;
        # therefore the original HPSR backward below optimizes delta only.
        refresh_metrics = None
        if lora_controller is not None:#判断是否需要训练一个新的lora变体
            refresh_metrics = lora_controller.refresh_for_uap_iteration(i, delta)

        if prior is not None:
            if prior == "gauss":
                random_batch = get_gauss_prior(args=args)
                countgauss += 1

            elif prior == "jigsaw":
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
                countjigsaw += 1

            elif prior == "perlin":
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_perlin_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
                countperlin += 1

            if prior == "hybrid":
                if args.surrogate_model in {
                    "resnet152",
                    "efficientnet_b2",
                    "regnet_y_8gf",
                }:
                    args1 = curriculum_strategy_gauss_resnet152(iter_num, args)
                else:
                    args1 = curriculum_strategy_gauss(iter_num, args)
                gauss_batch = get_gauss_prior(args=args1)

                if args.surrogate_model in {
                    "resnet152",
                    "efficientnet_b2",
                    "regnet_y_8gf",
                }:
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                else:
                    args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                if args.surrogate_model in {
                    "resnet152",
                    "efficientnet_b2",
                    "regnet_y_8gf",
                }:
                    args3 = curriculum_strategy_perlin_resnet152(iter_num, args3)
                else:
                    args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)

                if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
                    raise RuntimeError("Failed to generate one or more hybrid priors")

                gauss_prior = gauss_batch.detach().to(device)
                jigsaw_prior = jigsaw_batch.detach().to(device)
                perlin_prior = perlin_batch.detach().to(device)

                def apply_input_transform(semantic_delta, semantic_priors_kd,semantic_delta_near, args, random_batch,device
                                          ):
                    for j in range(semantic_delta.size(0)):
                        prob = torch.rand(1)
                        if prob.item() < 1 / 3:
                            # 执行旋转填充操作
                            semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j]= rotate_fill_prior(
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j],args, random_batch, device)
                        elif prob.item() < 2 / 3:
                            # 执行缩放变换操作
                            semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j] = scaling_transform(
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j],args, device)
                        else:
                            # 执行混洗操作
                            semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j] = shuffle_only(
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near[j],
                                num_block=args.shuffle_block)

                    return semantic_delta, semantic_priors_kd, semantic_delta_near

                deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

                eps = args.neighbor_step
                delta_near = delta -  eps * prev_grad.sign()
                deltas_near =  delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
                # delta_near.clamp_(xi_min, xi_max)
                # 叠加得到最终 priors
                
                gauss_prior_expanded = gauss_prior.repeat(num_copies, 1, 1, 1)
                gauss_semantic_priors = (gauss_prior_expanded + deltas).to(device)
                for j in range(gauss_semantic_priors.size(0)):
                    gauss_semantic_priors[j] = random_crop_and_resize(
                        gauss_semantic_priors[j].unsqueeze(0),
                        prior=gauss_batch,
                        scale_crop=(0.08, 1),
                        ratio_crop=(3.0 / 4.0, 4.0 / 3.0),
                    ).squeeze(0)
                gauss_semantic_delta = gauss_semantic_priors.detach() + deltas
                gauss_semantic_delta_near = (
                    gauss_semantic_priors.detach() + deltas_near
                )
                gauss_semantic_priors_kd = gauss_semantic_priors.detach()
                (
                    gauss_semantic_delta,
                    gauss_semantic_priors_kd,
                    gauss_semantic_delta_near,
                ) = apply_input_transform(
                    gauss_semantic_delta,
                    gauss_semantic_priors_kd,
                    gauss_semantic_delta_near,
                    args1,
                    gauss_batch,
                    device,
                )# # 计算 Gauss 差异
                model.eval()
                with torch.no_grad():
                    gauss_semantic_delta_logits = model(gauss_semantic_delta)
                    gauss_semantic_priors_kd_logits = model(
                        gauss_semantic_priors_kd
                    )
                    gauss_semantic_delta_near_logits = model(
                        gauss_semantic_delta_near
                    )
                ac_gauss = kd_loss(
                    gauss_semantic_delta_logits,
                    gauss_semantic_priors_kd_logits,
                    T=args1.temper,
                )
                ac_gauss_near = kd_loss(
                    gauss_semantic_delta_near_logits,
                    gauss_semantic_priors_kd_logits,
                    T=args1.temper,
                )

                # Jigsaw: same construction as the original HPSR hybrid branch.
                jigsaw_prior_expanded = jigsaw_prior.repeat(num_copies, 1, 1, 1)
                jigsaw_semantic_priors = (jigsaw_prior_expanded + deltas).to(device)
                for j in range(jigsaw_semantic_priors.size(0)):
                    jigsaw_semantic_priors[j] = random_crop_and_resize(
                        jigsaw_semantic_priors[j].unsqueeze(0),
                        prior=jigsaw_batch,
                        scale_crop=(0.08, 1),
                        ratio_crop=(3.0 / 4.0, 4.0 / 3.0),
                    ).squeeze(0)
                jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + deltas
                jigsaw_semantic_delta_near = (
                    jigsaw_semantic_priors.detach() + deltas_near
                )
                jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()
                (
                    jigsaw_semantic_delta,
                    jigsaw_semantic_priors_kd,
                    jigsaw_semantic_delta_near,
                ) = apply_input_transform(
                    jigsaw_semantic_delta,
                    jigsaw_semantic_priors_kd,
                    jigsaw_semantic_delta_near,
                    args2,
                    jigsaw_batch,
                    device,
                )
                model.eval()
                with torch.no_grad():
                    jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
                    jigsaw_semantic_priors_kd_logits = model(
                        jigsaw_semantic_priors_kd
                    )
                    jigsaw_semantic_delta_near_logits = model(
                        jigsaw_semantic_delta_near
                    )
                ac_jigsaw = kd_loss(
                    jigsaw_semantic_delta_logits,
                    jigsaw_semantic_priors_kd_logits,
                    T=args2.temper,
                )
                ac_jigsaw_near = kd_loss(
                    jigsaw_semantic_delta_near_logits,
                    jigsaw_semantic_priors_kd_logits,
                    T=args2.temper,
                )

                # Perlin: same construction as the original HPSR hybrid branch.
                perlin_prior_expanded = perlin_prior.repeat(num_copies, 1, 1, 1)
                perlin_semantic_priors = (perlin_prior_expanded + deltas).to(device)
                for j in range(perlin_semantic_priors.size(0)):
                    perlin_semantic_priors[j] = random_crop_and_resize(
                        perlin_semantic_priors[j].unsqueeze(0),
                        prior=perlin_batch,
                        scale_crop=(0.08, 1),
                        ratio_crop=(3.0 / 4.0, 4.0 / 3.0),
                    ).squeeze(0)
                perlin_semantic_delta = perlin_semantic_priors.detach() + deltas
                perlin_semantic_delta_near = (
                    perlin_semantic_priors.detach() + deltas_near
                )
                perlin_semantic_priors_kd = perlin_semantic_priors.detach()
                (
                    perlin_semantic_delta,
                    perlin_semantic_priors_kd,
                    perlin_semantic_delta_near,
                ) = apply_input_transform(
                    perlin_semantic_delta,
                    perlin_semantic_priors_kd,
                    perlin_semantic_delta_near,
                    args3,
                    perlin_batch,
                    device,
                )
                model.eval()
                with torch.no_grad():
                    perlin_semantic_delta_logits = model(perlin_semantic_delta)
                    perlin_semantic_priors_kd_logits = model(
                        perlin_semantic_priors_kd
                    )
                    perlin_semantic_delta_near_logits = model(
                        perlin_semantic_delta_near
                    )
                ac_perlin = kd_loss(
                    perlin_semantic_delta_logits,
                    perlin_semantic_priors_kd_logits,
                    T=args3.temper,
                )
                ac_perlin_near = kd_loss(
                    perlin_semantic_delta_near_logits,
                    perlin_semantic_priors_kd_logits,
                    T=args3.temper,
                )
#根据三种先验的输出差异，动态计算 Gauss、Jigsaw、Perlin 的损失权重：
                weights, weights_near = compute_prior_weights(
                    ac_gauss,
                    ac_jigsaw,
                    ac_perlin,
                    ac_gauss_near,
                    ac_jigsaw_near,
                    ac_perlin_near,
                    sharpness=args.sharpness,
                )

        model.zero_grad()
        if args.re_weight != True:
            gauss_loss = l2_layer_loss(model, gauss_semantic_delta, args1, device)
            gauss_near_loss = l2_layer_loss(
                model, gauss_semantic_delta_near, args1, device
            )
            jigsaw_loss = l2_layer_loss(
                model, jigsaw_semantic_delta, args2, device
            )
            jigsaw_near_loss = l2_layer_loss(
                model, jigsaw_semantic_delta_near, args2, device
            )
            perlin_loss = l2_layer_loss(
                model, perlin_semantic_delta, args3, device
            )
            perlin_near_loss = l2_layer_loss(
                model, perlin_semantic_delta_near, args3, device
            )
        else:
            gauss_loss = l2_layer_loss_weight(
                model,
                gauss_semantic_delta,
                gauss_semantic_priors_kd,
                args1,
                num_copies,
                device,
            )
            gauss_near_loss = l2_layer_loss_weight(
                model,
                gauss_semantic_delta_near,
                gauss_semantic_priors_kd,
                args1,
                num_copies,
                device,
            )
            jigsaw_loss = l2_layer_loss_weight(
                model,
                jigsaw_semantic_delta,
                jigsaw_semantic_priors_kd,
                args2,
                num_copies,
                device,
            )
            jigsaw_near_loss = l2_layer_loss_weight(
                model,
                jigsaw_semantic_delta_near,
                jigsaw_semantic_priors_kd,
                args2,
                num_copies,
                device,
            )
            perlin_loss = l2_layer_loss_weight(
                model,
                perlin_semantic_delta,
                perlin_semantic_priors_kd,
                args3,
                num_copies,
                device,
            )
            perlin_near_loss = l2_layer_loss_weight(
                model,
                perlin_semantic_delta_near,
                perlin_semantic_priors_kd,
                args3,
                num_copies,
                device,
            )

        loss = (
            gauss_loss * weights["gauss"]
            + jigsaw_loss * weights["jigsaw"]
            + perlin_loss * weights["perlin"]
        )
        loss_near = (
            gauss_near_loss * weights_near["gauss"]
            + jigsaw_near_loss * weights_near["jigsaw"]
            + perlin_near_loss * weights_near["perlin"]
        )

        alpha = args.alpha
        loss_total = loss + alpha * torch.norm((loss - loss_near), 2)
        print(
            f"loss_total = {loss_total.item():.6f}, "
            f"loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}"
        )

        # [DIAGNOSTIC ADDITION] All formulas live in the separate module.
        if lora_controller is not None and should_run_diagnostics(
            i, refresh_metrics
        ):
            compare_base_variant(
                iteration_index=i,
                controller=lora_controller,
                refresh_metrics=refresh_metrics,
                delta=delta,
                variant_loss_total=loss_total,
                semantic_inputs={
                    "gauss": (
                        gauss_semantic_delta,
                        gauss_semantic_delta_near,
                        gauss_semantic_priors_kd,
                        args1,
                    ),
                    "jigsaw": (
                        jigsaw_semantic_delta,
                        jigsaw_semantic_delta_near,
                        jigsaw_semantic_priors_kd,
                        args2,
                    ),
                    "perlin": (
                        perlin_semantic_delta,
                        perlin_semantic_delta_near,
                        perlin_semantic_priors_kd,
                        args3,
                    ),
                },
                variant_weights=weights,
                variant_near_weights=weights_near,
                num_copies=num_copies,
                args=args,
                device=device,
            )

        # This is intentionally the original HPSR backward, now through the
        # frozen current LoRA variant model.
        loss_total.backward()
        if delta.grad is None:
            raise RuntimeError("UAP gradient is None")
        prev_grad = delta.grad.clone().detach()
        grad = delta.grad.detach().view(-1)

        if prev_grad_flat is not None:
            cos_sim = torch.nn.functional.cosine_similarity(
                grad.unsqueeze(0),
                prev_grad_flat.unsqueeze(0),
                dim=1,
            ).item()
            grad_sims.append(cos_sim)
        prev_grad_flat = grad.clone()

        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            sat_should_rescale = True

        # [ENGINEERING DIFFERENCE] Original HPSR writes every iteration to a
        # global results path; this version uses the experiment output folder.
        if args.checkpoint_interval > 0 and i % args.checkpoint_interval == 0:
            np.save(
                checkpoint_dir / f"{args.surrogate_model}_{args.prior}_iter_{i}.npy",
                delta.cpu().detach().numpy(),
            )

        if iter_since_last_fooling > 400 or (
            sat_should_rescale and iter_since_last_fooling > 200
        ):
            iter_since_last_fooling = 0
            print(
                f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} "
                f"柏林图像：{countperlin}"
            )
            save_diverse_deltas(
                deltas,
                save_dir=str(checkpoint_dir / "diverse_deltas"),
            )
            print("\nGetting latest fooling rate on the current LoRA variant...")
            current_fooling_rate = get_fooling_rate(
                model,
                torch.clamp(delta, xi_min, xi_max),
                val_loader,
                device,
            )
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta.detach().clone()
                print(f"Iter since last best: {iter_since_last_best}")
            else:
                iter_since_last_best += 1
                print(f"Iter since last best: {iter_since_last_best}")
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.div_(2)
            else:
                with torch.no_grad():
                    delta.mul_(0.8)
            sat_should_rescale = False

    analysis_dir = Path(args.output_dir) / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(grad_sims, linewidth=1.5)
    plt.xlabel("Iteration")
    plt.ylabel("Cosine Similarity of Gradients")
    plt.title("Gradient Direction Consistency During Optimization")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        analysis_dir / f"grad_similarity_{args.surrogate_model}_{args.prior}.png",
        dpi=300,
    )
    plt.close()

    return best_uap


__all__ = ["psp_uap"]
