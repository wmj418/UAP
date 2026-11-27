import json
import os
import copy
import torch
import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss import *
from strategy import *
debug = False
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from torchvision.utils import save_image
import torch
import torch.nn as nn
import random
import torch
from semantic_aug import *


def compute_prior_weights(
        ac_gauss,
        ac_jigsaw,
        ac_perlin,
        ac_gauss_near=None,
        ac_jigsaw_near=None,
        ac_perlin_near=None,
        sharpness=1,
):
    """
    根据激活差异计算三种先验（gauss / jigsaw / perlin）的动态权重，
    并统计当前权重最大的先验被选中的次数。

    Args:
        ac_gauss, ac_jigsaw, ac_perlin:
            三种先验对应的激活差（Tensor 或 float）
        ac_gauss_near, ac_jigsaw_near, ac_perlin_near:
            “near” 分支对应的激活差（可选）
        sharpness (int):
            权重分布的锐度系数，值越大越偏向“中间难度”
        max_counts (dict or None):
            用于统计最大权重先验出现次数的字典，如：
            {"gauss": 0, "jigsaw": 0, "perlin": 0}

    Returns:
        weights (dict):
            当前三种先验的权重
        weights_near (dict or None):
            near 分支对应的权重（若提供 near 输入）
        max_name (str):
            当前权重最大的先验名称
    """

    def safe_item(x):
        if isinstance(x, torch.Tensor):
            return x.mean().item()
        return float(x)

    # -------- 主分支 --------
    ac_list = torch.tensor(
        [
            safe_item(ac_gauss),
            safe_item(ac_jigsaw),
            safe_item(ac_perlin),
        ],
        dtype=torch.float32,
    )

    mean = ac_list.mean()
    norm_diff = (ac_list - mean).abs().clamp(min=1e-3)

    score = (1.0 / norm_diff) ** sharpness
    weights_tensor = score / score.sum()

    weights = {
        "gauss": weights_tensor[0].item(),
        "jigsaw": weights_tensor[1].item(),
        "perlin": weights_tensor[2].item(),
    }
    print(f"weights: {weights}")
    # -------- near 分支（可选） --------
    weights_near = None
    if ac_gauss_near is not None:
        ac_list_near = torch.tensor(
            [
                safe_item(ac_gauss_near),
                safe_item(ac_jigsaw_near),
                safe_item(ac_perlin_near),
            ],
            dtype=torch.float32,
        )

        mean_near = ac_list_near.mean()
        norm_diff_near = (ac_list_near - mean_near).abs().clamp(min=1e-3)

        score_near = (1.0 / norm_diff_near) ** sharpness
        weights_tensor_near = score_near / score_near.sum()

        weights_near = {
            "gauss": weights_tensor_near[0].item(),
            "jigsaw": weights_tensor_near[1].item(),
            "perlin": weights_tensor_near[2].item(),
        }
    print(f"weights_near: {weights_near}")

    return weights, weights_near


def apply_input_transform(
        semantic_delta,
        semantic_priors_kd,
        semantic_delta_near,
        args,
        random_batch,
        device,
        transform_mode=None
):
    B = semantic_delta.size(0)

    # =====================================================
    # ⭐ 1. 如果没有提供，就生成一次
    # =====================================================
    if transform_mode is None:
        transform_mode = torch.randint(0, 3, (B,), device=device)

    # =====================================================
    # ⭐ 2. 使用固定 transform
    # =====================================================
    for j in range(B):
        mode = transform_mode[j].item()

        if mode == 0:
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = rotate_fill_prior(
                semantic_delta[j],
                semantic_priors_kd[j],
                semantic_delta_near[j],
                args,
                random_batch,
                device
            )

        elif mode == 1:
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = scaling_transform(
                semantic_delta[j],
                semantic_priors_kd[j],
                semantic_delta_near[j],
                args,
                device
            )

        else:
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = shuffle_only(
                semantic_delta[j],
                semantic_priors_kd[j],
                semantic_delta_near[j],
                num_block=args.shuffle_block
            )

    return semantic_delta, semantic_priors_kd, semantic_delta_near, transform_mode

def compute_prior_loss(batch, args, delta, prev_grad, model, num_copies, device):

    base_prior = batch.detach().to(device)

    # =========================================================
    # 1. expand
    # =========================================================
    prior_expanded = base_prior.repeat(num_copies, 1, 1, 1)
    B = prior_expanded.size(0)

    # =========================================================
    # 2. semantic priors
    # =========================================================
    semantic_priors = []
    for j in range(B):
        x = random_crop_and_resize(
            (prior_expanded[j].unsqueeze(0) + delta),
            prior=batch,
            scale_crop=(0.08, 1),
            ratio_crop=(3./4., 4./3.)
        ).squeeze(0)
        semantic_priors.append(x)

    semantic_priors = torch.stack(semantic_priors)
    semantic_priors_kd = semantic_priors.detach()

    base_input = semantic_priors_kd

    # =========================================================
    # 3. shared transform（核心）
    # =========================================================
    transform_mode = torch.randint(0, 3, (B,), device=device)

    semantic_delta = base_input + delta.expand_as(semantic_priors)

    semantic_delta_t, semantic_priors_kd_t, _, transform_mode = apply_input_transform(
        semantic_delta.clone(),
        semantic_priors_kd.clone(),
        semantic_delta.clone(),  # 占位
        args,
        batch,
        device,
        transform_mode=transform_mode
    )

    # =========================================================
    # 4. base forward
    # =========================================================
    model.eval()
    with torch.no_grad():
        logits = model(semantic_delta_t)
        priors_logits = model(semantic_priors_kd_t)

    # ===== NaN protection =====
    if torch.isnan(logits).any() or torch.isnan(priors_logits).any():
        return None, None, None, None, None

    ac = kd_loss(logits, priors_logits,T=args.temper)

    # =========================================================
    # 5. multi-gamma sharpness
    # =========================================================
    eps_list = [0.01]
    # eps_list = sorted([random.uniform(0.001, 0.015) for _ in range(5)])
    ac_list = []
    ac_near_list = []

    semantic_delta_list = []
    semantic_delta_near_list = []
    semantic_kd_list = []

    for gamma in eps_list:

        # -----------------------------------------
        # delta near
        # -----------------------------------------
        delta_near = delta - gamma * prev_grad.sign()
        semantic_delta_near = base_input + delta_near.expand_as(semantic_priors)

        # -----------------------------------------
        # SAME transform（关键！！！）
        # -----------------------------------------
        _, _, semantic_delta_near_t, _ = apply_input_transform(
            semantic_delta.clone(),          # 占位，不参与
            semantic_priors_kd.clone(),      # 占位，不参与
            semantic_delta_near.clone(),
            args,
            batch,
            device,
            transform_mode=transform_mode
        )

        # -----------------------------------------
        # forward
        # -----------------------------------------
        with torch.no_grad():
            logits_near = model(semantic_delta_near_t)

        # ===== NaN protection =====
        if torch.isnan(logits_near).any():
            continue

        ac_near = kd_loss(logits_near, priors_logits,T=args.temper)

        # -----------------------------------------
        # store
        # -----------------------------------------
        ac_list.append(ac)
        ac_near_list.append(ac_near)

        semantic_delta_list.append(semantic_delta_t)
        semantic_delta_near_list.append(semantic_delta_near_t)
        semantic_kd_list.append(semantic_priors_kd_t)

    return (
        ac_list,
        ac_near_list,
        semantic_delta_list,
        semantic_delta_near_list,
        semantic_kd_list
    )
def psp_uap(model, args, device, prior=False):
    global apply_input_transform
    max_iter = 10000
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
    beta = 0.9  # 平滑系数
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    prev_grad = torch.zeros_like(delta)
    grad_sims = []  # 存梯度相似度
    prev_grad_flat = None
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    # 移动模型到目标设备
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1
        random_batch = None
        if prior is not None:
            if prior == 'gauss':

                random_batch = get_gauss_prior(args=args)
                countgauss += 1

            elif prior == 'jigsaw':
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
                countjigsaw +=1
            elif prior == 'perlin':
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_perlin_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
                countperlin += 1
            if prior == 'hybrid':
                # 获取三个先验
                # 设置并获取高斯先验
                if args.surrogate_model == "resnet152" or args.surrogate_model == "efficientnet_b2" or args.surrogate_model == "regnet_y_8gf" :
                    args1 = curriculum_strategy_gauss_resnet152(iter_num, args)
                else:
                    args1 = curriculum_strategy_gauss(iter_num, args)
                # args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                if args.surrogate_model == "resnet152" or args.surrogate_model == "efficientnet_b2" or args.surrogate_model == "regnet_y_8gf":
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                else:
                    args2 = curriculum_strategy_jigsaw(iter_num, args2)
                # args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                # 设置并获取 Perlin 噪声先验
                if args.surrogate_model == "resnet152" or args.surrogate_model == "efficientnet_b2" or args.surrogate_model == "regnet_y_8gf":
                    args3 = curriculum_strategy_perlin_resnet152(iter_num, args3)
                else:
                    args3 = curriculum_strategy_perlin(iter_num, args3)
                # args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)
                if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
                # ===== 计算三个 prior（逐个算，释放显存）=====
                    gauss_ac_list, gauss_ac_near_list, gauss_delta_list, gauss_delta_near_list, gauss_kd_list = compute_prior_loss(
                        gauss_batch, args1, delta, prev_grad, model, args.num_copies, device
                    )
                    torch.cuda.empty_cache()

                    jigsaw_ac_list, jigsaw_ac_near_list, jigsaw_delta_list, jigsaw_delta_near_list, jigsaw_kd_list = compute_prior_loss(
                        jigsaw_batch, args2, delta, prev_grad, model, args.num_copies, device
                    )
                    torch.cuda.empty_cache()

                    perlin_ac_list, perlin_ac_near_list, perlin_delta_list, perlin_delta_near_list, perlin_kd_list = compute_prior_loss(
                        perlin_batch, args3, delta, prev_grad, model, args.num_copies, device
                    )
                    torch.cuda.empty_cache()
                weights_list = []
                weights_near_list = []

                num_eps = len(gauss_ac_list)

                for i in range(num_eps):
                    weights, weights_near = compute_prior_weights(
                        ac_gauss=gauss_ac_list[i],
                        ac_jigsaw=jigsaw_ac_list[i],
                        ac_perlin=perlin_ac_list[i],
                        ac_gauss_near=gauss_ac_near_list[i],
                        ac_jigsaw_near=jigsaw_ac_near_list[i],
                        ac_perlin_near=perlin_ac_near_list[i],
                        sharpness=args.sharpness,
                    )

                    weights_list.append(weights)
                    weights_near_list.append(weights_near)
                model.zero_grad()
                loss_list = []
                loss_near_list = []
                if args.re_weight != True:
                    for i in range(num_eps):
                        # =========================
                        # Gauss
                        # =========================
                        gauss_loss_i = l2_layer_loss(model, gauss_delta_list[i], args1, device)
                        gauss_near_loss_i = l2_layer_loss(model, gauss_delta_near_list[i], args1, device)

                        # =========================
                        # Jigsaw
                        # =========================
                        jigsaw_loss_i = l2_layer_loss(model, jigsaw_delta_list[i], args2, device)
                        jigsaw_near_loss_i = l2_layer_loss(model, jigsaw_delta_near_list[i], args2, device)

                        # =========================
                        # Perlin
                        # =========================
                        perlin_loss_i = l2_layer_loss(model, perlin_delta_list[i], args3, device)
                        perlin_near_loss_i = l2_layer_loss(model, perlin_delta_near_list[i], args3, device)
                        # =========================
                        # weights (eps-aware)
                        # =========================
                        w = weights_list[i]
                        w_near = weights_near_list[i]
                        # =========================
                        # accumulate
                        # =========================
                        loss_i = (
                                gauss_loss_i * w["gauss"] +
                                jigsaw_loss_i * w["jigsaw"] +
                                perlin_loss_i * w["perlin"]
                        )

                        loss_near_i = (
                                gauss_near_loss_i * w_near["gauss"] +
                                jigsaw_near_loss_i * w_near["jigsaw"] +
                                perlin_near_loss_i * w_near["perlin"]
                        )
                        loss_list.append(loss_i)
                        loss_near_list.append(loss_near_i)
                else:
                    for i in range(num_eps):
                        # =========================
                        # Gauss
                        # =========================
                        gauss_loss_i = l2_layer_loss_weight(
                            model,
                            gauss_delta_list[i],
                            gauss_kd_list[i],
                            args1,
                            num_copies,
                            device
                        )

                        gauss_near_loss_i = l2_layer_loss_weight(
                            model,
                            gauss_delta_near_list[i],
                            gauss_kd_list[i],
                            args1,
                            num_copies,
                            device
                        )

                        # =========================
                        # Jigsaw
                        # =========================
                        jigsaw_loss_i = l2_layer_loss_weight(
                            model,
                            jigsaw_delta_list[i],
                            jigsaw_kd_list[i],
                            args2,
                            num_copies,
                            device
                        )

                        jigsaw_near_loss_i = l2_layer_loss_weight(
                            model,
                            jigsaw_delta_near_list[i],
                            jigsaw_kd_list[i],
                            args2,
                            num_copies,
                            device
                        )

                        # =========================
                        # Perlin
                        # =========================
                        perlin_loss_i = l2_layer_loss_weight(
                            model,
                            perlin_delta_list[i],
                            perlin_kd_list[i],
                            args3,
                            num_copies,
                            device
                        )

                        perlin_near_loss_i = l2_layer_loss_weight(
                            model,
                            perlin_delta_near_list[i],
                            perlin_kd_list[i],
                            args3,
                            num_copies,
                            device
                        )

                        # =========================
                        # weights（必须是 list[i]）
                        # =========================
                        w = weights_list[i]
                        w_near = weights_near_list[i]

                        # =========================
                        # combine
                        # =========================
                        loss_i = (
                                gauss_loss_i * w["gauss"] +
                                jigsaw_loss_i * w["jigsaw"] +
                                perlin_loss_i * w["perlin"]
                        )

                        loss_near_i = (
                                gauss_near_loss_i * w_near["gauss"] +
                                jigsaw_near_loss_i * w_near["jigsaw"] +
                                perlin_near_loss_i * w_near["perlin"]
                        )

                        loss_list.append(loss_i)
                        loss_near_list.append(loss_near_i)
                # 比较当前扰动与邻域扰动的损失
                alpha = args.alpha
                loss = sum(loss_list) / len(loss_list)
                loss_near = sum(loss_near_list) / len(loss_near_list)

                loss_total = loss + alpha * torch.norm(loss - loss_near, 2)
                # 打印信息
                print(
                    f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")
                # 反向传播更新
                loss_total.backward()
                prev_grad = delta.grad.clone().detach()
                grad = delta.grad.detach().view(-1)
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(xi_min, xi_max)
            sat_prev = np.copy(sat)
            sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
            sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True
        # np.save(f'/home/ubuntu/tanzhi/results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',
        #         delta.cpu().detach().numpy())
        if i % 200 == 0 and i > 0:
            np.save(f'/home/ubuntu/tanzhi/results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',
                    delta.cpu().detach().numpy())
            print(f"[Checkpoint] Saved at iter {i}")
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            np.save(f'/home/ubuntu/tanzhi/results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy', delta.cpu().detach().numpy())
            print("保存成功")
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} 柏林图像：{countperlin}")
            print("\nGetting latest fooling rate...")
            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta
                print(f"Iter since last best: {iter_since_last_best}")
            else:
                iter_since_last_best += 1
                print(f"Iter since last best: {iter_since_last_best}")
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.data = delta.data / 2
            else:
                with torch.no_grad():
                    delta.data = delta.data * 0.8
            sat_should_rescale = False
    return best_uap
