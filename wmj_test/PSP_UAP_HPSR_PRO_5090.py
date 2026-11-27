import json
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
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
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def compute_prior_weights(
        ac_gauss,
        ac_jigsaw,
        ac_perlin,
        ac_gauss_near=None,
        ac_jigsaw_near=None,
        ac_perlin_near=None,
        sharpness=1,
):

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
    # -------- near_neg 分支（可选） --------
    weights_near= None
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

        weights_near_neg = {
            "gauss": weights_tensor_near[0].item(),
            "jigsaw": weights_tensor_near[1].item(),
            "perlin": weights_tensor_near[2].item(),
        }


    return weights, weights_near_neg

def save_diverse_deltas(diverse_deltas, save_dir="/home/ubuntu/tanzhi/PSP_UAP/results/images"):
    os.makedirs(save_dir, exist_ok=True)

    deltas_norm = diverse_deltas.clone()

    # 按通道归一化到 [0,1]，避免灰化
    for i in range(deltas_norm.size(0)):
        for c in range(deltas_norm.size(1)):
            channel = deltas_norm[i, c]
            c_min, c_max = channel.min(), channel.max()
            deltas_norm[i, c] = (channel - c_min) / (c_max - c_min + 1e-8)

    # 保存图片
    for i in range(deltas_norm.size(0)):
        save_path = os.path.join(save_dir, f"delta_{i:03d}.png")
        save_image(deltas_norm[i], save_path)

    print(f"Saved {deltas_norm.size(0)} diverse deltas to {save_dir}")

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
                    # 将先验图像转到 device（不加扰动）
                    # 将所有先验图像转移到指定设备
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    perlin_prior = perlin_batch.detach().to(device)
                    def apply_input_transform(semantic_delta, semantic_priors_kd,semantic_delta_near_neg,semantic_delta_near_pos, args, random_batch,device
                                              ):
                        for j in range(semantic_delta.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                # 执行旋转填充操作
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j]= rotate_fill_prior_PRO(
                                    semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j],args, random_batch, device)
                            elif prob.item() < 2 / 3:
                                # 执行缩放变换操作
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j] = scaling_transform_PRO(
                                    semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j],args, device)
                            else:
                                # 执行混洗操作
                                semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j] = shuffle_only_PRO(
                                    semantic_delta[j], semantic_priors_kd[j],semantic_delta_near_neg[j],semantic_delta_near_pos[j],
                                    num_block=args.shuffle_block)

                        return semantic_delta, semantic_priors_kd, semantic_delta_near_neg,semantic_delta_near_pos
                    deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

                    eps = args.neighbor_step
                    delta_near_neg = delta -  eps * prev_grad.sign()
                    deltas_near_neg =  delta_near_neg.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
                    delta_near_pos = delta +  eps * prev_grad.sign()
                    deltas_near_pos = delta_near_pos.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

                    # delta_near_neg.clamp_(xi_min, xi_max)
                    gauss_prior_expanded = gauss_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    gauss_semantic_priors = (gauss_prior_expanded + deltas).to(device)
                    for j in range(gauss_semantic_priors.size(0)):
                        gauss_semantic_priors[j] = random_crop_and_resize(
                            gauss_semantic_priors[j].unsqueeze(0),
                            prior=gauss_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)
                    gauss_semantic_delta = gauss_semantic_priors.detach() + deltas
                    gauss_semantic_delta_near_neg = gauss_semantic_priors.detach() + deltas_near_neg
                    gauss_semantic_delta_near_pos = gauss_semantic_priors.detach() + deltas_near_pos
                    gauss_semantic_priors_kd = gauss_semantic_priors.detach()

                    gauss_semantic_delta,gauss_semantic_priors_kd,gauss_semantic_delta_near_neg,gauss_semantic_delta_near_pos = apply_input_transform(gauss_semantic_delta, gauss_semantic_priors_kd,gauss_semantic_delta_near_neg,gauss_semantic_delta_near_pos,args1, gauss_batch,device)

                    # 计算 Gauss 差异
                    model.eval()
                    with torch.no_grad():
                        gauss_semantic_delta_logits = model(gauss_semantic_delta)
                        gauss_semantic_priors_kd_logits = model(gauss_semantic_priors_kd)
                        gauss_semantic_delta_near_neg_logits = model(gauss_semantic_delta_near_neg)
                        gauss_semantic_delta_near_pos_logits = model(gauss_semantic_delta_near_pos)
                    ac_gauss = kd_loss(gauss_semantic_delta_logits, gauss_semantic_priors_kd_logits,T=args1.temper)
                    ac_gauss_near_neg = kd_loss(gauss_semantic_delta_near_neg_logits, gauss_semantic_priors_kd_logits,T=args1.temper)
                    ac_gauss_near_pos = kd_loss(gauss_semantic_delta_near_pos_logits, gauss_semantic_priors_kd_logits,T=args1.temper)
                    # ========================================================
                    # ================== 阶段二：Jigsaw 激活差异 ==================
                    # 扩展 prior -> [num_copies, C, H, W]
                    jigsaw_prior_expanded = jigsaw_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    jigsaw_semantic_priors = (jigsaw_prior_expanded + deltas).to(device)
                    for j in range(jigsaw_semantic_priors.size(0)):
                        jigsaw_semantic_priors[j] = random_crop_and_resize(
                            jigsaw_semantic_priors[j].unsqueeze(0),
                            prior=jigsaw_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)
                    jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + deltas
                    jigsaw_semantic_delta_near_neg = jigsaw_semantic_priors.detach() + deltas_near_neg
                    jigsaw_semantic_delta_near_pos = jigsaw_semantic_priors.detach() + deltas_near_pos
                    jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()
                    jigsaw_semantic_delta,jigsaw_semantic_priors_kd,jigsaw_semantic_delta_near_neg,jigsaw_semantic_delta_near_pos = apply_input_transform(jigsaw_semantic_delta, jigsaw_semantic_priors_kd,jigsaw_semantic_delta_near_neg,jigsaw_semantic_delta_near_pos,args2, jigsaw_batch,device)

                    model.eval()
                    with torch.no_grad():
                        jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
                        jigsaw_semantic_priors_kd_logits = model(jigsaw_semantic_priors_kd)
                        jigsaw_semantic_delta_near_neg_logits = model(jigsaw_semantic_delta_near_neg)
                        jigsaw_semantic_delta_near_pos_logits = model(jigsaw_semantic_delta_near_pos)
                    ac_jigsaw = kd_loss(jigsaw_semantic_delta_logits, jigsaw_semantic_priors_kd_logits,T=args2.temper)
                    ac_jigsaw_near_neg = kd_loss(jigsaw_semantic_delta_near_neg_logits, jigsaw_semantic_priors_kd_logits,T=args2.temper)
                    ac_jigsaw_near_pos = kd_loss(jigsaw_semantic_delta_near_pos_logits, jigsaw_semantic_priors_kd_logits,T=args2.temper)
                    # 扩展 prior -> [num_copies, C, H, W]
                    perlin_prior_expanded = perlin_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    perlin_semantic_priors = (perlin_prior_expanded + deltas).to(device)
                    for j in range(perlin_semantic_priors.size(0)):
                        perlin_semantic_priors[j] = random_crop_and_resize(
                            perlin_semantic_priors[j].unsqueeze(0),
                            prior=perlin_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)
                    perlin_semantic_delta = perlin_semantic_priors.detach() + deltas
                    perlin_semantic_delta_near_neg = perlin_semantic_priors.detach() + deltas_near_neg
                    perlin_semantic_delta_near_pos = perlin_semantic_priors.detach() + deltas_near_pos
                    perlin_semantic_priors_kd = perlin_semantic_priors.detach()
                    perlin_semantic_delta,perlin_semantic_priors_kd,perlin_semantic_delta_near_neg,perlin_semantic_delta_near_pos = apply_input_transform(perlin_semantic_delta, perlin_semantic_priors_kd,perlin_semantic_delta_near_neg,perlin_semantic_delta_near_pos,args3, perlin_batch,device)
                    model.eval()
                    with torch.no_grad():
                        perlin_semantic_delta_logits = model(perlin_semantic_delta)
                        perlin_semantic_priors_kd_logits = model(perlin_semantic_priors_kd)
                        perlin_semantic_delta_near_neg_logits = model(perlin_semantic_delta_near_neg)
                        perlin_semantic_delta_near_pos_logits = model(perlin_semantic_delta_near_pos)
                    ac_perlin = kd_loss(perlin_semantic_delta_logits, perlin_semantic_priors_kd_logits,T=args3.temper)
                    ac_perlin_near_neg = kd_loss(perlin_semantic_delta_near_neg_logits, perlin_semantic_priors_kd_logits,T=args3.temper)
                    ac_perlin_near_pos = kd_loss(perlin_semantic_delta_near_pos_logits, perlin_semantic_priors_kd_logits,T=args3.temper)
                weights, weights_near_neg = compute_prior_weights(
                    ac_gauss,
                    ac_jigsaw,
                    ac_perlin,
                    ac_gauss_near_neg,
                    ac_jigsaw_near_neg,
                    ac_perlin_near_neg,
                    sharpness=args.sharpness,
                )
                weights, weights_near_pos = compute_prior_weights(
                    ac_gauss,
                    ac_jigsaw,
                    ac_perlin,
                    ac_gauss_near_pos,
                    ac_jigsaw_near_pos,
                    ac_perlin_near_pos,
                    sharpness=args.sharpness,
                )
        model.zero_grad()
        if args.re_weight != True:
            gauss_loss = l2_layer_loss(model, gauss_semantic_delta, args1, device)
            gauss_near_neg_loss = l2_layer_loss(model, gauss_semantic_delta_near_neg, args1, device)
            gauss_near_pos_loss = l2_layer_loss(model, gauss_semantic_delta_near_pos, args1, device)
            jigsaw_loss = l2_layer_loss(model, jigsaw_semantic_delta, args2, device)
            jigsaw_near_neg_loss = l2_layer_loss(model, jigsaw_semantic_delta_near_neg, args2, device)
            jigsaw_near_pos_loss = l2_layer_loss(model, jigsaw_semantic_delta_near_pos, args2, device)
            perlin_loss = l2_layer_loss(model, perlin_semantic_delta, args3, device)
            perlin_near_neg_loss = l2_layer_loss(model, perlin_semantic_delta_near_neg, args3, device)
            perlin_near_pos_loss = l2_layer_loss(model, perlin_semantic_delta_near_pos, args3, device)
            loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]
            loss_near_neg = gauss_near_neg_loss * weights_near_neg["gauss"] + jigsaw_near_neg_loss * weights_near_neg["jigsaw"] + perlin_near_neg_loss * weights_near_neg["perlin"]
            loss_near_pos = gauss_near_pos_loss * weights_near_pos["gauss"] + jigsaw_near_pos_loss * weights_near_pos["jigsaw"] + perlin_near_pos_loss * weights_near_pos["perlin"]
        else:
            gauss_loss = l2_layer_loss_weight(model, gauss_semantic_delta, gauss_semantic_priors_kd, args1, num_copies,
                                              device)
            gauss_near_neg_loss = l2_layer_loss_weight(model, gauss_semantic_delta_near_neg, gauss_semantic_priors_kd, args1,
                                                  num_copies, device)
            gauss_near_pos_loss = l2_layer_loss_weight(model, gauss_semantic_delta_near_pos, gauss_semantic_priors_kd, args1,
                                                  num_copies, device)
            jigsaw_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta, jigsaw_semantic_priors_kd, args2,
                                               num_copies, device)
            jigsaw_near_neg_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta_near_neg, jigsaw_semantic_priors_kd, args2,
                                                  num_copies, device)
            jigsaw_near_pos_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta_near_pos, jigsaw_semantic_priors_kd, args2,
                                                  num_copies, device)
            perlin_loss = l2_layer_loss_weight(model, perlin_semantic_delta, perlin_semantic_priors_kd, args3,
                                               num_copies, device)
            perlin_near_neg_loss = l2_layer_loss_weight(model, perlin_semantic_delta_near_neg, perlin_semantic_priors_kd, args3,
                                                  num_copies, device)
            perlin_near_pos_loss = l2_layer_loss_weight(model, perlin_semantic_delta_near_pos, perlin_semantic_priors_kd, args3,
                                                  num_copies, device)
            loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]
            loss_near_neg = gauss_near_neg_loss * weights_near_neg["gauss"] + jigsaw_near_neg_loss * weights_near_neg["jigsaw"] + perlin_near_neg_loss * weights_near_neg["perlin"]
            loss_near_pos = gauss_near_pos_loss * weights_near_pos["gauss"] + jigsaw_near_pos_loss * weights_near_pos["jigsaw"] + perlin_near_pos_loss * weights_near_pos["perlin"]
        # 比较当前扰动与邻域扰动的损失
        alpha = args.alpha
        curvature = torch.abs(loss_near_pos + loss_near_neg - 2 * loss)
        loss_total = loss + alpha * curvature
        # 打印信息
        print(f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near_neg = {loss_near_neg.item():.6f},loss_near_pos = {loss_near_pos.item():.6f}")
        # 反向传播更新
        loss_total.backward()
        prev_grad = delta.grad.clone().detach()
        grad = delta.grad.detach().view(-1)
        # prev_grad = prev_grad / (prev_grad.norm() + 1e-8)
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        # if i % 200 == 0 and i > 0:
        #     np.save(
        #         f'/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/Hyper_search/PSP_UAP_HPSR_{args.surrogate_model}_{args.prior}_{args.epsilon}_{args.sharpness}_{args.alpha}_checkpoint_delta_iter_{i}.npy',
        #         delta.cpu().detach().numpy())
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True
        np.save(f'/home/ubuntu/tanzhi/PSP_UAP/results/midstate/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',
                delta.cpu().detach().numpy())
        # if i % 200 == 0 and i > 0:
        #     np.save(f'results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',
        #             delta.cpu().detach().numpy())
        #     print(f"[Checkpoint] Saved at iter {i}")
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            np.save(f'/home/ubuntu/tanzhi/PSP_UAP/results/midstate/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy', delta.cpu().detach().numpy())
            print("保存成功")
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} 柏林图像：{countperlin}")
            print("\nGetting latest fooling rate...")
            save_diverse_deltas(deltas)
            print("diverse_delta保存成功")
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
