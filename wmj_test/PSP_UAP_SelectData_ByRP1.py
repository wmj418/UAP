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
def save_diverse_delta(delta, save_path="results/diverse_deltas/delta.png"):
    """
    保存单个 delta 图像（自动归一化到 [0,1]）
    如果文件已存在，自动重命名为 delta1.png, delta2.png, ...
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # ===== 自动重命名逻辑 =====
    base, ext = os.path.splitext(save_path)
    counter = 1
    new_path = save_path
    while os.path.exists(new_path):
        new_path = f"{base}{counter}{ext}"
        counter += 1

    # ===== 归一化处理 =====
    delta_norm = delta.detach().clone()
    c_min, c_max = delta_norm.min(), delta_norm.max()
    delta_norm = (delta_norm - c_min) / (c_max - c_min + 1e-8)

    # 兼容 batch delta
    if delta_norm.dim() == 4:
        delta_norm = delta_norm[0]

    # ===== 保存图像 =====
    save_image(delta_norm, new_path)
    print(f"✅ Delta saved to {new_path}")

# def make_generators():
#     """为 gauss / jigsaw / perlin 各自创建四个随机生成器，稍微不同即可。"""
#     gens = {}
#     for prior in ["gauss", "jigsaw", "perlin"]:
#         gens[prior] = {}
#         for name in ["prob", "rotate", "scale", "shuffle"]:
#             seed = torch.randint(0, 10000, (1,)).item()  # 取出整数
#             gens[prior][name] = torch.Generator(device="cpu").manual_seed(seed)
#     return gens
# def apply_input_transform(p, args, random_batch,generator_prob, generator_rotate, generator_scale, generator_shuffle
#                                   ):
#         for j in range(p.size(0)):
#             prob = torch.rand(1, generator=generator_prob)
#             seed_rotate = torch.randint(0, 100000, (1,), generator=generator_rotate).item()
#             seed_scale = torch.randint(0, 100000, (1,), generator=generator_scale).item()
#             seed_shuffle = torch.randint(0, 100000, (1,), generator=generator_shuffle).item()
#             if prob.item() < 1 / 3:
#                 p[j]= rotate_fill_prior(
#                     x=p[j],
#                     args=args,
#                     random_batch=random_batch,
#                     seed=seed_rotate,
#                 )
#             elif prob.item() < 2 / 3:
#                 # 执行缩放变换操作
#                 p[j] = scaling_transform(
#                     x=p[j],
#                     args=args,
#                     seed=seed_scale,
#                 )
#             else:
#                 # 执行混洗操作
#                 p[j] = shuffle_only(
#                     x=p[j],
#                     num_block=args.shuffle_block,
#                     seed=seed_shuffle
#                 )
#         return p
def apply_input_transform(semantic_delta, semantic_priors_kd, args, random_batch,device):
    for j in range(semantic_delta.size(0)):
        prob = torch.rand(1)
        if prob.item() < 1 / 3:
            # 执行旋转填充操作
            semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior(
                semantic_delta[j], semantic_priors_kd[j], args, random_batch, device)
        elif prob.item() < 2 / 3:
            # 执行缩放变换操作
            semantic_delta[j], semantic_priors_kd[j] = scaling_transform(
                semantic_delta[j], semantic_priors_kd[j], args, device)
        else:
            # 执行混洗操作
            semantic_delta[j], semantic_priors_kd[j] = shuffle_only(
                semantic_delta[j], semantic_priors_kd[j],
                num_block=args.shuffle_block)

    return semantic_delta, semantic_priors_kd
def compute_prior_loss(model, delta, prior_batch, args,prior_type, num_copies, device):
    """
    串行计算单个先验的 loss，显存安全
    """
    if prior_batch is None:
        return None, None

    # 将先验转 device
    prior = prior_batch.detach().to(device)

    # 扩展 delta
    deltas = delta.repeat(num_copies * prior_batch.size(0), 1, 1, 1)

    # 扩展 prior
    prior_expanded = prior.repeat(num_copies, 1, 1, 1)

    # 叠加得到 semantic_priors
    semantic_priors = (prior_expanded + deltas).to(device)

    # 数据增强
    for j in range(semantic_priors.size(0)):
        semantic_priors[j] = random_crop_and_resize(
            semantic_priors[j].unsqueeze(0),
            prior=prior_batch,
            scale_crop=(0.08, 1),
            ratio_crop=(3./4., 4./3.)
        ).squeeze(0)

    semantic_delta = semantic_priors.detach() + deltas
    semantic_priors_kd = semantic_priors.detach()

    # 可选的输入变换

    # apply_input_transform(
    #     semantic_delta, args, prior_batch,
    #     generators[prior_type]["prob"],
    #     generators[prior_type]["rotate"],
    #     generators[prior_type]["scale"],
    #     generators[prior_type]["shuffle"]
    # )
    # apply_input_transform(
    #     semantic_priors_kd, args, prior_batch,
    #     generators[prior_type]["prob"],
    #     generators[prior_type]["rotate"],
    #     generators[prior_type]["scale"],
    #     generators[prior_type]["shuffle"]
    # )
    semantic_delta, semantic_priors_kd = apply_input_transform(semantic_delta,semantic_priors_kd, args, prior_batch, device)
    # 计算激活差（kd_loss）
    model.eval()
    with torch.no_grad():
        delta_logits = model(semantic_delta)
        priors_logits = model(semantic_priors_kd)
    ac = kd_loss(delta_logits, priors_logits, T=args.temper)

    # 计算 l2_loss
    model.zero_grad()
    if args.re_weight:
        loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copies, device)
    else:
        loss = l2_layer_loss(model, semantic_delta, args, device)

    # 释放显存
    del prior, prior_expanded, semantic_delta,  delta_logits
    torch.cuda.empty_cache()

    return ac, loss, semantic_priors, priors_logits,semantic_priors_kd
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
    # 冷却计数器（若不为 0 表示该类型正在冷却中）
    # activation_diff_history = {
    #     "gauss": [],
    #     "jigsaw": [],
    #     "perlin": []
    # }
    # class_distribution_history = {
    #     "gauss": Counter(),
    #     "jigsaw": Counter(),
    #     "perlin": Counter()
    # }
    # prior_class_distribution_history = {
    #     "gauss": Counter(),
    #     "jigsaw": Counter(),
    #     "perlin": Counter()
    # }
    # count_new = 0
    # count_old = 0
    max_counts = {"gauss": 0, "jigsaw": 0, "perlin": 0}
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
                args = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args)
                countgauss += 1

            elif prior == 'jigsaw':
                args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
                countjigsaw +=1
            elif prior == 'perlin':
                args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
                countperlin += 1
            if prior == 'hybrid':
                # 获取三个先验
                # 设置并获取高斯先验
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                # 设置并获取 Perlin 噪声先验
                args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)
                # generators = make_generators()
                # ac_gauss, gauss_loss, gauss_semantic_priors, gauss_semantic_priors_kd_logits, gauss_semantic_priors_kd= compute_prior_loss(model, delta, gauss_batch, args1, "gauss",generators, num_copies, device)
                # ac_jigsaw, jigsaw_loss, jigsaw_semantic_priors, jigsaw_semantic_priors_kd_logits, jigsaw_semantic_priors_kd = compute_prior_loss(model, delta, jigsaw_batch, args2,"jigsaw",generators, num_copies, device)
                # ac_perlin, perlin_loss, perlin_semantic_priors, perlin_semantic_priors_kd_logits, perlin_semantic_priors_kd = compute_prior_loss(model, delta, perlin_batch, args3, "perlin",generators,num_copies, device)
                ac_gauss, gauss_loss, gauss_semantic_priors, gauss_semantic_priors_kd_logits, gauss_semantic_priors_kd= compute_prior_loss(model, delta, gauss_batch, args1, "gauss", num_copies, device)
                ac_jigsaw, jigsaw_loss, jigsaw_semantic_priors, jigsaw_semantic_priors_kd_logits, jigsaw_semantic_priors_kd = compute_prior_loss(model, delta, jigsaw_batch, args2,"jigsaw", num_copies, device)
                ac_perlin, perlin_loss, perlin_semantic_priors, perlin_semantic_priors_kd_logits, perlin_semantic_priors_kd = compute_prior_loss(model, delta, perlin_batch, args3, "perlin",num_copies, device)
                # 计算权重
                def safe_item(x):
                    if isinstance(x, torch.Tensor):
                        return x.mean().item()  # 聚合成标量后取 item
                    return float(x)
                ga = safe_item(ac_gauss)
                ji = safe_item(ac_jigsaw)
                pe = safe_item(ac_perlin)
                # ga, ji, pe = map(lambda x: x.item(), [ac_gauss, ac_jigsaw, ac_perlin])
                ac_tensor = torch.tensor([ga, ji, pe], dtype=torch.float32)
                mean = ac_tensor.mean()
                norm_diff = (ac_tensor - mean).abs()
                sharpness = 4
                score = (1 / norm_diff) ** sharpness
                weights_tensor = score / score.sum()
                weights = {
                    "gauss": weights_tensor[0].item(),
                    "jigsaw": weights_tensor[1].item(),
                    "perlin": weights_tensor[2].item(),
                }
                print(weights)
                max_idx = torch.argmax(weights_tensor).item()
                # 对应先验名字
                prior_names = ["gauss", "jigsaw", "perlin"]
                max_name = prior_names[max_idx]

                # 计数加一
                max_counts[max_name] += 1

                print(max_counts)
                # 最终加权 loss
                loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]
                loss.backward()
                optimizer.step()
                # grad1 = torch.autograd.grad(loss, delta, retain_graph=True)[0]
                # step_size = 0.0001
                # delta_new = delta + step_size * grad1.sign()
                # #
                # # # ===== 3️⃣ 生成 semantic_delta_new =====
                # gauss_semantic_delta_new = gauss_semantic_priors + delta_new.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
                # jigsaw_semantic_delta_new = jigsaw_semantic_priors + delta_new.repeat(num_copies * jigsaw_batch.size(0), 1, 1,
                #                                                                       1)
                # perlin_semantic_delta_new= perlin_semantic_priors + delta_new.repeat(num_copies * perlin_batch.size(0), 1, 1,1)
                # apply_input_transform(gauss_semantic_delta_new, args1, gauss_batch, generators["gauss"]["prob"],generators["gauss"]["rotate"],generators["gauss"]["scale"],generators["gauss"]["shuffle"])
                # apply_input_transform(jigsaw_semantic_delta_new, args2, jigsaw_batch, generators["jigsaw"]["prob"],generators["jigsaw"]["rotate"],generators["jigsaw"]["scale"],generators["jigsaw"]["shuffle"])
                # apply_input_transform(perlin_semantic_delta_new, args3, perlin_batch, generators["perlin"]["prob"],generators["perlin"]["rotate"],generators["perlin"]["scale"],generators["perlin"]["shuffle"])
                # # # ===== 4️⃣ 模型前向计算 logits =====
                # with torch.no_grad():
                #     gauss_logits_new = model(gauss_semantic_delta_new)
                #     jigsaw_logits_new = model(jigsaw_semantic_delta_new)
                #     perlin_logits_new = model(perlin_semantic_delta_new)
                # # # ===== 5️⃣ 计算 KD loss 并生成动态权重 =====
                # ac_gauss_new = kd_loss(gauss_logits_new, gauss_semantic_priors_kd_logits, T=args1.temper)
                # ac_jigsaw_new = kd_loss(jigsaw_logits_new, jigsaw_semantic_priors_kd_logits, T=args2.temper)
                # ac_perlin_new = kd_loss(perlin_logits_new, perlin_semantic_priors_kd_logits, T=args3.temper)
                # ga_new = safe_item(ac_gauss_new)
                # ji_new= safe_item(ac_jigsaw_new)
                # pe_new= safe_item(ac_perlin_new)
                #
                # ac_tensor_new = torch.tensor([ga_new, ji_new, pe_new], dtype=torch.float32)
                # mean_new = ac_tensor_new.mean()
                # norm_diff_new = (ac_tensor_new - mean_new).abs()
                # score_new = (1 / norm_diff_new) ** sharpness
                # weights_tensor_new = score_new / score_new.sum()
                # weights_new = {
                #     "gauss_new": weights_tensor_new[0].item(),
                #     "jigsaw_new": weights_tensor_new[1].item(),
                #     "perlin_new": weights_tensor_new[2].item(),
                #  }
                # #
                # #
                # # # ===== 6️⃣ 计算 loss_new =====
                # if args.re_weight:
                #     gauss_loss_new = l2_layer_loss_weight(model, gauss_semantic_delta_new, gauss_semantic_priors_kd, args1,
                #                                           num_copies, device)
                #     jigsaw_loss_new = l2_layer_loss_weight(model, jigsaw_semantic_delta_new, jigsaw_semantic_priors_kd, args2,
                #                                            num_copies, device)
                #     perlin_loss_new = l2_layer_loss_weight(model, perlin_semantic_delta_new, perlin_semantic_priors_kd, args3,
                #                                            num_copies, device)
                # else:
                #     gauss_loss_new = l2_layer_loss(model, gauss_semantic_delta_new, args1, device)
                #     jigsaw_loss_new = l2_layer_loss(model, jigsaw_semantic_delta_new, args2, device)
                #     perlin_loss_new = l2_layer_loss(model, perlin_semantic_delta_new, args3, device)
                #
                # loss_new = gauss_loss_new * weights_new["gauss_new"] + jigsaw_loss_new * weights_new[
                #     "jigsaw_new"] + perlin_loss_new * weights_new["perlin_new"]
                #
                # # ===== 7️⃣ 用 loss_new 更新 delta =====
                # losses = [loss, loss_new]
                # # # softmax 权重（loss 越大，权重越大）
                # T = 1  # 温度参数，可调节“尖锐度”，T 越小越偏向最大值
                # scores = torch.stack([loss.detach(), loss_new.detach()])
                # weights = torch.softmax(scores / T, dim=0)
                # print("weights =", weights)
                # # 用加权组合做反向传播
                # loss_total = weights[0]* losses[0] + weights[1] * losses[1]
                # optimizer.zero_grad()

        #
        # print(f"Selected loss index: {max_idx}, value: {loss_values[max_idx]:.6f}")

        with torch.no_grad():
            # ===== 1. 基础裁剪 =====
            delta.clamp_(xi_min, xi_max)

        # ===== 3. 更新饱和度信息 =====
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)

        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            np.save(f'results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy', delta.cpu().detach().numpy())
            print("保存成功")
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} 柏林图像：{countperlin}")
            print("\nGetting latest fooling rate...")
            save_diverse_delta(delta)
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
    # plot_activation_diff_trends(activation_diff_history)
    # plot_activation_diff_stacked_bar(activation_diff_history)
    # with open("results/max_counts.json", "w") as f:
    #     json.dump(max_counts, f, indent=4, ensure_ascii=False)
    # plot_final_class_distribution(class_distribution_history,iter_num,save_dir="results/semantic_class")
    # plot_final_class_distribution(prior_class_distribution_history, iter_num,save_dir='results/prior_class')
    return best_uap
