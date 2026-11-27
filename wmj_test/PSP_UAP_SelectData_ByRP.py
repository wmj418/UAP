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
# def plot_final_class_distribution(class_distribution_history, iter_num, save_dir=None, top_k=10):
#     """
#     堆叠柱状图：Gauss / Jigsaw / Perlin
#     - 只显示出现次数最多的前 top_k 类
#     - 横向长条
#     - 数量显示在柱子最右端
#     - 不显示0
#     - y轴高度自适应防止标签重叠
#     """
#
#     # 所有先验的类别合集，只保留出现过的
#     all_classes = set()
#     for prior_name in ["gauss", "jigsaw", "perlin"]:
#         counter = class_distribution_history[prior_name]
#         all_classes.update(cls for cls, cnt in counter.items() if cnt > 0)
#     all_classes = sorted(all_classes)
#
#     if not all_classes:
#         print(f"No classes with counts at iter {iter_num}.")
#         return
#
#     # 初始化每个先验的 counts
#     gauss_counts = np.array([class_distribution_history["gauss"].get(cls, 0) for cls in all_classes])
#     jigsaw_counts = np.array([class_distribution_history["jigsaw"].get(cls, 0) for cls in all_classes])
#     perlin_counts = np.array([class_distribution_history["perlin"].get(cls, 0) for cls in all_classes])
#
#     # 计算总数量
#     total_counts = gauss_counts + jigsaw_counts + perlin_counts
#
#     # 按总数量降序排序
#     sorted_idx = np.argsort(-total_counts)
#     all_classes = [all_classes[i] for i in sorted_idx]
#     gauss_counts = gauss_counts[sorted_idx]
#     jigsaw_counts = jigsaw_counts[sorted_idx]
#     perlin_counts = perlin_counts[sorted_idx]
#     total_counts = total_counts[sorted_idx]
#
#     # 只保留前 top_k
#     top_k = min(top_k, len(all_classes))
#     all_classes = all_classes[:top_k]
#     gauss_counts = gauss_counts[:top_k]
#     jigsaw_counts = jigsaw_counts[:top_k]
#     perlin_counts = perlin_counts[:top_k]
#     total_counts = total_counts[:top_k]
#
#     y = np.arange(len(all_classes))
#
#     # 自适应高度
#     height_per_class = 0.6
#     fig_height = max(4, len(all_classes) * height_per_class + 2)
#     plt.figure(figsize=(12, fig_height))
#
#     # 堆叠柱状图
#     plt.barh(y, gauss_counts, color='#6baed6', label='Gauss')
#     plt.barh(y, jigsaw_counts, left=gauss_counts, color='#fd8d3c', label='Jigsaw')
#     left_sum = gauss_counts + jigsaw_counts
#     plt.barh(y, perlin_counts, left=left_sum, color='#74c476', label='Perlin')
#
#     # 美化
#     plt.yticks(y, all_classes, fontsize=10)
#     plt.gca().invert_yaxis()  # 翻转 y 轴，使数量最大在上方
#     plt.xlabel("Sample Count", fontsize=12)
#     plt.ylabel("Class ID", fontsize=12)
#     plt.title(f"Top-{top_k} Class Distribution (iter={iter_num})", fontsize=14)
#     plt.grid(axis='x', linestyle='--', alpha=0.5)
#     plt.legend(fontsize=10)
#
#     # 显示总数量
#     max_total = max(total_counts) if len(total_counts) > 0 else 1
#     for i, total in enumerate(total_counts):
#         if total > 0:
#             plt.text(total + max_total*0.01, i, str(total), va='center', ha='left',
#                      fontsize=9, fontweight='bold', color='black')
#
#     plt.tight_layout()
#     if save_dir:
#         os.makedirs(save_dir, exist_ok=True)
#         save_path = os.path.join(save_dir, f"class_dist_iter{iter_num}_top{top_k}.png")
#         plt.savefig(save_path, dpi=300, bbox_inches="tight")
#         print(f"[Iter {iter_num}] Top-{top_k} 三个先验分布图已保存到 {save_path}")
#         plt.close()
#     else:
#         plt.show()

def save_diverse_deltas(diverse_deltas, save_dir="results/diverse_deltas"):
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
                if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
                    # 将先验图像转到 device（不加扰动）
                    # 将所有先验图像转移到指定设备
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    perlin_prior = perlin_batch.detach().to(device)
        def apply_input_transform(p, args, random_batch,generator_prob, generator_rotate, generator_scale, generator_shuffle
                                  ):
            for j in range(p.size(0)):
                prob = torch.rand(1, generator=generator_prob)
                seed_rotate = torch.randint(0, 100000, (1,), generator=generator_rotate).item()
                seed_scale = torch.randint(0, 100000, (1,), generator=generator_scale).item()
                seed_shuffle = torch.randint(0, 100000, (1,), generator=generator_shuffle).item()
                if prob.item() < 1 / 3:
                    p[j]= rotate_fill_prior(
                        x=p[j],
                        args=args,
                        random_batch=random_batch,
                        seed=seed_rotate,
                    )
                elif prob.item() < 2 / 3:
                    # 执行缩放变换操作
                    p[j] = scaling_transform(
                        x=p[j],
                        args=args,
                        seed=seed_scale,
                    )
                else:
                    # 执行混洗操作
                    p[j] = shuffle_only(
                        x=p[j],
                        num_block=args.shuffle_block,
                        seed=seed_shuffle
                    )
            return p
            # gauss_semantic = gauss_prior + delta
            # gauss_semantic_priors = gauss_semantic.repeat(num_copies, 1, 1, 1).to(device)
        # diverse_deltas = diversify_delta(model=model,delta=delta, num_copies=num_copies * gauss_batch.size(0),device=device)
        deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
        # diverse_deltas = diversify_delta(delta=delta, model=model,num_copies=num_copies * gauss_batch.size(0),  device="cuda")
        # 扩展 prior -> [num_copies, C, H, W]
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
        gauss_semantic_delta = gauss_semantic_priors.detach() + delta.repeat(
            num_copies * gauss_batch.size(0), 1, 1, 1)
        gauss_semantic_priors_kd = gauss_semantic_priors.detach()
        seed_prob_seed_gauss = torch.randint(0, 10000, (1,)).item()
        generator_prob_gauss = torch.Generator(device='cpu').manual_seed(seed_prob_seed_gauss)
        seed_rotate_seed_gauss = torch.randint(0, 10000, (1,)).item()
        generator_rotate_gauss = torch.Generator(device='cpu').manual_seed(seed_rotate_seed_gauss)
        seed_scale_seed_gauss = torch.randint(0, 10000, (1,)).item()
        generator_scale_gauss = torch.Generator(device='cpu').manual_seed(seed_scale_seed_gauss)
        seed_shuffle_seed_gauss = torch.randint(0, 10000, (1,)).item()
        generator_shuffle_gauss = torch.Generator(device='cpu').manual_seed(seed_shuffle_seed_gauss)

        apply_input_transform(gauss_semantic_delta, args1, gauss_batch,generator_prob_gauss,generator_rotate_gauss,generator_scale_gauss, generator_shuffle_gauss
                              )
        apply_input_transform(gauss_semantic_priors_kd,args1,gauss_batch,generator_prob_gauss,generator_rotate_gauss,generator_scale_gauss, generator_shuffle_gauss)

        # 计算 Gauss 差异
        model.eval()
        with torch.no_grad():
            gauss_semantic_delta_logits = model(gauss_semantic_delta)
            gauss_semantic_priors_kd_logits = model(gauss_semantic_priors_kd)
        ac_gauss = kd_loss(gauss_semantic_delta_logits, gauss_semantic_priors_kd_logits,T=args1.temper)
        # ========================================================

        # ================== 阶段二：Jigsaw 激活差异 ==================
        # jigsaw_semantic = jigsaw_prior + delta
        # jigsaw_semantic_priors = jigsaw_semantic.repeat(num_copies, 1, 1, 1).to(device)
        # diverse_deltas = diversify_delta(model=model,delta=delta, num_copies=num_copies * jigsaw_batch.size(0),device=device)
        # diverse_deltas = diversify_delta(delta=delta,  model=model,num_copies=num_copies * jigsaw_batch.size(0),
        #                                          device="cuda")
        # deltas = delta.repeat(num_copies * jigsaw_batch.size(0), 1, 1, 1)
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
        jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + delta.repeat(
            num_copies * jigsaw_batch.size(0), 1, 1, 1)
        jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()
        seed_prob_seed_jigsaw = torch.randint(0, 10000, (1,)).item()
        generator_prob_jigsaw = torch.Generator(device='cpu').manual_seed(seed_prob_seed_jigsaw)
        seed_rotate_seed_jigsaw = torch.randint(0, 10000, (1,)).item()
        generator_rotate_jigsaw = torch.Generator(device='cpu').manual_seed(seed_rotate_seed_jigsaw)
        seed_scale_seed_jigsaw = torch.randint(0, 10000, (1,)).item()
        generator_scale_jigsaw = torch.Generator(device='cpu').manual_seed(seed_scale_seed_jigsaw)
        seed_shuffle_seed_jigsaw = torch.randint(0, 10000, (1,)).item()
        generator_shuffle_jigsaw = torch.Generator(device='cpu').manual_seed(seed_shuffle_seed_jigsaw)

        apply_input_transform(jigsaw_semantic_delta,args2, jigsaw_batch,generator_prob_jigsaw,generator_rotate_jigsaw, generator_scale_jigsaw, generator_shuffle_jigsaw
                              )
        apply_input_transform(jigsaw_semantic_priors_kd,args2,jigsaw_batch,generator_prob_jigsaw,generator_rotate_jigsaw, generator_scale_jigsaw, generator_shuffle_jigsaw)
        model.eval()
        with torch.no_grad():
            jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
            jigsaw_semantic_priors_kd_logits = model(jigsaw_semantic_priors_kd)
        ac_jigsaw = kd_loss(jigsaw_semantic_delta_logits, jigsaw_semantic_priors_kd_logits,T=args2.temper)
        # ========================================================

        # ================== 阶段三：Perlin 激活差异 ==================
        # perlin_semantic = perlin_prior + delta
        # perlin_semantic_priors = perlin_semantic.repeat(num_copies, 1, 1, 1).to(device)

        # diverse_deltas = diversify_delta(model=model,delta=delta, num_copies=num_copies * perlin_batch.size(0),device=device)
        # diverse_deltas = diversify_delta(delta=delta, model=model, num_copies=num_copies * perlin_batch.size(0),
        #                                          device="cuda")
        # deltas = delta.repeat(num_copies * perlin_batch.size(0), 1, 1, 1)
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


        perlin_semantic_delta = perlin_semantic_priors.detach() + delta.repeat(
            num_copies * perlin_batch.size(0), 1, 1, 1)
        perlin_semantic_priors_kd = perlin_semantic_priors.detach()
        seed_prob_seed_perlin = torch.randint(0, 10000, (1,)).item()
        generator_prob_perlin = torch.Generator(device='cpu').manual_seed(seed_prob_seed_perlin)
        seed_rotate_seed_perlin = torch.randint(0, 10000, (1,)).item()
        generator_rotate_perlin = torch.Generator(device='cpu').manual_seed(seed_rotate_seed_perlin)
        seed_scale_seed_perlin = torch.randint(0, 10000, (1,)).item()
        generator_scale_perlin = torch.Generator(device='cpu').manual_seed(seed_scale_seed_perlin)
        seed_shuffle_seed_perlin = torch.randint(0, 10000, (1,)).item()
        generator_shuffle_perlin = torch.Generator(device='cpu').manual_seed(seed_shuffle_seed_perlin)

        apply_input_transform(perlin_semantic_delta, args3, perlin_batch,generator_prob_perlin,generator_rotate_perlin, generator_scale_perlin, generator_shuffle_perlin
                              )
        apply_input_transform(perlin_semantic_priors_kd,args3,perlin_batch,generator_prob_perlin,generator_rotate_perlin, generator_scale_perlin, generator_shuffle_perlin)

        # def get_preds_per_sample(x, model, device, batch_size=8):
        #     """
        #     按小批量或单样本预测，返回 numpy array
        #     """
        #     model.eval()
        #     preds = []
        #     with torch.no_grad():
        #         for i in range(0, x.size(0), batch_size):
        #             batch = x[i:i + batch_size].to(device)
        #             logits = model(batch)
        #             batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
        #             preds.extend(batch_preds.tolist())
        #     return np.array(preds)

        # # 累积统计
        # preds_gauss = get_preds_per_sample(gauss_semantic_priors_kd, model, device)
        # preds_jigsaw = get_preds_per_sample(jigsaw_semantic_priors_kd, model, device)
        # preds_perlin = get_preds_per_sample(perlin_semantic_priors_kd, model, device)
        #
        # class_distribution_history["gauss"].update(preds_gauss.tolist())
        # class_distribution_history["jigsaw"].update(preds_jigsaw.tolist())
        # class_distribution_history["perlin"].update(preds_perlin.tolist())
        #
        # preds_prior_gauss = get_preds_per_sample(gauss_prior_expanded, model, device)
        # preds_prior_jigsaw = get_preds_per_sample(jigsaw_prior_expanded, model, device)
        # preds_prior_perlin = get_preds_per_sample(perlin_prior_expanded, model, device)
        #
        #
        # prior_class_distribution_history["gauss"].update(preds_prior_gauss.tolist())
        # prior_class_distribution_history["jigsaw"].update(preds_prior_jigsaw.tolist())
        # prior_class_distribution_history["perlin"].update(preds_prior_perlin.tolist())
        # if iter_num % 1000 == 0:
        #     plot_final_class_distribution(class_distribution_history, iter_num,
        #                                   save_dir='results/semantic_class')
        #     plot_final_class_distribution(prior_class_distribution_history, iter_num,
        #                                   save_dir='results/prior_class')
        # 计算 Perlin 差异
        model.eval()

        with torch.no_grad():
            perlin_semantic_delta_logits = model(perlin_semantic_delta)
            perlin_semantic_priors_kd_logits = model(perlin_semantic_priors_kd)
        ac_perlin = kd_loss(perlin_semantic_delta_logits, perlin_semantic_priors_kd_logits,T=args3.temper)
        # === 初始化变量 ===
        def safe_item(x):
            if isinstance(x, torch.Tensor):
                return x.mean().item()  # 聚合成标量后取 item
            return float(x)
        # 记录激活差
        ga = safe_item(ac_gauss)
        ji = safe_item(ac_jigsaw)
        pe = safe_item(ac_perlin)
        ac_tensor = torch.tensor([ga, ji, pe], dtype=torch.float32)
        mean = ac_tensor.mean()
        # print(mean)
        norm_diff = (ac_tensor - mean).abs()
        sharpness = 4
        score = (1/norm_diff) ** sharpness
        # score = (1/ac_tensor) ** sharpness
        weights_tensor = score / score.sum()
        weights = {
            "gauss": weights_tensor[0].item(),
            "jigsaw": weights_tensor[1].item(),
            "perlin": weights_tensor[2].item(),
        }
        # print(weights)
        # 找到最大权重的索引
        max_idx = torch.argmax(weights_tensor).item()
        # 对应先验名字
        prior_names = ["gauss", "jigsaw", "perlin"]
        max_name = prior_names[max_idx]

        # 计数加一
        max_counts[max_name] += 1

        print(max_counts)
        # ===== 1️⃣ 原始 loss 用于权重计算 =====
        model.zero_grad()
        if args.re_weight:
            gauss_loss = l2_layer_loss_weight(model, gauss_semantic_delta, gauss_semantic_priors_kd, args1, num_copies,
                                              device)
            jigsaw_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta, jigsaw_semantic_priors_kd, args2,
                                               num_copies, device)
            perlin_loss = l2_layer_loss_weight(model, perlin_semantic_delta, perlin_semantic_priors_kd, args3,
                                               num_copies, device)
        else:
            gauss_loss = l2_layer_loss(model, gauss_semantic_delta, args1, device)
            jigsaw_loss = l2_layer_loss(model, jigsaw_semantic_delta, args2, device)
            perlin_loss = l2_layer_loss(model, perlin_semantic_delta, args3, device)

        loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]

        # grad1 = torch.autograd.grad(loss, delta, retain_graph=True)[0]
        # step_size = 0.0001
        # delta_new = delta + step_size * grad1.sign()
        # # delta_new = torch.clamp(delta_new, xi_min, xi_max)
        #
        # # ===== 3️⃣ 生成 semantic_delta_new =====
        # gauss_semantic_delta_new = gauss_semantic_priors + delta_new.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
        # jigsaw_semantic_delta_new = jigsaw_semantic_priors + delta_new.repeat(num_copies * jigsaw_batch.size(0), 1, 1,
        #                                                                       1)
        # perlin_semantic_delta_new= perlin_semantic_priors + delta_new.repeat(num_copies * perlin_batch.size(0), 1, 1,1)
        # apply_input_transform(gauss_semantic_delta_new, args1, gauss_batch, generator_prob_gauss,
        #                       generator_rotate_gauss, generator_scale_gauss, generator_shuffle_gauss)
        # apply_input_transform(jigsaw_semantic_delta_new, args2, jigsaw_batch, generator_prob_jigsaw,
        #                       generator_rotate_jigsaw, generator_scale_jigsaw, generator_shuffle_jigsaw)
        # apply_input_transform(perlin_semantic_delta_new, args3, perlin_batch, generator_prob_perlin,
        #                       generator_rotate_perlin, generator_scale_perlin, generator_shuffle_perlin)
        #
        # # ===== 4️⃣ 模型前向计算 logits =====
        # gauss_logits_new = model(gauss_semantic_delta_new)
        # jigsaw_logits_new = model(jigsaw_semantic_delta_new)
        # perlin_logits_new = model(perlin_semantic_delta_new)
        #
        # # ===== 5️⃣ 计算 KD loss 并生成动态权重 =====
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
        #
        #
        # # ===== 6️⃣ 计算 loss_new =====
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
        # # scores = torch.stack(losses)  # tensor 保留梯度
        # #
        # # # softmax 权重（loss 越大，权重越大）
        # T = 1  # 温度参数，可调节“尖锐度”，T 越小越偏向最大值
        # # weights = torch.softmax(scores / T, dim=0)  # 仍在计算图内
        # print("weights =", weights)
        # with torch.no_grad():
        #     scores = torch.stack([loss.detach(), loss_new.detach()])
        #     weights = torch.softmax(scores / T, dim=0)
        #
        # # 用加权组合做反向传播
        # loss_total = weights[0] * losses[0] + weights[1] * losses[1]
        # # 计算两个 loss 值
        # losses = [loss, loss_new]
        # loss_values = [l.item() for l in losses]
        # print("losses =", loss_values)
        #
        # # 选出更大的那个 loss
        # max_idx = int(np.argmax(loss_values))
        # loss_total = losses[max_idx]  # 保留 tensor
        # if max_idx == 1:
        #     count_new += 1
        # else:
        #     count_old += 1
        # print("count_old =", count_old, "count_new =", count_new)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        #
        # print(f"Selected loss index: {max_idx}, value: {loss_values[max_idx]:.6f}")

        with torch.no_grad():
            # ===== 1. 基础裁剪 =====
            delta.clamp_(xi_min, xi_max)
            #
            # # ===== 2. 扰动回退项（沿梯度方向轻微回调）=====
            # if delta.grad is not None:
            #     rollback = delta.grad / (delta.grad.norm() + 1e-8)
            #     delta.sub_(rollback * 0.05)  # ← 回退强度(0.05 可调)
            #     delta.clamp_(xi_min, xi_max)  # 回退后再裁剪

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
    # plot_activation_diff_trends(activation_diff_history)
    # plot_activation_diff_stacked_bar(activation_diff_history)
    # with open("results/max_counts.json", "w") as f:
    #     json.dump(max_counts, f, indent=4, ensure_ascii=False)
    # plot_final_class_distribution(class_distribution_history,iter_num,save_dir="results/semantic_class")
    # plot_final_class_distribution(prior_class_distribution_history, iter_num,save_dir='results/prior_class')
    return best_uap
