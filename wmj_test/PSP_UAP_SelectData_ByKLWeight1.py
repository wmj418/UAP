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
def plot_final_class_distribution(class_distribution_history, iter_num, save_dir=None):
    """
    堆叠柱状图：Gauss / Jigsaw / Perlin
    - 按总数量排序（数量最大排上方）
    - 只显示出现过的类别
    - 横向长条
    - 数量显示在柱子最右端
    - 不显示0
    - y轴高度自适应防止标签重叠
    """

    # 所有先验的类别合集，只保留出现过的
    all_classes = set()
    for prior_name in ["gauss", "jigsaw", "perlin"]:
        counter = class_distribution_history[prior_name]
        all_classes.update(cls for cls, cnt in counter.items() if cnt > 0)
    all_classes = sorted(all_classes)

    if not all_classes:
        print(f"No classes with counts at iter {iter_num}.")
        return

    # 初始化每个先验的 counts
    gauss_counts = np.array([class_distribution_history["gauss"].get(cls, 0) for cls in all_classes])
    jigsaw_counts = np.array([class_distribution_history["jigsaw"].get(cls, 0) for cls in all_classes])
    perlin_counts = np.array([class_distribution_history["perlin"].get(cls, 0) for cls in all_classes])

    # 计算总数量
    total_counts = gauss_counts + jigsaw_counts + perlin_counts

    # 按总数量降序排序
    sorted_idx = np.argsort(-total_counts)
    all_classes = [all_classes[i] for i in sorted_idx]
    gauss_counts = gauss_counts[sorted_idx]
    jigsaw_counts = jigsaw_counts[sorted_idx]
    perlin_counts = perlin_counts[sorted_idx]
    total_counts = total_counts[sorted_idx]

    y = np.arange(len(all_classes))

    # 自适应高度
    height_per_class = 0.5
    fig_height = max(8, len(all_classes) * height_per_class)
    plt.figure(figsize=(14, fig_height))

    # 堆叠柱状图
    plt.barh(y, gauss_counts, color='#6baed6', label='Gauss')
    plt.barh(y, jigsaw_counts, left=gauss_counts, color='#fd8d3c', label='Jigsaw')
    left_sum = gauss_counts + jigsaw_counts
    plt.barh(y, perlin_counts, left=left_sum, color='#74c476', label='Perlin')

    # 美化
    plt.yticks(y, all_classes, fontsize=10)
    plt.gca().invert_yaxis()  # 翻转 y 轴，使数量最大在上方
    plt.xlabel("Sample Count", fontsize=12)
    plt.ylabel("Class ID", fontsize=12)
    plt.title(f"Class Distribution (iter={iter_num})", fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.legend(fontsize=10)

    # 显示总数量
    max_total = max(total_counts) if len(total_counts) > 0 else 1
    for i, total in enumerate(total_counts):
        if total > 0:
            plt.text(total + max_total*0.01, i, str(total), va='center', ha='left', fontsize=9, fontweight='bold', color='black')

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"class_dist_iter{iter_num}.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[Iter {iter_num}] 三个先验分布图已保存到 {save_path}")
        plt.close()
    else:
        plt.show()
# def diversify_delta_phase(delta, num_copies, phase_strength_low=0.05, phase_strength_high=0.3):
#     """
#     多样化 delta：频率分区扰动 + 副本正交化
#     delta: Tensor [C,H,W]
#     num_copies: 要生成的副本数
#     phase_strength_low: 低频相位扰动强度 (保护语义)
#     phase_strength_high: 高频相位扰动强度 (拉大差异)
#     """
#     C, H, W = delta.shape
#     diversified = []
#
#     # 预计算频率掩码（低频 vs 高频）
#     fy, fx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
#     center_y, center_x = H // 2, W // 2
#     dist = torch.sqrt((fy - center_y) ** 2 + (fx - center_x) ** 2).to(delta.device)
#
#     cutoff = 0.3 * min(H, W)  # 截止频率
#     low_mask = (dist <= cutoff).float()
#     high_mask = (dist > cutoff).float()
#
#     for _ in range(num_copies):
#         d = delta.clone()
#
#         # === FFT ===
#         fft = torch.fft.fft2(d, dim=(-2, -1))
#         mag = torch.abs(fft)
#         phase = torch.angle(fft)
#
#         # === 分区扰动 ===
#         phase_noise_low = phase_strength_low * (2 * torch.rand_like(phase) - 1) * np.pi
#         phase_noise_high = phase_strength_high * (2 * torch.rand_like(phase) - 1) * np.pi
#         phase_noise = phase_noise_low * low_mask + phase_noise_high * high_mask
#
#         fft_aug = mag * torch.exp(1j * (phase + phase_noise))
#         d = torch.real(torch.fft.ifft2(fft_aug, dim=(-2, -1)))
#
#         # === 副本正交化 ===
#         if diversified:
#             for prev in diversified:
#                 diff = (d - prev.to(delta.device)).view(-1)
#                 d_flat = d.view(-1)
#                 d_flat = d_flat - (d_flat.dot(diff) / (diff.norm() ** 2 + 1e-12)) * diff
#                 d = d_flat.view_as(d)
#
#         diversified.append(d.unsqueeze(0).detach().cpu())
#
#     return torch.cat(diversified, dim=0)  # [num_copies, C, H, W]
# def diversify_delta(model, delta, num_copies, device,
#                     phase_strength_low=0.02, phase_strength_high=0.5):
#     """
#     生成多样化 delta 副本（核心语义可不同，保持卷积层语义空间有效，副本间差异大）
#     delta: [C,H,W] 或 [1,C,H,W]
#     """
#     # 保证 delta 是 [C,H,W]
#     if delta.ndim == 4 and delta.shape[0] == 1:
#         delta = delta.squeeze(0)
#     elif delta.ndim != 3:
#         raise ValueError(f"delta must be [C,H,W], but got {delta.shape}")
#
#     C, H, W = delta.shape
#     diversified = []
#
#     # 卷积层 hook
#     feats = {}
#     handles = []
#     for name, module in model.named_modules():
#         if isinstance(module, nn.Conv2d):
#             handles.append(module.register_forward_hook(lambda m, i, o, n=name: feats.update({n: o.detach()})))
#
#     model.eval()
#
#     # 频率掩码
#     fy, fx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
#     center_y, center_x = H // 2, W // 2
#     dist = torch.sqrt((fy - center_y) ** 2 + (fx - center_x) ** 2).to(delta.device)
#     cutoff = 0.3 * min(H, W)
#     low_mask = (dist <= cutoff).float()
#     high_mask = (dist > cutoff).float()
#
#     feat_list = []
#
#     for _ in range(num_copies):
#         d = delta.clone()
#         fft = torch.fft.fft2(d, dim=(-2, -1))
#         mag, phase = torch.abs(fft), torch.angle(fft)
#         phase_noise = phase_strength_low * (2 * torch.rand_like(phase) - 1) * np.pi * low_mask + \
#                       phase_strength_high * (2 * torch.rand_like(phase) - 1) * np.pi * high_mask
#         fft_aug = mag * torch.exp(1j * (phase + phase_noise))
#         d = torch.real(torch.fft.ifft2(fft_aug, dim=(-2, -1)))
#
#         # 前向得到卷积特征
#         model(d.unsqueeze(0).to(device))
#         feat_new = torch.cat([v.flatten() for v in feats.values()]).detach()
#
#
#         feat_list.append(feat_new)
#         diversified.append(d.unsqueeze(0).to(device))
#
#     for h in handles: h.remove()
#     return torch.cat(diversified, dim=0)  # [num_copies, C, H, W]

def diversify_delta_random(delta, num_copies=4, scale_range=(0.8, 1.2),
                           device="cuda", orthogonalize=True):
    """
    对 δ 本身生成多样化副本，通过随机矩阵缩放 + 特征空间正交化

    Args:
        delta: Tensor [1,C,H,W] 当前扰动
        num_copies: 要生成的副本数
        scale_range: 随机矩阵缩放范围 (min, max)
        device: 设备
        orthogonalize: 是否进行特征空间正交化

    Return:
        Tensor [num_copies, C, H, W] 多样化 δ 副本
    """
    delta = delta.to(device)
    C, H, W = delta.shape[1:]
    deltas = []

    # 先生成随机矩阵扰动副本
    for _ in range(num_copies):
        rand_matrix = torch.empty_like(delta).uniform_(*scale_range)
        d_new = delta * rand_matrix
        deltas.append(d_new)

    deltas = torch.cat(deltas, dim=0)  # [num_copies, C, H, W]

    if orthogonalize and num_copies > 1:
        # 展平成向量 [num_copies, C*H*W]
        flat = deltas.view(num_copies, -1)

        # Gram-Schmidt 正交化
        ortho = []
        for i in range(num_copies):
            v = flat[i]
            for u in ortho:
                v = v - (v @ u) / (u @ u + 1e-8) * u
            ortho.append(v)

        flat_ortho = torch.stack(ortho, dim=0)

        # 归一化，避免数值爆炸/消失
        flat_ortho = flat_ortho / (flat_ortho.norm(dim=1, keepdim=True) + 1e-8)

        deltas = flat_ortho.view(num_copies, C, H, W)

    return deltas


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
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    # 冷却计数器（若不为 0 表示该类型正在冷却中）
    activation_diff_history = {
        "gauss": [],
        "jigsaw": [],
        "perlin": []
    }
    class_distribution_history = {
        "gauss": Counter(),
        "jigsaw": Counter(),
        "perlin": Counter()
    }
    prior_class_distribution_history = {
        "gauss": Counter(),
        "jigsaw": Counter(),
        "perlin": Counter()
    }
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
                    def apply_input_transform(semantic_delta, semantic_priors_kd, args, random_batch,
                                              ):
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
                    # gauss_semantic = gauss_prior + delta
                    # gauss_semantic_priors = gauss_semantic.repeat(num_copies, 1, 1, 1).to(device)
                    # diverse_deltas = diversify_delta(model=model,delta=delta, num_copies=num_copies * gauss_batch.size(0),device=device)
                    # deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
                    diverse_deltas = diversify_delta_random(delta=delta, num_copies=num_copies * gauss_batch.size(0), scale_range=(0.8, 1.2), device="cuda")
                    # 扩展 prior -> [num_copies, C, H, W]
                    gauss_prior_expanded = gauss_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    gauss_semantic_priors = (gauss_prior_expanded + diverse_deltas).to(device)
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

                    gauss_semantic_delta,gauss_semantic_priors_kd = apply_input_transform(gauss_semantic_delta, gauss_semantic_priors_kd, args1, gauss_batch,
                                          )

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
                    # diverse_deltas = diversify_delta(model=model,delta=delta.squeeze(0), num_copies=num_copies * jigsaw_batch.size(0),device=device)
                    diverse_deltas = diversify_delta_random(delta=delta, num_copies=num_copies * jigsaw_batch.size(0),
                                                            scale_range=(0.8, 1.2), device="cuda")
                    # deltas = delta.repeat(num_copies * jigsaw_batch.size(0), 1, 1, 1)
                    # 扩展 prior -> [num_copies, C, H, W]
                    jigsaw_prior_expanded = jigsaw_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    jigsaw_semantic_priors = (jigsaw_prior_expanded + diverse_deltas).to(device)
                    for j in range(jigsaw_semantic_priors.size(0)):
                        jigsaw_semantic_priors[j] = random_crop_and_resize(
                            jigsaw_semantic_priors[j].unsqueeze(0),
                            prior=jigsaw_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    # jigsaw_semantic_priors = crop_unique_cosine(jigsaw_semantic_priors, jigsaw_batch, model,
                    #                                            sim_threshold=0.85)
                    jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + delta.repeat(
                        num_copies * jigsaw_batch.size(0), 1, 1, 1)
                    jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()

                    jigsaw_semantic_delta, jigsaw_semantic_priors_kd = apply_input_transform(jigsaw_semantic_delta,  jigsaw_semantic_priors_kd, args2, jigsaw_batch,
                                          )
                    model.eval()
                    with torch.no_grad():
                        jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
                        jigsaw_semantic_priors_kd_logits = model(jigsaw_semantic_priors_kd)
                    ac_jigsaw = kd_loss(jigsaw_semantic_delta_logits, jigsaw_semantic_priors_kd_logits,T=args2.temper)
                    # ========================================================

                    # ================== 阶段三：Perlin 激活差异 ==================
                    # perlin_semantic = perlin_prior + delta
                    # perlin_semantic_priors = perlin_semantic.repeat(num_copies, 1, 1, 1).to(device)
                    # diverse_deltas = diversify_delta(model=model,delta=delta.squeeze(0), num_copies=num_copies * perlin_batch.size(0),device=device)
                    diverse_deltas = diversify_delta_random(delta=delta, num_copies=num_copies * perlin_batch.size(0),
                                                            scale_range=(0.8, 1.2), device="cuda")
                    # deltas = delta.repeat(num_copies * perlin_batch.size(0), 1, 1, 1)
                    # 扩展 prior -> [num_copies, C, H, W]
                    perlin_prior_expanded = perlin_prior.repeat(num_copies, 1, 1, 1)
                    # 叠加得到最终 priors
                    perlin_semantic_priors = (perlin_prior_expanded + diverse_deltas).to(device)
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

                    perlin_semantic_delta, perlin_semantic_priors_kd=apply_input_transform(perlin_semantic_delta, perlin_semantic_priors_kd, args3, perlin_batch,
                                          )

                    def get_preds_per_sample(x, model, device, batch_size=8):
                        """
                        按小批量或单样本预测，返回 numpy array
                        """
                        model.eval()
                        preds = []
                        with torch.no_grad():
                            for i in range(0, x.size(0), batch_size):
                                batch = x[i:i + batch_size].to(device)
                                logits = model(batch)
                                batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
                                preds.extend(batch_preds.tolist())
                        return np.array(preds)

                    # 累积统计
                    preds_gauss = get_preds_per_sample(gauss_semantic_priors, model, device)
                    preds_jigsaw = get_preds_per_sample(jigsaw_semantic_priors, model, device)
                    preds_perlin = get_preds_per_sample(perlin_semantic_priors, model, device)

                    class_distribution_history["gauss"].update(preds_gauss.tolist())
                    class_distribution_history["jigsaw"].update(preds_jigsaw.tolist())
                    class_distribution_history["perlin"].update(preds_perlin.tolist())

                    preds_prior_gauss = get_preds_per_sample(gauss_prior_expanded, model, device)
                    preds_prior_jigsaw = get_preds_per_sample(jigsaw_prior_expanded, model, device)
                    preds_prior_perlin = get_preds_per_sample(perlin_prior_expanded, model, device)


                    prior_class_distribution_history["gauss"].update(preds_prior_gauss.tolist())
                    prior_class_distribution_history["jigsaw"].update(preds_prior_jigsaw.tolist())
                    prior_class_distribution_history["perlin"].update(preds_prior_perlin.tolist())
                    if iter_num % 1000 == 0:
                        plot_final_class_distribution(class_distribution_history, iter_num,
                                                      save_dir='results/semantic_class')
                        plot_final_class_distribution(prior_class_distribution_history, iter_num,
                                                      save_dir='results/prior_class')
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
                    sharpness = 5
                    print(mean)
                    norm_diff = (ac_tensor - mean).abs()
                    # weights_tensor = torch.softmax((1/norm_diff).sqrt() * sharpness, dim=0)
                    # weights_tensor = torch.softmax(-norm_diff * sharpness, dim=0)
                    score = (1/norm_diff) ** sharpness
                    weights_tensor = score / score.sum()
                    weights = {
                        "gauss": weights_tensor[0].item(),
                        "jigsaw": weights_tensor[1].item(),
                        "perlin": weights_tensor[2].item(),
                    }
                    print(weights)
                    # 找到最大权重的索引
                    max_idx = torch.argmax(weights_tensor).item()
                    # 对应先验名字
                    prior_names = ["gauss", "jigsaw", "perlin"]
                    max_name = prior_names[max_idx]

                    # 计数加一
                    max_counts[max_name] += 1

                    print(max_counts)
        model.zero_grad()
        if args.re_weight != True:
            gauss_loss = l2_layer_loss(model, gauss_semantic_delta, args1, device)
            jigsaw_loss = l2_layer_loss(model, jigsaw_semantic_delta, args2, device)
            perlin_loss = l2_layer_loss(model, perlin_semantic_delta, args3, device)
            loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]
        else:
            gauss_loss = l2_layer_loss_weight(model, gauss_semantic_delta, gauss_semantic_priors_kd, args1, num_copies,
                                              device)
            jigsaw_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta, jigsaw_semantic_priors_kd, args2,
                                               num_copies, device)
            perlin_loss = l2_layer_loss_weight(model, perlin_semantic_delta, perlin_semantic_priors_kd, args3,
                                               num_copies, device)
            loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]

        loss.backward()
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

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            np.save(f'results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy', delta.cpu().detach().numpy())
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
    plot_activation_diff_trends(activation_diff_history)
    plot_activation_diff_stacked_bar(activation_diff_history)
    with open("results/max_counts.json", "w") as f:
        json.dump(max_counts, f, indent=4, ensure_ascii=False)
    plot_final_class_distribution(class_distribution_history,iter_num,save_dir="results/semantic_class")
    plot_final_class_distribution(prior_class_distribution_history, iter_num,save_dir='results/prior_class')
    return best_uap
