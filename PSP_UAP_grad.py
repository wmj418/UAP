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
import matplotlib.pyplot as plt
def copy_grad(tensor):
    if tensor.grad is None:
        return torch.zeros_like(tensor)
    return tensor.grad.detach().clone()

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
                def semantic_score_entropy(model, x, num_classes=None):
                    '''
                    计算每张输入图像的语义不确定性（熵），返回分数（越高越确定）
                    model: 神经网络模型
                    x: 输入Tensor，形状通常是[B,C,H,W]
                    num_classes: 类别数，用于归一化熵值，若无则不归一化
                    '''
                    model.eval()
                    with torch.no_grad():
                        logits = model(x)  # 输出可能是[B, C] 或 [B, C, H, W]

                        probs = torch.softmax(logits, dim=1)

                        if probs.dim() == 4:
                            # [B, C, H, W]，空间维度存在，计算空间平均熵
                            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)  # [B, H, W]
                            mean_entropy = entropy.mean(dim=[1, 2])  # 对空间维度平均，[B]
                        elif probs.dim() == 2:
                            # [B, C]，无空间维度，直接计算熵，[B]
                            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
                            mean_entropy = entropy
                        else:
                            raise ValueError(f"semantic_score_entropy: Unexpected probs shape {probs.shape}")

                        if num_classes is not None:
                            # 归一化，使熵值在0~1之间，1表示完全确定
                            semantic_scores = 1.0 - mean_entropy / np.log(num_classes)
                        else:
                            semantic_scores = 1.0 - mean_entropy

                        return semantic_scores.cpu()  # 返回CPU张量，方便后续处理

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
                    # 注册多个层的 hook
                    # 计算每个先验的总激活差异
                    # ================== 阶段一：Gauss 激活差异 ==================
                    gauss_semantic = gauss_prior + delta
                    gauss_semantic_priors = gauss_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(gauss_semantic_priors.size(0)):
                        gauss_semantic_priors[j] = random_crop_and_resize(
                            gauss_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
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
                    ac_gauss = kd_loss(gauss_semantic_delta_logits, gauss_semantic_priors_kd_logits, T=args1.temper)
                    # ========================================================

                    # ================== 阶段二：Jigsaw 激活差异 ==================
                    jigsaw_semantic = jigsaw_prior + delta
                    jigsaw_semantic_priors = jigsaw_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(jigsaw_semantic_priors.size(0)):
                        jigsaw_semantic_priors[j] = random_crop_and_resize(
                            jigsaw_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + delta.repeat(
                        num_copies * jigsaw_batch.size(0), 1, 1, 1)
                    jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()

                    jigsaw_semantic_delta, jigsaw_semantic_priors_kd = apply_input_transform(jigsaw_semantic_delta,  jigsaw_semantic_priors_kd, args2, jigsaw_batch,
                                          )
                    model.eval()
                    with torch.no_grad():
                        jigsaw_semantic_delta_logits = model(jigsaw_semantic_delta)
                        jigsaw_semantic_priors_kd_logits = model(jigsaw_semantic_priors_kd)
                    ac_jigsaw = kd_loss(jigsaw_semantic_delta_logits, jigsaw_semantic_priors_kd_logits, T=args2.temper)
                    # ========================================================

                    # ================== 阶段三：Perlin 激活差异 ==================
                    perlin_semantic = perlin_prior + delta
                    perlin_semantic_priors = perlin_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(perlin_semantic_priors.size(0)):
                        perlin_semantic_priors[j] = random_crop_and_resize(
                            perlin_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    perlin_semantic_delta = perlin_semantic_priors.detach() + delta.repeat(
                        num_copies * perlin_batch.size(0), 1, 1, 1)
                    perlin_semantic_priors_kd = perlin_semantic_priors.detach()

                    perlin_semantic_delta, perlin_semantic_priors_kd=apply_input_transform(perlin_semantic_delta, perlin_semantic_priors_kd, args3, perlin_batch,
                                          )

                    # 计算 Perlin 差异
                    model.eval()
                    with torch.no_grad():
                        perlin_semantic_delta_logits = model(perlin_semantic_delta)
                        perlin_semantic_priors_kd_logits = model(perlin_semantic_priors_kd)
                    ac_perlin = kd_loss(perlin_semantic_delta_logits, perlin_semantic_priors_kd_logits, T=args3.temper)
                    # === 初始化变量 ===
                    def safe_item(x):
                        if isinstance(x, torch.Tensor):
                            return x.mean().item()  # 聚合成标量后取 item
                        return float(x)
                    # 记录激活差
                    activation_diff_history["gauss"].append(safe_item(ac_gauss))
                    activation_diff_history["jigsaw"].append(safe_item(ac_jigsaw))
                    activation_diff_history["perlin"].append(safe_item(ac_perlin))

                    def safe_item(x):
                        if isinstance(x, torch.Tensor):
                            return x.mean().item()  # 聚合成标量后取 item
                        return float(x)

                    # 记录激活差
                    ga = safe_item(ac_gauss)
                    ji = safe_item(ac_jigsaw)
                    pe = safe_item(ac_perlin)
                    ac_tensor = torch.tensor([ga, ji, pe], dtype=torch.float32)
                    # 越小 → 越平缓，越大 → 越偏向最小者
                    mean = ac_tensor.mean()
                    epsilon = 1e-6
                    # Step 2: 差值绝对偏移越小 → 权重越大
                    # scores = (1.0 / (ac_tensor - mean).abs()) ** sharpness
                    sharpness = 4
                    # norm_diff = (ac_tensor - mean).abs()
                    norm_diff = (ac_tensor - mean).abs() / (ac_tensor.max() - ac_tensor.min() + epsilon)
                    scores = (1.0 / (norm_diff + epsilon)) ** sharpness
                    weights_tensor = scores / (scores.sum())
                    weights = {
                        "gauss": weights_tensor[0].item(),
                        "jigsaw": weights_tensor[1].item(),
                        "perlin": weights_tensor[2].item(),
                    }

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
            # loss = gauss_loss * weights["gauss"] + jigsaw_loss * weights["jigsaw"] + perlin_loss * weights["perlin"]
        # grads = []
        # for loss in [gauss_loss, jigsaw_loss, perlin_loss]:
        #     model.zero_grad()
        #     loss.backward(retain_graph=True)
        #     grads.append(copy_grad(delta))  # 提取 delta 的 grad 并 clone
        #
        # # Step 5: 正交投影合成扰动方向
        # # 将梯度单位化
        # unit_grads = [g / (g.norm() + 1e-8) for g in grads]
        #
        # # 构造加权向量（方向叠加）
        # main_grad = (
        #         unit_grads[0] +
        #         unit_grads[1] +
        #         unit_grads[2]
        # )
        #
        # #  然后用 KL 权重去决定 “总梯度幅度”
        # final_grad = main_grad * sum(w * g.norm() for w, g in zip(weights.values(), grads))
        # # final_grad = main_grad
        # # Step 6: 将 delta 的梯度手动赋值为最终方向
        # delta.grad = final_grad.clone()
        # 1. 分别获取三个 loss 对 delta 的梯度
        # 1. 梯度正交化
        grads = []
        for loss in [gauss_loss, jigsaw_loss, perlin_loss]:
            model.zero_grad()
            loss.backward(retain_graph=True)
            grads.append(copy_grad(delta))

        # Step 1: 正交化
        g0 = grads[0]
        g1 = grads[1] - torch.dot(grads[1].flatten(), g0.flatten()) / (g0.norm() ** 2 + 1e-8) * g0
        g2 = grads[2]
        g2 = g2 - torch.dot(g2.flatten(), g0.flatten()) / (g0.norm() ** 2 + 1e-8) * g0
        g2 = g2 - torch.dot(g2.flatten(), g1.flatten()) / (g1.norm() ** 2 + 1e-8) * g1

        # # Step 2: 单位化后加权
        #
        # g0 = g0 / (g0.norm() + 1e-8)
        # g1 = g1 / (g1.norm() + 1e-8)
        # g2 = g2 / (g2.norm() + 1e-8)

        final_grad = (
                g0 * weights["gauss"] +
                g1 * weights["jigsaw"] +
                g2 * weights["perlin"]
        )

        # Step 3: 使用融合梯度更新
        delta.grad = final_grad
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
    return best_uap
