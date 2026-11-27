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
    # activation_diff_history = {
    #     "gauss1": [],
    #     "gauss2": [],
    #     "gauss3": []
    # }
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
                if args.surrogate_model == 'resnet152':
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                elif args.surrogate_model in ['googlenet', 'inception_v3']:
                    args = curriculum_strategy_jigsaw_googlenet(iter_num, args)
                else:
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
                gauss1_batch = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                args2 = curriculum_strategy_gauss(iter_num, args2)
                gauss2_batch = get_gauss_prior(args=args2)

                # 设置并获取 Perlin 噪声先验
                args2 = curriculum_strategy_gauss(iter_num, args3)
                gauss3_batch = get_gauss_prior(args=args3)


                if gauss1_batch is not None and gauss2_batch is not None and gauss3_batch is not None:
                    # 将先验图像转到 device（不加扰动）
                    # 将所有先验图像转移到指定设备
                    gauss1_prior = gauss1_batch.detach().to(device)
                    gauss2_prior = gauss2_batch.detach().to(device)
                    gauss3_prior = gauss3_batch.detach().to(device)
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
                    # ================== 阶段一：Gauss1 激活差异 ==================
                    gauss1_semantic = gauss1_prior + delta
                    gauss1_semantic_priors = gauss1_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(gauss1_semantic_priors.size(0)):
                        gauss1_semantic_priors[j] = random_crop_and_resize(
                            gauss1_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss1_semantic_delta = gauss1_semantic_priors.detach() + delta.repeat(
                        num_copies * gauss1_batch.size(0), 1, 1, 1)
                    gauss1_semantic_priors_kd = gauss1_semantic_priors.detach()

                    gauss1_semantic_delta,gauss1_semantic_priors_kd = apply_input_transform(gauss1_semantic_delta, gauss1_semantic_priors_kd, args1, gauss1_batch,
                                          )
                    # 计算 Gauss 差异
                    ac_gauss1 = kd_loss(gauss1_semantic_delta, gauss1_semantic_priors_kd,T=args1.temper)
                    # ========================================================

                    # ================== 阶段一：Gauss2 激活差异 ==================
                    gauss2_semantic = gauss2_prior + delta
                    gauss2_semantic_priors = gauss2_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(gauss2_semantic_priors.size(0)):
                        gauss2_semantic_priors[j] = random_crop_and_resize(
                            gauss2_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss2_semantic_delta = gauss2_semantic_priors.detach() + delta.repeat(
                        num_copies * gauss2_batch.size(0), 1, 1, 1)
                    gauss2_semantic_priors_kd = gauss1_semantic_priors.detach()

                    gauss2_semantic_delta, gauss2_semantic_priors_kd = apply_input_transform(gauss2_semantic_delta,
                                                                                             gauss2_semantic_priors_kd,
                                                                                             args2, gauss2_batch,
                                                                                             )
                    # 计算 Gauss 差异
                    ac_gauss2 = kd_loss(gauss2_semantic_delta, gauss2_semantic_priors_kd, T=args2.temper)
                    # ========================================================

                    # ================== 阶段一：Gauss3 激活差异 ==================
                    gauss3_semantic = gauss3_prior + delta
                    gauss3_semantic_priors = gauss3_semantic.repeat(num_copies, 1, 1, 1).to(device)

                    for j in range(gauss3_semantic_priors.size(0)):
                        gauss3_semantic_priors[j] = random_crop_and_resize(
                            gauss3_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss3_semantic_delta = gauss3_semantic_priors.detach() + delta.repeat(
                        num_copies * gauss2_batch.size(0), 1, 1, 1)
                    gauss3_semantic_priors_kd = gauss3_semantic_priors.detach()

                    gauss3_semantic_delta, gauss3_semantic_priors_kd = apply_input_transform(gauss3_semantic_delta,
                                                                                             gauss3_semantic_priors_kd,
                                                                                             args3, gauss3_batch,
                                                                                             )
                    # 计算 Gauss 差异
                    ac_gauss3 = kd_loss(gauss3_semantic_delta, gauss3_semantic_priors_kd, T=args3.temper)
                    # === 初始化变量 ===
                    def safe_item(x):
                        if isinstance(x, torch.Tensor):
                            return x.mean().item()  # 聚合成标量后取 item
                        return float(x)
                    # # 记录激活差
                    # activation_diff_history["gauss1"].append(safe_item(ac_gauss1))
                    # activation_diff_history["gauss2"].append(safe_item(ac_gauss2))
                    # activation_diff_history["gauss3"].append(safe_item(ac_gauss3))

                    # 计算 scalar 权重（反比 sqrt）
                    ga1 = safe_item(ac_gauss1)
                    ga2 = safe_item(ac_gauss2)
                    ga3 = safe_item(ac_gauss3)

                    inv = {"gauss1": (1 / (ga1+1e-6)) ** 0.5,
                           "gauss2": (1 / (ga2+1e-6)) ** 0.5,
                           "gauss3": (1 / (ga3+1e-6)) ** 0.5}

                    total = inv["gauss1"] + inv["gauss2"] + inv["gauss3"]
                    weights = {k: v / total for k, v in inv.items()}  # 归一化

        model.zero_grad()
        if args.re_weight != True:
            gauss1_loss = l2_layer_loss(model, gauss1_semantic_delta, args1, device)
            gauss2_loss = l2_layer_loss(model, gauss2_semantic_delta, args2, device)
            gauss3_loss = l2_layer_loss(model, gauss3_semantic_delta, args3, device)
            loss = gauss1_loss * weights["gauss1"] + gauss2_loss * weights["gauss2"] + gauss3_loss * weights["gauss3"]
        else:
            gauss1_loss = l2_layer_loss_weight_curriculum(model, gauss1_semantic_delta, gauss1_semantic_priors_kd, args1, num_copies, device,i)
            gauss2_loss = l2_layer_loss_weight_curriculum(model, gauss2_semantic_delta, gauss2_semantic_priors_kd, args2, num_copies, device,i)
            gauss3_loss = l2_layer_loss_weight_curriculum(model, gauss3_semantic_delta, gauss3_semantic_priors_kd, args3, num_copies, device,i)
            loss = gauss1_loss * weights["gauss1"] + gauss2_loss * weights["gauss2"] + gauss3_loss * weights["gauss3"]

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
    # plot_activation_diff_trends(activation_diff_history)
    # plot_activation_diff_stacked_bar(activation_diff_history)
    return best_uap

