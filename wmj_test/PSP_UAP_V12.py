import copy

import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss import *

debug = False


# 首先生成三种类型的人工合成图像，然后根据其原本图像及其加上上一轮扰动后的对抗样本相比输入模型后的激活值的差异，选取差异小的合成图像作为这一轮的batch来优化扰动。

def psp_uap(model, args, device, prior=False ):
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
    num_copise = args.num_copies

    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0

    xi_min = -args.epsilon
    xi_max = args.epsilon
    iter_num = 0
    max_angle = args.angle

    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        # 初始化，避免 random_batch 未定义报错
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
            if prior == 'hybrid':
                # 获取三个先验
                args1 = copy.deepcopy(args)
                args2 = copy.deepcopy(args)
                args3 = copy.deepcopy(args)

                # 设置并获取高斯先验
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)

                # 确保 gauss_batch 和 delta 都在同一个设备上
                if gauss_batch is not None:
                    gauss_batch = gauss_batch.to(device)  # 移动 gauss_batch 到目标设备
                    print("Gauss batch generated successfully.")
                else:
                    print("Gauss batch is None.")

                # 设置并获取拼图先验
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                if args2.surrogate_model == 'resnet152':
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                elif args2.surrogate_model in ['googlenet', 'inception_v3']:
                    args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                # 确保 jigsaw_batch 生成成功
                if jigsaw_batch is not None:
                    jigsaw_batch = jigsaw_batch.to(device)  # 移动 jigsaw_batch 到目标设备
                    print("Jigsaw batch generated successfully.")
                else:
                    print("Jigsaw batch is None.")

                # 设置并获取 Perlin 噪声先验
                args3 = curriculum_strategy_perlin(iter_num, args3)
                perlin_batch = get_perlin_prior(args=args3)

                # 确保 perlin_batch 生成成功
                if perlin_batch is not None:
                    perlin_batch = perlin_batch.to(device)  # 移动 perlin_batch 到目标设备
                    print("Perlin batch generated successfully.")
                else:
                    print("Perlin batch is None.")

                if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
                    # 将先验图像转到 device（不加扰动）
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    perlin_prior = perlin_batch.detach().to(device)


                    # 一张一张加扰动，构造 semantic 图像
                    gauss_semantic_list = []
                    jigsaw_semantic_list = []
                    perlin_semantic_list = []

                    for i in range(gauss_batch.size(0)):
                        gauss_semantic_list.append((delta.squeeze(0) + gauss_batch[i]).detach())
                    for i in range(jigsaw_batch.size(0)):
                        jigsaw_semantic_list.append((delta.squeeze(0) + jigsaw_batch[i]).detach())
                    for i in range(perlin_batch.size(0)):
                        perlin_semantic_list.append((delta.squeeze(0) + perlin_batch[i]).detach())

                    # 合并为完整 batch
                    gauss_semantic = torch.stack(gauss_semantic_list, dim=0).to(device)
                    jigsaw_semantic = torch.stack(jigsaw_semantic_list, dim=0).to(device)
                    perlin_semantic = torch.stack(perlin_semantic_list, dim=0).to(device)
                    def compute_activation_differences(model, prior, semantic):
                        """
                        计算两个输入在所有卷积层上的激活差异总和
                        参数:
                            model: 模型实例
                            prior: 先验输入张量
                            semantic: 语义输入张量
                        返回:
                            各层激活差异的总和
                        """
                        features = {}
                        model.eval()  # 确保模型处于评估模式

                        # 获取所有卷积层
                        conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]

                        # 注册钩子函数
                        def activation_hook(name):
                            def hook(module, input, output):
                                features[name] = output.detach()

                            return hook

                        hooks = []
                        for i, layer in enumerate(conv_layers):
                            hook = layer.register_forward_hook(activation_hook(f'conv_{i}'))
                            hooks.append(hook)

                        try:
                            # 前向传播先验图像
                            with torch.no_grad():
                                _ = model(prior)
                                prior_activations = {k: v.clone() for k, v in features.items()}
                                features.clear()  # 清空以避免数据混淆

                            # 前向传播语义图像
                            with torch.no_grad():
                                _ = model(semantic)
                                semantic_activations = {k: v.clone() for k, v in features.items()}
                                features.clear()  # 清空以释放内存

                            # 计算各层差异总和
                            total_diff = 0.0
                            for name in prior_activations:
                                diff = (prior_activations[name] - semantic_activations[name]).pow(2).sum()
                                total_diff += diff

                            return total_diff

                        finally:
                            # 清理钩子以避免内存泄漏
                            for hook in hooks:
                                hook.remove()
                    # 注册多个层的 hook
                    # 计算每个先验的总激活差异
                    ac_gauss = compute_activation_differences(model, gauss_prior, gauss_semantic)
                    ac_jigsaw = compute_activation_differences(model, jigsaw_prior, jigsaw_semantic)
                    ac_perlin = compute_activation_differences(model, perlin_prior, perlin_semantic)

                    # 选择最大差异对应的 batch
                    if ac_gauss < ac_jigsaw and ac_gauss < ac_perlin:
                        random_batch = gauss_batch
                        args.prior_batch = random_batch.size(0)
                        countgauss += random_batch.size(0) * num_copise
                        print("Selected Gauss batch based on total activation difference.")
                    elif ac_jigsaw < ac_gauss and ac_jigsaw < ac_perlin:
                        random_batch = jigsaw_batch
                        args.prior_batch = random_batch.size(0)
                        countjigsaw += random_batch.size(0) * num_copise
                        print("Selected Jigsaw batch based on total activation difference.")
                    else:
                        random_batch = perlin_batch
                        args.prior_batch = random_batch.size(0)
                        countperlin += random_batch.size(0) * num_copise
                        print("Selected Perlin batch based on total activation difference.")
                elif gauss_batch is not None:
                    random_batch = gauss_batch
                    args.prior_batch = random_batch.size(0)
                    countgauss += random_batch.size(0) * num_copise
                    print("Only Gauss batch available.")
                elif jigsaw_batch is not None:
                    random_batch = jigsaw_batch
                    args.prior_batch = random_batch.size(0)
                    countjigsaw += random_batch.size(0) * num_copise
                    print("Only Jigsaw batch available.")
                elif perlin_batch is not None:
                    random_batch = perlin_batch
                    args.prior_batch = random_batch.size(0)
                    countperlin += random_batch.size(0) * num_copise
                    print("Only Perlin batch available.")
                else:
                    random_batch = None
                    print("No valid batch available.")

            # if prior == 'hybrid':
            #     # 获取两个先验
            #     args1 = copy.deepcopy(args)
            #     args2 = copy.deepcopy(args)
            #     args1 = curriculum_strategy_gauss(iter_num, args1)
            #     gauss_batch = get_gauss_prior(args=args1)
            #
            #     # 确保 gauss_batch 和 delta 都在同一个设备上
            #     if gauss_batch is not None:
            #         gauss_batch = gauss_batch.to(device)  # 移动 gauss_batch 到目标设备
            #         print("Gauss batch generated successfully.")
            #     else:
            #         print("Gauss batch is None.")
            #
            #     if args2.surrogate_model == 'resnet152':
            #         args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
            #     elif args2.surrogate_model in ['googlenet', 'inception_v3']:
            #         args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
            #     args2 = curriculum_strategy_jigsaw(iter_num, args2)
            #     jigsaw_batch = get_jigsaw(delta, args2, filter=True)
            #
            #     # 确保 jigsaw_batch 生成成功
            #     if jigsaw_batch is not None:
            #         jigsaw_batch = jigsaw_batch.to(device)  # 移动 jigsaw_batch 到目标设备
            #         print("Jigsaw batch generated successfully.")
            #     else:
            #         print("Jigsaw batch is None.")
            #
            #     if gauss_batch is not None and jigsaw_batch is not None:
            #         # 构建两个先验图像，并确保它们在相同的设备上
            #
            #         gauss_prior = gauss_batch.detach().to(device)
            #         jigsaw_prior = jigsaw_batch.detach().to(device)
            #         gauss_semantic = (delta + gauss_batch).detach().to(device)
            #         jigsaw_semantic = (delta + jigsaw_batch).detach().to(device)
            #
            #         # 计算 logits 值
            #         with torch.no_grad():
            #             logits_gauss_prior = model(gauss_prior)
            #             logits_gauss_semantic = model(gauss_semantic)
            #             logits_jigsaw_prior = model(jigsaw_prior)
            #             logits_jigsaw_semantic = model(jigsaw_semantic)
            #         # 高斯加高斯,拼图加拼图
            #
            #         # KL散度计算函数
            #         def compute_kl_div(p_logits, q_logits):
            #             p = F.log_softmax(p_logits / T, dim=-1)
            #             q = F.softmax(q_logits / T, dim=-1)
            #             return F.kl_div(p, q, reduction='batchmean') * (T ** 2)
            #
            #         # 温度参数
            #         T = 1.0
            #
            #         # 计算KL散度
            #         kl_gauss = compute_kl_div(logits_gauss_prior, logits_gauss_semantic)
            #         kl_jigsaw = compute_kl_div(logits_jigsaw_prior, logits_jigsaw_semantic)
            #
            #         print(f"KL Gauss: {kl_gauss.item()}, KL Jigsaw: {kl_jigsaw.item()}")
            #         # 比较KL散度，谁大选谁
            #         if kl_gauss > kl_jigsaw:
            #             random_batch = gauss_batch
            #             countgauss += 1
            #             print("Selected Gauss batch based on KL.")
            #         else:
            #             random_batch = jigsaw_batch
            #             countjigsaw += 1
            #             print("Selected Jigsaw batch based on KL.")
            #     elif gauss_batch is not None:
            #         random_batch = gauss_batch
            #         countgauss += 1
            #         print("Only Gauss batch available.")
            #     elif jigsaw_batch is not None:
            #         random_batch = jigsaw_batch
            #         countjigsaw += 1
            #         print("Only Jigsaw batch available.")
            #     else:
            #         random_batch = None
            #         print("No valid batch available.")

        # 构造 final prior
        if random_batch is not None:
            example_prior = delta + random_batch.to(device)
        else:
            example_prior = delta
        semantic_priors = example_prior.repeat(num_copise, 1, 1, 1).to(device)
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(semantic_priors[j].unsqueeze(0),
                                                        prior=random_batch,
                                                        scale_crop=(0.08, 1),
                                                        ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)
        delta_repeat = delta.repeat(num_copise * args.prior_batch, 1, 1, 1)
        semantic_delta = semantic_priors.detach() + delta_repeat
        semantic_priors_kd = semantic_priors.clone().detach()
        if args.input_transform:
            for j in range(semantic_delta.size(0)):
                prob = torch.rand(1)
                if prob.item() < 1 / 3:
                    semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior(semantic_delta[j],
                                                                                 semantic_priors_kd[j], args,
                                                                                 random_batch, device=device)

                elif 1 / 3 <= prob.item() < 2 / 3:
                    semantic_delta[j], semantic_priors_kd[j] = scaling_transform(semantic_delta[j],
                                                                                 semantic_priors_kd[j], args,
                                                                                 device=device)

                else:
                    semantic_delta[j], semantic_priors_kd[j] = shuffle_only(semantic_delta[j], semantic_priors_kd[j],
                                                                            num_block=args.shuffle_block)

        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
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
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} 柏林图像：{countperlin}")
            print("\nGetting latest fooling rate...")

            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta
            else:
                iter_since_last_best += 1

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
