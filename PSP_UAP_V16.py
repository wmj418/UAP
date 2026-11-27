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
# 首先生成三种类型的人工合成图像，然后根据其原本的伪样本图像及其加上上一轮扰动后的对抗样本相比输入模型后的激活值的差异,(差异等于该类型总的激活值/样本数量)，选取差异小的合成图像作为这一轮的batch来优化扰动。
# 考虑加入激活值变换趋势来衡量这一轮的delta与上一轮delta对图像的影响，因为人工图像的生成好坏与最后的扰动有关，选取能够使激活值变大的扰动作为下一轮的delta。
# 目前这是效果最好的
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

    # 记录上一次激活差异
    previous_ac_diffs = {"gauss": None, "jigsaw": None, "perlin": None}
    # 冷却计数器（若不为 0 表示该类型正在冷却中）
    cooldown_counters = {
        "gauss": 0,
        "jigsaw": 0,
        "perlin": 0
    }

    # 连续激活值下降计数器（用于判断是否触发冷却）
    consecutive_use_counts = {
        "gauss": 0,
        "jigsaw": 0,
        "perlin": 0
    }
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    previous_selected_prior = None
    selected_streak_counts = {"gauss": 0, "jigsaw": 0, "perlin": 0}
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    # 移动模型到目标设备
    model = model.to(device)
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
            elif prior == 'perlin':
                args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
                countperlin += 1
            if prior == 'hybrid':
                # 设置并获取高斯先验
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                if args2.surrogate_model == 'resnet152':
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                elif args2.surrogate_model in ['googlenet', 'inception_v3']:
                    args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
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

                    def compute_activation_differences(model, prior, semantic, args=None, batch_size=10):
                        """
                        比较 prior 与 semantic 在所有卷积层的激活差异之和，支持分批计算，降低内存消耗。
                        """
                        model.eval()
                        device = next(model.parameters()).device
                        prior = prior.to(device).float()
                        semantic = semantic.to(device).float()

                        # 提取模型中的所有卷积层
                        conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
                        activations = [None] * len(conv_layers)

                        def get_hook_fn(idx):
                            def hook(module, input, output):
                                activations[idx] = output.detach()

                            return hook

                        hooks = [layer.register_forward_hook(get_hook_fn(i)) for i, layer in enumerate(conv_layers)]

                        def run_forward(input_tensor):
                            """
                            对大输入 tensor 进行分批前向传播，记录每一层的激活
                            """
                            nonlocal activations
                            all_activations = []
                            for i in range(0, input_tensor.size(0), batch_size):
                                batch = input_tensor[i:i + batch_size]
                                activations = [None] * len(conv_layers)
                                with torch.no_grad():
                                    _ = model(batch)
                                all_activations.append([a.clone() for a in activations])
                            # 拼接所有 batch 的激活 [N, ...]
                            merged_activations = []
                            for layer_idx in range(len(conv_layers)):
                                merged = torch.cat([batch[layer_idx] for batch in all_activations], dim=0)
                                merged_activations.append(merged)
                            return merged_activations

                        prior_acts = run_forward(prior)
                        semantic_acts = run_forward(semantic)

                        for h in hooks:
                            h.remove()

                        # 计算每层激活差
                        total_layer_diffs = []
                        for p_feat, s_feat in zip(prior_acts, semantic_acts):
                            if p_feat is None or s_feat is None:
                                continue
                            # diff = (p_feat - s_feat).pow(2).mean()
                            diff = torch.abs(p_feat - s_feat).mean()
                            total_layer_diffs.append(diff)

                        total_layer_diffs = torch.stack(total_layer_diffs)

                        # 可选截断
                        if args and args.p_active:
                            print("截断开启")
                            rate = args.p_rate
                            num_keep = max(1, int(len(total_layer_diffs) * rate)) if rate > 0 else 0
                            total_layer_diffs = total_layer_diffs[:num_keep]

                        total_diff = torch.log(total_layer_diffs.sum() + 1e-9)

                        return total_diff

                    def apply_input_transform(semantic_delta, semantic_priors_kd, args, random_batch,
                                              ):
                        for j in range(semantic_delta.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                # 执行旋转填充操作
                                semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior(
                                    semantic_delta[j], semantic_priors_kd[j], args, random_batch, device)
                            elif 1 / 3 <= prob.item() < 2 / 3:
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
                    gauss_semantic_priors = gauss_semantic.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(gauss_semantic_priors.size(0)):
                        gauss_semantic_priors[j] = random_crop_and_resize(
                            gauss_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss_semantic_delta = gauss_semantic_priors.detach() + delta.repeat(
                        num_copise * gauss_batch.size(0), 1, 1, 1)
                    gauss_semantic_priors_kd = gauss_semantic_priors.clone().detach()

                    apply_input_transform(gauss_semantic_delta, gauss_semantic_priors_kd, args1, random_batch,
                                          )

                    # 计算 Gauss 差异
                    ac_gauss = (compute_activation_differences(model, gauss_semantic_delta,
                                                              gauss_semantic_priors_kd,args1) / gauss_batch.size(0)).detach().cpu()

                    # 删除 Gauss 相关张量以释放资源
                    del gauss_semantic_delta, gauss_semantic_priors_kd
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    # ========================================================

                    # ================== 阶段二：Jigsaw 激活差异 ==================
                    jigsaw_semantic = jigsaw_prior + delta
                    jigsaw_semantic_priors = jigsaw_semantic.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(jigsaw_semantic_priors.size(0)):
                        jigsaw_semantic_priors[j] = random_crop_and_resize(
                            jigsaw_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    jigsaw_semantic_delta = jigsaw_semantic_priors.detach() + delta.repeat(
                        num_copise * jigsaw_batch.size(0), 1, 1, 1)
                    jigsaw_semantic_priors_kd = jigsaw_semantic_priors.clone().detach()

                    apply_input_transform(jigsaw_semantic_delta,  jigsaw_semantic_priors_kd, args2, random_batch,
                                          )

                    # 计算 Jigsaw 差异
                    ac_jigsaw = (compute_activation_differences(model, jigsaw_semantic_delta,
                                                               jigsaw_semantic_priors_kd,args2) / jigsaw_batch.size(0)).detach().cpu()

                    # 删除 Jigsaw 相关张量
                    del jigsaw_semantic_delta, jigsaw_semantic_priors_kd
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    # ========================================================

                    # ================== 阶段三：Perlin 激活差异 ==================
                    perlin_semantic = perlin_prior + delta
                    perlin_semantic_priors = perlin_semantic.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(perlin_semantic_priors.size(0)):
                        perlin_semantic_priors[j] = random_crop_and_resize(
                            perlin_semantic_priors[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    perlin_semantic_delta = perlin_semantic_priors.detach() + delta.repeat(
                        num_copise * perlin_batch.size(0), 1, 1, 1)
                    perlin_semantic_priors_kd = perlin_semantic_priors.clone().detach()

                    apply_input_transform(perlin_semantic_delta, perlin_semantic_priors_kd, args3, random_batch,
                                          )

                    # 计算 Perlin 差异
                    ac_perlin = (compute_activation_differences(model, perlin_semantic_delta,
                                                               perlin_semantic_priors_kd,args3) / perlin_batch.size(0)).detach().cpu()

                    # 删除 Perlin 相关张量
                    del perlin_semantic_delta, perlin_semantic_priors_kd
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # === 初始化变量 ===
                    ac_diffs = {
                        "gauss": ac_gauss.item() if isinstance(ac_gauss, torch.Tensor) else ac_gauss,
                        "jigsaw": ac_jigsaw.item() if isinstance(ac_jigsaw, torch.Tensor) else ac_jigsaw,
                        "perlin": ac_perlin.item() if isinstance(ac_perlin, torch.Tensor) else ac_perlin,
                    }
                    print("Activation differences:", ac_diffs)
                    # 筛选当前可用（不在冷却中）的先验
                    available_priors = [k for k in ac_diffs if cooldown_counters[k] == 0]

                    # 如果所有先验都在冷却中，解除冷却（也可选择跳过这步）
                    if not available_priors:
                        for k in cooldown_counters:
                            cooldown_counters[k] = 0
                        available_priors = list(ac_diffs.keys())

                    # === 检查是否需要冷却前一个先验 ===
                    if previous_selected_prior is not None:
                        if selected_prior == previous_selected_prior:
                            selected_streak_counts[selected_prior] += 1
                        else:
                            selected_streak_counts[previous_selected_prior] = 0  # reset
                            selected_streak_counts[selected_prior] = 1

                    # === 根据激活差异选择变化最小的先验 ===
                    selected_prior = min(available_priors, key=lambda k: ac_diffs[k])

                    # 检查是否连续下降
                    if previous_ac_diffs[selected_prior] is not None:
                        if ac_diffs[selected_prior] <= previous_ac_diffs[selected_prior]:
                            consecutive_use_counts[selected_prior] += 1
                        else:
                            consecutive_use_counts[selected_prior] = 1
                    else:
                        consecutive_use_counts[selected_prior] = 1

                    # 满足两个条件：连续被选5次 且 loss 连续下降
                    if (
                            selected_streak_counts[selected_prior] >= 5 and
                            consecutive_use_counts[selected_prior] >= 5
                    ):
                        cooldown_counters[selected_prior] = 10  # 冷却10次
                        consecutive_use_counts[selected_prior] = 0
                        selected_streak_counts[selected_prior] = 0
                        print(f"[COOLDOWN-FORCED] {selected_prior} forced into cooldown for 10 iterations.")

                        # 重新选择不在冷却的先验
                        available_priors = [k for k in ac_diffs if cooldown_counters[k] == 0 and k != selected_prior]
                        if available_priors:
                            selected_prior = min(available_priors, key=lambda k: ac_diffs[k])
                        else:
                            print("[WARNING] No other priors available, using previous anyway.")

                    # 记录当前激活差
                    previous_ac_diffs[selected_prior] = ac_diffs[selected_prior]
                    previous_selected_prior = selected_prior

                    # 冷却期递减
                    for prior_key in cooldown_counters:
                        if cooldown_counters[prior_key] > 0:
                            cooldown_counters[prior_key] -= 1

                    # === 根据 selected_prior 进行扰动赋值和更新统计 ===
                    if selected_prior == "gauss":
                        random_batch = gauss_batch
                        args.prior_batch = random_batch.size(0)
                        countgauss += random_batch.size(0) * num_copise
                        print("select gauss")
                    elif selected_prior == "jigsaw":
                        random_batch = jigsaw_batch
                        args.prior_batch = random_batch.size(0)
                        countjigsaw += random_batch.size(0) * num_copise
                        print("select jigsaw")
                    else:  # perlin
                        random_batch = perlin_batch
                        args.prior_batch = random_batch.size(0)
                        countperlin += random_batch.size(0) * num_copise
                        print("select perlin")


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
        semantic_priors_kd = semantic_priors.detach()
        del example_prior
        apply_input_transform(semantic_delta, semantic_priors_kd, args, random_batch)

        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
        loss.backward()
        optimizer.step()
        # with torch.no_grad():
        #     delta.clamp_(xi_min, xi_max)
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

    return best_uap

