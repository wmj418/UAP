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
import torch.nn.functional as F
import matplotlib.pyplot as plt
# 首先生成三种类型的人工合成图像，然后根据其原本的伪样本图像及其加上上一轮扰动后的对抗样本相比输入模型后的激活值的差异,(差异等于该类型总的激活值/样本数量)，选取差异小的合成图像作为这一轮的batch来优化扰动。
# 考虑加入激活值变换趋势来衡量这一轮的delta与上一轮delta对图像的影响，因为人工图像的生成好坏与最后的扰动有关，选取能够使激活值变大的扰动作为下一轮的delta。
# 初始用大的batch后期用小batch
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
    # 获取三个先验
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)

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

                    def compute_activation_differences(model, prior, semantic, args=None):
                        """
                        计算两个输入在所有卷积层上的归一化激活差异总和，减少内存占用，支持大批量分批计算。

                        参数：
                            model (nn.Module): 待分析的神经网络模型
                            prior (Tensor): 先验输入，大批量 [N, C, H, W]
                            semantic (Tensor): 语义输入，大批量 [N, C, H, W]
                            args (object): 可选参数对象，包含：
                                - p_active (bool): 是否启用层截断
                                - p_rate (float): 截断比例 (0~1)
                            batch_size (int): 每次推理的小批量大小

                        返回：
                            total_diff (Tensor): 所选层的归一化激活差异之和
                        """
                        model.eval()
                        device = next(model.parameters()).device
                        prior = prior.to(device)
                        semantic = semantic.to(device)

                        conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]

                        activations = [[] for _ in conv_layers]

                        def get_hook_fn(idx):
                            def hook(module, input, output):
                                activations[idx].append(output.detach().cpu())

                            return hook

                        hooks = [layer.register_forward_hook(get_hook_fn(i)) for i, layer in enumerate(conv_layers)]

                        with torch.no_grad():
                            _ = model(prior)
                            prior_acts = [torch.cat(acts, dim=0) for acts in activations]

                            activations = [[] for _ in conv_layers]  # 重置

                            _ = model(semantic)
                            semantic_acts = [torch.cat(acts, dim=0) for acts in activations]

                        for h in hooks:
                            h.remove()

                        total_layer_diffs = []
                        for p_feat, s_feat in zip(prior_acts, semantic_acts):
                            diff = torch.abs(p_feat - s_feat)
                            total_layer_diffs.append(diff.sum().item())

                        total_layer_diffs = torch.tensor(total_layer_diffs)

                        if args and args.p_active:
                            # print("截断开启")
                            rate = args.p_rate
                            num_keep = max(1, int(len(total_layer_diffs) * rate)) if rate > 0 else 0
                            total_layer_diffs = total_layer_diffs[:num_keep]

                        total_diff = torch.log(torch.sum(total_layer_diffs) + 1e-9)

                        return total_diff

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
                    gauss_semantic_priors_kd = gauss_semantic_priors.detach()

                    apply_input_transform(gauss_semantic_delta, gauss_semantic_priors_kd, args1, random_batch,
                                          )

                    # 计算 Gauss 差异
                    ac_gauss = (compute_activation_differences(model, gauss_semantic_delta,
                                                              gauss_semantic_priors_kd,args1) / gauss_batch.size(0)).detach().cpu()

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
                    jigsaw_semantic_priors_kd = jigsaw_semantic_priors.detach()

                    apply_input_transform(jigsaw_semantic_delta,  jigsaw_semantic_priors_kd, args2, random_batch,
                                          )

                    # 计算 Jigsaw 差异
                    ac_jigsaw = (compute_activation_differences(model, jigsaw_semantic_delta,
                                                               jigsaw_semantic_priors_kd,args2) / jigsaw_batch.size(0)).detach().cpu()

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
                    perlin_semantic_priors_kd = perlin_semantic_priors.detach()

                    apply_input_transform(perlin_semantic_delta, perlin_semantic_priors_kd, args3, random_batch,
                                          )

                    # 计算 Perlin 差异
                    ac_perlin = (compute_activation_differences(model, perlin_semantic_delta,
                                                               perlin_semantic_priors_kd,args3) / perlin_batch.size(0)).detach().cpu()


                    # === 初始化变量 ===
                    ac_diffs = {
                        "gauss": ac_gauss.item() if isinstance(ac_gauss, torch.Tensor) else ac_gauss,
                        "jigsaw": ac_jigsaw.item() if isinstance(ac_jigsaw, torch.Tensor) else ac_jigsaw,
                        "perlin": ac_perlin.item() if isinstance(ac_perlin, torch.Tensor) else ac_perlin,
                    }
                    #
                    # print("Activation differences:", ac_diffs)
                    # 将激活差异转为 tensor
                    ac_tensor = torch.tensor([
                        ac_diffs["gauss"],
                        ac_diffs["jigsaw"],
                        ac_diffs["perlin"]
                    ], dtype=torch.float32)
                    random_batch = gauss_batch
                    args.prior_batch = random_batch.size(0)
                    # 使用 softmax(-x) 来获得激活差异小的较大权重
                    weights = F.softmax(-ac_tensor, dim=0)  # 权重总和为 1
                    weight_gauss, weight_jigsaw, weight_perlin = weights[0], weights[1], weights[2]

                    # print(
                    #     f"Loss Weights => Gauss: {weight_gauss:.4f}, Jigsaw: {weight_jigsaw:.4f}, Perlin: {weight_perlin:.4f}")

                    model.zero_grad()
                    if args.re_weight != True:
                        gauss_loss = l2_layer_loss(model, gauss_semantic_delta, args, device)
                        jigsaw_loss = l2_layer_loss(model, jigsaw_semantic_delta, args, device)
                        perlin_loss = l2_layer_loss(model, perlin_semantic_delta, args, device)
                        # 使用 softmax 权重融合
                        loss = (
                                weight_gauss * gauss_loss +
                                weight_jigsaw * jigsaw_loss +
                                weight_perlin * perlin_loss
                        )
                    else:
                        gauss_loss = l2_layer_loss_weight(model, gauss_semantic_delta, gauss_semantic_priors_kd, args, num_copise, device)
                        jigsaw_loss = l2_layer_loss_weight(model, jigsaw_semantic_delta, jigsaw_semantic_priors_kd, args, num_copise, device)
                        perlin_loss = l2_layer_loss_weight(model, perlin_semantic_delta, perlin_semantic_priors_kd, args, num_copise, device)
                        # 使用 softmax 权重融合
                        loss = (
                                weight_gauss * gauss_loss +
                                weight_jigsaw * jigsaw_loss +
                                weight_perlin * perlin_loss
                        )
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

    return best_uap

