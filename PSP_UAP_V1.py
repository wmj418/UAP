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
    countgauss1 = 0
    countgauss2 = 0
    countgauss3 = 0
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


    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    previous_selected_prior = None
    selected_streak_counts = {"gauss": 0, "jigsaw": 0, "perlin": 0}
    # 在函数开头添加记录器
    loss_history = []
    saturation_history = []
    # 移动模型到目标设备
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        # 初始化，避免 random_batch 未定义报错
        random_batch = None

        if prior is not None:
            if prior == 'hybrid':
                # 设置并获取高斯先验
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch1 = get_gauss_prior(args=args1)
                # 设置并获取拼图先验
                args2 = curriculum_strategy_gauss(iter_num, args2)
                gauss_batch2 = get_gauss_prior(args=args2)
                args3 = curriculum_strategy_gauss(iter_num, args3)
                gauss_batch3 = get_gauss_prior(args=args3)
                if gauss_batch1 is not None and gauss_batch2 is not None and gauss_batch3 is not None:
                    # 将先验图像转到 device（不加扰动）
                    # 将所有先验图像转移到指定设备
                    gauss_prior1 = gauss_batch1.detach().to(device)
                    gauss_prior2 = gauss_batch2.detach().to(device)
                    gauss_prior3 = gauss_batch3.detach().to(device)

                    def compute_activation_differences(model, prior, semantic, args=None):
                        model.eval()
                        device = next(model.parameters()).device
                        prior = prior.to(device)
                        semantic = semantic.to(device)

                        conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]

                        activations = [[] for _ in conv_layers]

                        def get_hook_fn(idx):
                            def hook(module, input, output):
                                # 直接保留在 device 上，避免.cpu()
                                activations[idx].append(output.detach())

                            return hook

                        hooks = [layer.register_forward_hook(get_hook_fn(i)) for i, layer in enumerate(conv_layers)]

                        with torch.no_grad():
                            _ = model(prior)
                            prior_acts = [torch.cat(acts, dim=0) for acts in activations]

                            activations = [[] for _ in conv_layers]  # reset

                            _ = model(semantic)
                            semantic_acts = [torch.cat(acts, dim=0) for acts in activations]

                        for h in hooks:
                            h.remove()

                        total_layer_diffs = []
                        for p_feat, s_feat in zip(prior_acts, semantic_acts):
                            diff = torch.abs(p_feat - s_feat).mean()
                            total_layer_diffs.append(diff)

                        total_layer_diffs = torch.stack(total_layer_diffs)

                        if args and args.p_active:
                            rate = args.p_rate
                            num_keep = max(1, int(len(total_layer_diffs) * rate)) if rate > 0 else 0
                            total_layer_diffs = total_layer_diffs[:num_keep]

                        total_diff = torch.log(torch.sum(total_layer_diffs) + 1e-9)

                        # 这里最后一次统一转CPU方便后续numpy调用，如果确实需要
                        return total_diff.detach()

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
                    gauss_semantic1 = gauss_prior1 + delta
                    gauss_semantic_priors1 = gauss_semantic1.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(gauss_semantic_priors1.size(0)):
                        gauss_semantic_priors1[j] = random_crop_and_resize(
                            gauss_semantic_priors1[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss_semantic_delta1 = gauss_semantic_priors1.detach() + delta.repeat(
                        num_copise * gauss_batch1.size(0), 1, 1, 1)
                    gauss_semantic_priors_kd1 = gauss_semantic_priors1.detach()

                    apply_input_transform(gauss_semantic_delta1, gauss_semantic_priors_kd1, args1, random_batch,
                                          )
                    ac_gauss1 = (compute_activation_differences(model, gauss_semantic_delta1,
                                                              gauss_semantic_priors_kd1,args1) / gauss_batch1.size(0)).detach()

                    # ================== 阶段一：Gauss 激活差异 ==================
                    gauss_semantic2 = gauss_prior2 + delta
                    gauss_semantic_priors2 = gauss_semantic2.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(gauss_semantic_priors2.size(0)):
                        gauss_semantic_priors2[j] = random_crop_and_resize(
                            gauss_semantic_priors2[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss_semantic_delta2 = gauss_semantic_priors2.detach() + delta.repeat(
                        num_copise * gauss_batch2.size(0), 1, 1, 1)
                    gauss_semantic_priors_kd2 = gauss_semantic_priors2.detach()

                    apply_input_transform(gauss_semantic_delta2, gauss_semantic_priors_kd2, args2, random_batch,
                                          )
                    ac_gauss2 = (compute_activation_differences(model, gauss_semantic_delta2,
                                                              gauss_semantic_priors_kd2,args2) / gauss_batch2.size(0)).detach()
                    # ================== 阶段一：Gauss 激活差异 ==================
                    gauss_semantic3 = gauss_prior3 + delta
                    gauss_semantic_priors3 = gauss_semantic3.repeat(num_copise, 1, 1, 1).to(device)

                    for j in range(gauss_semantic_priors3.size(0)):
                        gauss_semantic_priors3[j] = random_crop_and_resize(
                            gauss_semantic_priors3[j].unsqueeze(0),
                            prior=random_batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)

                    gauss_semantic_delta3 = gauss_semantic_priors3.detach() + delta.repeat(
                        num_copise * gauss_batch3.size(0), 1, 1, 1)
                    gauss_semantic_priors_kd3 = gauss_semantic_priors3.detach()

                    apply_input_transform(gauss_semantic_delta3, gauss_semantic_priors_kd3, args3, random_batch,
                                          )
                    ac_gauss3 = (compute_activation_differences(model, gauss_semantic_delta3,
                                                              gauss_semantic_priors_kd3,args3) / gauss_batch3.size(0)).detach()
                    # === 初始化变量 ===
                    ac_diffs = {
                        "gauss1": ac_gauss1,  # 保留 GPU tensor
                        "gauss2": ac_gauss2,
                        "gauss3": ac_gauss3,
                    }
                    selected_prior = max(ac_diffs, key=lambda k: ac_diffs[k].item())

                    # === 根据 selected_prior 进行扰动赋值和更新统计 ===
                    if selected_prior == "gauss1":
                        random_batch = gauss_batch1
                        args.prior_batch = random_batch.size(0)
                        countgauss1 += random_batch.size(0) * num_copise
                        semantic_priors_kd = gauss_semantic_priors_kd1
                        semantic_delta = gauss_semantic_delta1
                    elif selected_prior == "gauss2":
                        random_batch = gauss_batch2
                        args.prior_batch = random_batch.size(0)
                        countgauss2 += random_batch.size(0) * num_copise
                        semantic_priors_kd = gauss_semantic_priors_kd2
                        semantic_delta = gauss_semantic_delta2
                        # print("select jigsaw")
                    else:  # perlin
                        random_batch = gauss_batch3
                        args.prior_batch = random_batch.size(0)
                        countgauss3 += random_batch.size(0) * num_copise
                        semantic_priors_kd = gauss_semantic_priors_kd3
                        semantic_delta = gauss_semantic_delta3
                        # print("select perlin")
        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
        # if 'loss' in locals():  # 确保loss已定义
        #     loss_history.append(loss.item())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        # saturation_history.append(sat)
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
            print(f"\n高斯图像1：{countgauss1} 高斯图像2：{countgauss2} 高斯图像3：{countgauss3}")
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

        # return best_uap
    return best_uap
# {
#     'iterations': list(range(iter_num)),
#     'losses': loss_history,
#     'saturations': saturation_history,
# }

