import os
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
import copy
import gc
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def compute_branch_loss(model, delta, prior_name,args_branch, device, iter_num,
                        num_copies):
    # 统一课程学习调度策略
    args_branch = curriculum_strategy(prior_name, iter_num, args_branch)

    # 获取对应先验图像
    if prior_name == 'gauss':
        prior_batch = get_gauss_prior(args=args_branch)

    elif prior_name == 'jigsaw':
        # 特殊模型下仍可附加调度策略（非必须）
        if args_branch.surrogate_model == 'resnet152':
            args_branch = curriculum_strategy_jigsaw_resnet152(iter_num, args_branch)
        elif args_branch.surrogate_model in ['googlenet', 'inception_v3']:
            args_branch = curriculum_strategy_jigsaw_googlenet(iter_num, args_branch)
        prior_batch = get_jigsaw(delta, args_branch, filter=True)

    elif prior_name == 'perlin':
        prior_batch = get_perlin_prior(args=args_branch)

    else:
        raise ValueError(f"Unknown prior type: {prior_name}")

    prior_batch = prior_batch.detach().to(device)

    # 合成扰动图像
    semantic = prior_batch + delta
    semantic_priors = semantic.repeat(num_copies, 1, 1, 1).contiguous()

    # 数据增强：随机裁剪+缩放
    with torch.no_grad():
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(
                semantic_priors[j].unsqueeze(0),
                prior=prior_batch,
                scale_crop=(0.08, 1.0),
                ratio_crop=(3. / 4., 4. / 3.)
            ).squeeze(0)

    # 构造用于激活差分的扰动图像
    semantic_delta = semantic_priors + delta.repeat(semantic_priors.size(0), 1, 1, 1)
    semantic_priors_kd = semantic_priors.clone()
    # 模型输入变换
    semantic_delta, semantic_priors_kd = apply_input_transform(
        semantic_delta, semantic_priors_kd, args_branch, prior_batch
    )
    # 损失计算
    if args_branch.re_weight:
        loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args_branch,
                                    num_copies, device)
    else:
        loss = l2_layer_loss(model, semantic_delta, args_branch, device)

    # 显式释放中间变量，节省显存
    if iter_num % 500 == 0:
        del semantic, semantic_priors, semantic_delta, semantic_priors_kd, prior_batch
        torch.cuda.empty_cache()
        gc.collect()

    return loss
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
    # args1 = copy.deepcopy(args)
    # args2 = copy.deepcopy(args)
    # args3 = copy.deepcopy(args)
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    # 在函数开头添加记录器
    # loss_history = []
    # saturation_history = []
    # 移动模型到目标设备
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        # 初始化，避免 random_batch 未定义报错
        random_batch = None

        if prior is not None:
            # if prior == 'gauss':
            #     args = curriculum_strategy_gauss(iter_num, args)
            #     random_batch = get_gauss_prior(args=args)
            #     countgauss += 1
            #
            # elif prior == 'jigsaw':
            #     if args.surrogate_model == 'resnet152':
            #         args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
            #     elif args.surrogate_model in ['googlenet', 'inception_v3']:
            #         args = curriculum_strategy_jigsaw_googlenet(iter_num, args)
            #     else:
            #         args = curriculum_strategy_jigsaw(iter_num, args)
            #     random_batch = get_jigsaw(delta, args, filter=True)
            #     countjigsaw +=1
            # elif prior == 'perlin':
            #     args = curriculum_strategy_perlin(iter_num, args)
            #     random_batch = get_perlin_prior(args=args)
            #     countperlin += 1
            if prior == 'hybrid':
                gauss_batch = get_gauss_prior(args=args).to(device)
                jigsaw_batch = get_jigsaw(delta, args, filter=True).to(device)
                # perlin_batch = get_perlin_prior(args=args3)
                # 获取三个先验
                model.zero_grad()
                gauss_loss = compute_branch_loss(model, delta, 'gauss', args, device, iter_num, num_copies,
                                                 gauss_batch)
                jigsaw_loss = compute_branch_loss(model, delta, 'jigsaw', args,device, iter_num, num_copies,
                                                  jigsaw_batch)
                # perlin_loss = compute_branch_loss(model, delta, 'perlin', args, args3, device, iter_num, num_copies, perlin_batch)
                # perlin_loss = compute_branch_loss(model, delta, 'perlin', args, args3, device, num_copise, perlin_batch)

                loss = 0.85 * gauss_loss + 0.15 * jigsaw_loss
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
#     return best_uap, {
#     'iterations': list(range(iter_num)),
#     'losses': loss_history,
#     'saturations': saturation_history,
# }

