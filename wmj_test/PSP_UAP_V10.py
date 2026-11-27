import torch.nn.functional
import torch.storage
from loss import *

debug = False


# # 通过比较不同组产生的delta在两组图像上的loss，选产生loss大的，然后选取delta作为下一轮的delta

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import copy

def process_single_prior(prior_name, delta_input, batch_input, args_input, model, device):
    num_copies = args_input.num_copies
    xi_min = -args_input.epsilon
    xi_max = args_input.epsilon

    delta = delta_input.clone().detach().requires_grad_(True).to(device)
    optimizer = torch.optim.Adam([delta], lr=args_input.uap_lr)

    # 确保 batch_input 在正确的设备上
    batch_input = batch_input.to(device)

    example = delta + batch_input
    semantic = example.repeat(num_copies, 1, 1, 1)
    for j in range(semantic.size(0)):
        semantic[j] = random_crop_and_resize(
            semantic[j].unsqueeze(0),
            prior=batch_input,
            scale_crop=(0.08, 1),
            ratio_crop=(3. / 4., 4. / 3.)
        ).squeeze(0)

    delta_repeat = delta.repeat(num_copies * batch_input.size(0), 1, 1, 1)
    semantic_delta = semantic.detach() + delta_repeat
    semantic_kd = semantic.clone().detach()

    if args_input.input_transform:
        for j in range(semantic_delta.size(0)):
            prob = torch.rand(1)
            if prob.item() < 1 / 3:
                semantic_delta[j], semantic_kd[j] = rotate_fill_prior(
                    semantic_delta[j], semantic_kd[j], args_input, batch_input, device=device)
            elif prob.item() < 2 / 3:
                semantic_delta[j], semantic_kd[j] = scaling_transform(
                    semantic_delta[j], semantic_kd[j], args_input, device=device)
            else:
                semantic_delta[j], semantic_kd[j] = shuffle_only(
                    semantic_delta[j], semantic_kd[j], num_block=args_input.shuffle_block)

    model.zero_grad()
    optimizer.zero_grad()

    if args_input.re_weight:
        loss = l2_layer_loss_weight(model, semantic_delta, semantic_kd, args_input, num_copies, device)
    else:
        loss = l2_layer_loss(model, semantic_delta, args_input, device)
    loss.backward()
    with torch.no_grad():
        delta.clamp_(xi_min, xi_max)
    return delta.clone().detach(), loss.item()



def psp_uap(model, args, device, prior=False):
    max_iter = 10000
    size = args.delta_size
    countgauss = 0
    countjigsaw = 0
    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False
    num_copies = args.num_copies

    iter_num = 0
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    best_uap = None

    xi_min, xi_max = -args.epsilon, args.epsilon

    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    optimizer = optim.Adam([delta], lr=args.uap_lr)

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model, batch_size=args.batch_size)

    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1
        optimizer.zero_grad()

        # ==== 单一先验逻辑 ====
        if prior and prior != 'hybrid':
            if prior == 'gauss':
                args = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args).to(device)
                countgauss += 1
            elif prior == 'jigsaw':
                if args.surrogate_model == 'resnet152':
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                elif args.surrogate_model in ['googlenet', 'inception_v3']:
                    args = curriculum_strategy_jigsaw_googlenet(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True).to(device)
                countjigsaw += 1

            delta, _, _, _ = process_single_prior(prior, delta, random_batch, args, model, device)

        # ==== 混合先验逻辑 ====
        elif prior == 'hybrid':
            args1 = copy.deepcopy(args)
            args1 = curriculum_strategy_gauss(iter_num, copy.deepcopy(args1))
            gauss_batch = get_gauss_prior(args=args1)
            args2 = copy.deepcopy(args)
            if args2.surrogate_model == 'resnet152':
                args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
            elif args2.surrogate_model in ['googlenet', 'inception_v3']:
                args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
            else:
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
            jigsaw_batch = get_jigsaw(delta, args2, filter=True)
            if gauss_batch is not None:
                gauss_batch = gauss_batch.to(device)
                delta_g1, _ = process_single_prior('gauss', delta, gauss_batch, args1, model, device)
                _, loss_g1 = process_single_prior('gauss', delta_g1, gauss_batch, args1, model, device)
                loss_g2 = 0
                if jigsaw_batch is not None:
                    _, loss_g2 = process_single_prior('gauss', delta_g1, jigsaw_batch, args1, model, device)
                total_loss_gauss = loss_g1 + loss_g2
                print(f"loss_j2: {loss_g2:.4f}")
            else:
                total_loss_gauss = torch.tensor(0.0).to(device)
                delta_g1 = delta
            if jigsaw_batch is not None:
                jigsaw_batch = jigsaw_batch.to(device)
                delta_j1, _ = process_single_prior('gauss', delta, jigsaw_batch, args2, model, device)
                _, loss_j1 = process_single_prior('gauss', delta_j1, jigsaw_batch, args2, model, device)
                loss_j2 = 0
                if gauss_batch is not None:
                    _, loss_j2 = process_single_prior('gauss', delta_j1, gauss_batch, args1, model, device)
                total_loss_jigsaw = loss_j1 + loss_j2
                print(f"loss_j2: {loss_j2:.4f}")
            else:
                total_loss_jigsaw = torch.tensor(0.0).to(device)
                delta_j1 = delta
            print(f"total_loss_gauss: {total_loss_gauss:.4f}, total_loss_j: {total_loss_jigsaw:.4f}")
            if total_loss_gauss < total_loss_jigsaw:
                delta = delta_g1
                countgauss+=gauss_batch.size(0) * num_copies

                print("Selected Gauss Prior")
            else:
                delta = delta_j1
                countjigsaw+=jigsaw_batch.size(0) * num_copies
                print("Selected Jigsaw Prior")

        # ==== 饱和率检查 ====
        delta = delta.clone().detach().requires_grad_(True).to(device)
        sat_prev = sat
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw}")
            print("\nGetting latest fooling rate...")

            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\n当前欺骗率: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"早停：最佳欺骗率: {current_fooling_rate}")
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
