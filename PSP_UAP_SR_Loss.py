import csv

import torch
import torch.nn.functional
import torch.optim as optim
import numpy as np
import torch.storage
from tqdm import tqdm
from functions import *
from PSP_SR_strategy import *
from semantic_aug import *
from loss import *

debug = False


def apply_input_transform(semantic_delta, semantic_priors_kd, semantic_delta_near, args, random_batch, device
                          ):
    for j in range(semantic_delta.size(0)):
        prob = torch.rand(1)
        if prob.item() < 1 / 3:
            # 执行旋转填充操作
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = rotate_fill_prior(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args, random_batch, device)
        elif prob.item() < 2 / 3:
            # 执行缩放变换操作
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = scaling_transform(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args, device)
        else:
            # 执行混洗操作
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = shuffle_only(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j],
                num_block=args.shuffle_block)

    return semantic_delta, semantic_priors_kd, semantic_delta_near
def psp_uap(model, args, device, prior=False):
    max_iter = 10000
    size = args.delta_size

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
    log_path = "/mnt/experiment_data/tanzhi/UAP_DATA/loss_analysis/PSP_SR_Loss/sharpness_log.csv"
    # 初始化表头（只执行一次）
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "flatness_std","flatness_mean", "loss", "loss_near_mean", "model"])
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    prev_grad = torch.zeros_like(delta)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        if prior != None:
            if prior == 'gauss':
                args = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args)
            elif prior == 'jigsaw':
                if args.surrogate_model == 'resnet152':
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                elif (args.surrogate_model == 'googlenet') or (args.surrogate_model == 'inception_v3'):
                    args = curriculum_strategy_jigsaw_googlenet(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
            elif prior == 'perlin':
                args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
            if random_batch != None:
                example_prior = delta + random_batch.to(device)
            else:
                example_prior = delta
        else:
            example_prior = delta

        semantic_priors = example_prior.repeat(num_copise, 1, 1, 1).to(device)
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(semantic_priors[j].unsqueeze(0),
                                                        prior=random_batch,
                                                        scale_crop=(0.08, 1),
                                                        ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)

        semantic_delta = semantic_priors.detach() + delta.repeat(num_copise * args.prior_batch, 1, 1, 1)
        semantic_priors_kd = semantic_priors.clone().detach()
        eps = args.neighbor_step
        delta_near = delta - eps * prev_grad.sign()
        semantic_delta_near = semantic_priors.detach() + delta_near.repeat(num_copise * args.prior_batch, 1, 1, 1)
        # semantic_delta, semantic_priors_kd, semantic_delta_near = apply_input_transform(
        #     semantic_delta, semantic_priors_kd, semantic_delta_near, args, random_batch, device)
        eps_list = torch.logspace(-3, -2, steps=6).to(delta.device)

        direction = prev_grad.sign()
        direction = direction / (direction.abs().mean() + 1e-8)
        loss_near_list = []
        for eps_near in eps_list:
            delta_near_loss = delta - eps_near * direction
            semantic_delta_near_loss = semantic_priors.detach() + delta_near_loss.repeat(
                num_copise * args.prior_batch, 1, 1, 1
            )
            model.zero_grad()
            if not args.re_weight:
                loss_near_loss = l2_layer_loss(model, semantic_delta_near_loss, args, device)
            else:
                loss_near_loss = l2_layer_loss_weight(
                    model, semantic_delta_near_loss, semantic_priors_kd, args, num_copise, device
                )
            loss_near_list.append(loss_near_loss)
        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
            loss_near = l2_layer_loss(model, semantic_delta_near, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
            loss_near = l2_layer_loss_weight(model, semantic_delta_near, semantic_priors_kd, args, num_copise, device)

        loss_near_loss = torch.stack(loss_near_list)  # [M]
        loss_near_mean = loss_near_loss.mean()
        loss_val = loss

        diff = loss_near_loss - loss
        eps_all = eps_list.to(loss_near_loss.device)

        normalized_diff = diff / (eps_all + 1e-12)

        flatness_std = normalized_diff.std()

        # 辅助（不是必须）
        flatness_mean = normalized_diff.mean()


        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                i,
                flatness_std.item(),
                flatness_mean.item(),
                loss_val.item(),
                loss_near_mean.item(),
                args.surrogate_model
            ])
        alpha = args.alpha
        loss_total = loss + alpha * torch.norm((loss - loss_near), 2)
        # 打印信息
        print(f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")
        # 反向传播更新
        loss_total.backward()
        prev_grad = delta.grad.clone().detach()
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
            np.save(f'results/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',delta.cpu().detach().numpy())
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