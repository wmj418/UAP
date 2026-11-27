import csv
import math
import os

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


# ============ Lanczos 三对角化 ============
def lanczos_extremes(hvp_fn, reference, steps=15, seed=0):
    """Estimate the smallest and largest Hessian eigenvalues."""

    generator = torch.Generator(device=reference.device)
    generator.manual_seed(seed)

    q = torch.randn(
        reference.shape,
        dtype=reference.dtype,
        device=reference.device,
        generator=generator,
    )
    q = q / (q.norm() + 1e-12)

    q_prev = torch.zeros_like(q)
    beta_prev = reference.new_tensor(0.0)

    basis = []
    alphas = []
    betas = []

    for j in range(max(1, steps)):
        basis.append(q)

        z = hvp_fn(q)

        # alpha must be computed before removing the q component.
        alpha = torch.sum(q * z)
        z = z - alpha * q

        if j > 0:
            z = z - beta_prev * q_prev

        # Reorthogonalize only the residual.
        for q_old in basis:
            z = z - torch.sum(q_old * z) * q_old

        beta = z.norm()
        alphas.append(alpha.item())

        if j == steps - 1 or beta.item() < 1e-10:
            break

        betas.append(beta.item())
        q_prev, q = q, z / beta
        beta_prev = beta

    n = len(alphas)
    T = torch.zeros((n, n), dtype=torch.float64)

    for j, alpha in enumerate(alphas):
        T[j, j] = alpha

    for j, beta in enumerate(betas[:n - 1]):
        T[j, j + 1] = beta
        T[j + 1, j] = beta

    eigenvalues = torch.linalg.eigvalsh(T)
    return eigenvalues[0].item(), eigenvalues[-1].item()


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
    log_path = "/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/result/loss_analysis/PSP_SR_Loss/sharpness_log_v2.csv"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "curvature_Cv", "lambda_min_loss", "lambda_max_loss", "H_spectral_norm", "neg_lambda_min_activation", "loss", "loss_near", "model", "alpha", "neighbor_step", "prior", "seed"])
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
        # ---------- 1. compute base loss ----------
        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
            loss_near = l2_layer_loss(model, semantic_delta_near, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
            loss_near = l2_layer_loss_weight(model, semantic_delta_near, semantic_priors_kd, args, num_copise, device)

        # ---------- 2. curvature & Hessian analysis (every 100 iters) ----------
        if i % 100 == 0:
            # Direction: sign of current gradient, unit norm
            grad_current = torch.autograd.grad(loss, delta, create_graph=True, retain_graph=True)[0]
            v = grad_current.detach().sign()
            v = v / (v.norm() + 1e-12)
            gamma = args.neighbor_step * math.sqrt(delta.numel())

            def loss_at(delta_shift):
                semantic_shift = semantic_priors.detach() + delta_shift.repeat(
                    num_copise * args.prior_batch, 1, 1, 1)
                model.zero_grad()
                if not args.re_weight:
                    return l2_layer_loss(model, semantic_shift, args, device)
                else:
                    return l2_layer_loss_weight(model, semantic_shift, semantic_priors_kd, args, num_copise, device)

            # Two-sided directional curvature, recompute center loss from detached delta
            with torch.no_grad():
                center = delta.detach()
                L_0 = loss_at(center)
                L_plus = loss_at(center + gamma * v)
                L_minus = loss_at(center - gamma * v)
            curvature = (L_plus - 2 * L_0 + L_minus) / (gamma ** 2 + 1e-12)

            # Hessian eigenvalues via Lanczos, reuse grad_current for HVP
            def hvp_fn(vec):
                grad_dot_vec = (grad_current * vec).sum()
                return torch.autograd.grad(grad_dot_vec, delta, retain_graph=True)[0].detach()

            lambda_min, lambda_max = lanczos_extremes(hvp_fn, delta, steps=args.lanczos_steps, seed=args.seed + i)
            H_spectral_norm = max(abs(lambda_min), abs(lambda_max))
            # For loss = -L_activation, neg_lambda_min_activation = lambda_max
            neg_lambda_min_activation = lambda_max

            # Log all metrics (raw values, no clipping)
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    i,
                    curvature.item(),
                    lambda_min,
                    lambda_max,
                    H_spectral_norm,
                    neg_lambda_min_activation,
                    loss.item(),
                    loss_near.item(),
                    args.surrogate_model,
                    args.alpha,
                    args.neighbor_step,
                    args.prior,
                    args.seed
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
            os.makedirs('/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/result/midState', exist_ok=True)
            np.save(f'/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/result/midState/{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{i}.npy',delta.cpu().detach().numpy())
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