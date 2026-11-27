import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
import csv
import copy
import math
import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss_HPSR import *
from PSP_HPSR_strategy import *
debug = False
from torchvision.utils import save_image
import time
import torch
from semantic_aug_hpsr import *


# ============ Lanczos eigenvalue estimation ============
def lanczos_extremes(hvp_fn, reference, steps=15, seed=0):
    """Lanczos estimate of Hessian lambda_min and lambda_max (corrected reorthogonalization order)."""
    device = reference.device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    v = torch.randn(reference.shape, dtype=reference.dtype, device=device, generator=generator)
    v = v / (v.norm() + 1e-12)

    alphas, betas = [], []
    V = [v]

    for _ in range(steps):
        w = hvp_fn(V[-1])                        # w = H * v_k
        alpha = (V[-1] * w).sum()                # α_k = v_k^T H v_k  (BEFORE projection)
        alphas.append(alpha.item())
        w = w - alpha * V[-1]                    # subtract α_k * v_k
        for v_old in V:                          # full reorthogonalization
            w = w - (v_old * w).sum() * v_old
        beta = w.norm()
        betas.append(beta.item())
        if beta < 1e-10:
            break
        V.append(w / beta)

    n = len(alphas)
    T = torch.zeros(n, n, device=device)
    for i in range(n):
        T[i, i] = alphas[i]
        if i > 0:
            T[i - 1, i] = betas[i - 1]
            T[i, i - 1] = betas[i - 1]
    eigenvalues = torch.linalg.eigvalsh(T)
    return eigenvalues[0].item(), eigenvalues[-1].item()


def compute_prior_weights(
        ac_gauss,
        ac_jigsaw,
        ac_perlin,
        ac_gauss_near=None,
        ac_jigsaw_near=None,
        ac_perlin_near=None,
        sharpness=1,
):
    """
    根据激活差异计算三种先验（gauss / jigsaw / perlin）的动态权重，
    并统计当前权重最大的先验被选中的次数。

    Args:
        ac_gauss, ac_jigsaw, ac_perlin:
            三种先验对应的激活差（Tensor 或 float）
        ac_gauss_near, ac_jigsaw_near, ac_perlin_near:
            “near” 分支对应的激活差（可选）
        sharpness (int):
            权重分布的锐度系数，值越大越偏向“中间难度”
        max_counts (dict or None):
            用于统计最大权重先验出现次数的字典，如：
            {"gauss": 0, "jigsaw": 0, "perlin": 0}

    Returns:
        weights (dict):
            当前三种先验的权重
        weights_near (dict or None):
            near 分支对应的权重（若提供 near 输入）
        max_name (str):
            当前权重最大的先验名称
    """

    def safe_item(x):
        if isinstance(x, torch.Tensor):
            return x.mean().item()
        return float(x)

    # -------- 主分支 --------
    ac_list = torch.tensor(
        [
            safe_item(ac_gauss),
            safe_item(ac_jigsaw),
            safe_item(ac_perlin),
        ],
        dtype=torch.float32,
    )

    mean = ac_list.mean()
    norm_diff = (ac_list - mean).abs()

    score = (1.0 / norm_diff) ** sharpness
    weights_tensor = score / score.sum()

    weights = {
        "gauss": weights_tensor[0].item(),
        "jigsaw": weights_tensor[1].item(),
        "perlin": weights_tensor[2].item(),
    }
    print(f"weights: {weights}")
    # -------- near 分支（可选） --------
    weights_near = None
    if ac_gauss_near is not None:
        ac_list_near = torch.tensor(
            [
                safe_item(ac_gauss_near),
                safe_item(ac_jigsaw_near),
                safe_item(ac_perlin_near),
            ],
            dtype=torch.float32,
        )

        mean_near = ac_list_near.mean()
        norm_diff_near = (ac_list_near - mean_near).abs()

        score_near = (1.0 / norm_diff_near) ** sharpness
        weights_tensor_near = score_near / score_near.sum()

        weights_near = {
            "gauss": weights_tensor_near[0].item(),
            "jigsaw": weights_tensor_near[1].item(),
            "perlin": weights_tensor_near[2].item(),
        }


    return weights, weights_near

def save_diverse_deltas(diverse_deltas, save_dir="results/diverse_deltas"):
    os.makedirs(save_dir, exist_ok=True)

    deltas_norm = diverse_deltas.clone()

    # 按通道归一化到 [0,1]，避免灰化
    for i in range(deltas_norm.size(0)):
        for c in range(deltas_norm.size(1)):
            channel = deltas_norm[i, c]
            c_min, c_max = channel.min(), channel.max()
            deltas_norm[i, c] = (channel - c_min) / (c_max - c_min + 1e-8)

    # 保存图片
    for i in range(deltas_norm.size(0)):
        save_path = os.path.join(save_dir, f"delta_{i:03d}.png")
        save_image(deltas_norm[i], save_path)

    print(f"Saved {deltas_norm.size(0)} diverse deltas to {save_dir}")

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
    ema_grad = None
    beta = 0.9  # 平滑系数
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    prev_grad = torch.zeros_like(delta)
    grad_sims = []  # 存梯度相似度
    prev_grad_flat = None
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)

    # -------- 保存路径 & 计时 --------
    subdir = (
        f"{args.surrogate_model}_{args.prior}"
        f"_ns{args.neighbor_step}_a{args.alpha}_s{args.sharpness}"
        f"_pr{args.p_rate}_t{args.temper}_seed{args.seed}"
    )
    base_save = "/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/NEW/result/Midstate"
    save_dir = os.path.join(base_save, subdir)
    os.makedirs(save_dir, exist_ok=True)

    log_dir = "/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/NEW/result/sharpness_log"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{args.surrogate_model}_{args.prior}_a{args.alpha}_seed{args.seed}_sharpness.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iter", "curvature_Cv", "lambda_min_loss", "lambda_max_loss",
                             "H_spectral_norm", "neg_lambda_min_activation",
                             "loss", "loss_near", "model", "alpha", "neighbor_step", "prior", "seed"])

    time_log_path = os.path.join(save_dir, "time_log.txt")
    start_time = time.time()

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size, seed=args.seed)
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

                random_batch = get_gauss_prior(args=args)
                countgauss += 1

            elif prior == 'jigsaw':
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
                countjigsaw +=1
            elif prior == 'perlin':
                if args.surrogate_model == "resnet152":
                    args = curriculum_strategy_perlin_resnet152(iter_num, args)
                else:
                    args = curriculum_strategy_perlin(iter_num, args)
                random_batch = get_perlin_prior(args=args)
                countperlin += 1
            if prior == 'hybrid':
                # Serial prior processing: one prior type at a time to save GPU memory
                is_resnet = args.surrogate_model in ("resnet152", "efficientnet_b2", "regnet_y_8gf")
                eps = args.neighbor_step
                delta_near = delta - eps * prev_grad.sign()

                prior_losses = {}
                prior_losses_near = {}
                prior_acs = {}
                prior_acs_near = {}
                prior_kds = {}  # save KD priors for curvature

                # define apply_input_transform once
                def apply_input_transform(semantic_delta, semantic_priors_kd, semantic_delta_near, args_p, random_batch, device):
                    for j in range(semantic_delta.size(0)):
                        prob = torch.rand(1)
                        if prob.item() < 1 / 3:
                            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = rotate_fill_prior(
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args_p, random_batch, device)
                        elif prob.item() < 2 / 3:
                            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = scaling_transform(
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args_p, device)
                        else:
                            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = shuffle_only(
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j],
                                num_block=args_p.shuffle_block)
                    return semantic_delta, semantic_priors_kd, semantic_delta_near

                prior_curricula = {
                    'gauss': (curriculum_strategy_gauss_resnet152 if is_resnet else curriculum_strategy_gauss),
                    'jigsaw': (curriculum_strategy_jigsaw_resnet152 if is_resnet else curriculum_strategy_jigsaw),
                    'perlin': (curriculum_strategy_perlin_resnet152 if is_resnet else curriculum_strategy_perlin),
                }
                prior_generators = {
                    'gauss': lambda a: get_gauss_prior(args=a),
                    'jigsaw': lambda a: get_jigsaw(delta, a, filter=True),
                    'perlin': lambda a: get_perlin_prior(args=a),
                }

                for ptype in ['gauss', 'jigsaw', 'perlin']:
                    p_args = copy.deepcopy(getattr(args, f'args{["gauss","jigsaw","perlin"].index(ptype)+1}', args))
                    # Use stored args copies
                    if ptype == 'gauss': p_args = args1
                    elif ptype == 'jigsaw': p_args = args2
                    else: p_args = args3

                    p_args = prior_curricula[ptype](iter_num, p_args)
                    if ptype == 'gauss': args1 = p_args
                    elif ptype == 'jigsaw': args2 = p_args
                    else: args3 = p_args

                    batch = prior_generators[ptype](p_args)
                    if batch is None:
                        continue

                    p_prior = batch.detach().to(device)
                    p_prior_expanded = p_prior.repeat(num_copies, 1, 1, 1)

                    deltas = delta.repeat(num_copies * batch.size(0), 1, 1, 1)
                    deltas_near = delta_near.repeat(num_copies * batch.size(0), 1, 1, 1)

                    p_semantic_priors = (p_prior_expanded + deltas).to(device)
                    for j in range(p_semantic_priors.size(0)):
                        p_semantic_priors[j] = random_crop_and_resize(
                            p_semantic_priors[j].unsqueeze(0),
                            prior=batch,
                            scale_crop=(0.08, 1),
                            ratio_crop=(3. / 4., 4. / 3.)
                        ).squeeze(0)
                    p_semantic_delta = p_semantic_priors.detach() + deltas
                    p_semantic_delta_near = p_semantic_priors.detach() + deltas_near
                    p_semantic_priors_kd = p_semantic_priors.detach()

                    p_semantic_delta, p_semantic_priors_kd, p_semantic_delta_near = apply_input_transform(
                        p_semantic_delta, p_semantic_priors_kd, p_semantic_delta_near, p_args, batch, device)

                    # KD loss for prior weighting (no_grad)
                    model.eval()
                    with torch.no_grad():
                        p_delta_logits = model(p_semantic_delta)
                        p_kd_logits = model(p_semantic_priors_kd)
                        p_delta_near_logits = model(p_semantic_delta_near)
                    prior_acs[ptype] = kd_loss(p_delta_logits, p_kd_logits, T=p_args.temper)
                    prior_acs_near[ptype] = kd_loss(p_delta_near_logits, p_kd_logits, T=p_args.temper)

                    # TRM loss (needs grad)
                    model.zero_grad()
                    if not args.re_weight:
                        prior_losses[ptype] = l2_layer_loss(model, p_semantic_delta, p_args, device)
                        prior_losses_near[ptype] = l2_layer_loss(model, p_semantic_delta_near, p_args, device)
                    else:
                        prior_losses[ptype] = l2_layer_loss_weight(model, p_semantic_delta, p_semantic_priors_kd,
                                                                    p_args, num_copies, device)
                        prior_losses_near[ptype] = l2_layer_loss_weight(model, p_semantic_delta_near, p_semantic_priors_kd,
                                                                         p_args, num_copies, device)

                    # Save KD prior for curvature (if needed this iter)
                    prior_kds[ptype] = p_semantic_priors_kd.detach()

                    # Free intermediate tensors
                    del p_prior, p_prior_expanded, deltas, deltas_near, p_semantic_priors
                    del p_semantic_delta, p_semantic_delta_near, p_semantic_priors_kd
                    torch.cuda.empty_cache()

                # Copy saved priors to module-level names for curvature access
                if 'gauss' in prior_kds:
                    gauss_semantic_priors_kd = prior_kds['gauss']
                if 'jigsaw' in prior_kds:
                    jigsaw_semantic_priors_kd = prior_kds['jigsaw']
                if 'perlin' in prior_kds:
                    perlin_semantic_priors_kd = prior_kds['perlin']

                weights, weights_near = compute_prior_weights(
                    prior_acs['gauss'], prior_acs['jigsaw'], prior_acs['perlin'],
                    prior_acs_near['gauss'], prior_acs_near['jigsaw'], prior_acs_near['perlin'],
                    sharpness=args.sharpness,
                )
                loss = (prior_losses['gauss'] * weights["gauss"] +
                        prior_losses['jigsaw'] * weights["jigsaw"] +
                        prior_losses['perlin'] * weights["perlin"])
                loss_near = (prior_losses_near['gauss'] * weights_near["gauss"] +
                             prior_losses_near['jigsaw'] * weights_near["jigsaw"] +
                             prior_losses_near['perlin'] * weights_near["perlin"])

        model.zero_grad()

        # ---------- curvature & Hessian analysis (every 100 iters) ----------
        if i % 100 == 0:
            # Detached KD priors (no input_transform in graph for clean Hessian)
            g_kd = gauss_semantic_priors_kd.detach()
            j_kd = jigsaw_semantic_priors_kd.detach()
            p_kd = perlin_semantic_priors_kd.detach()

            # Build clean reference loss & gradient at current delta
            d_ref = delta.detach().clone().requires_grad_(True)
            d_ref_exp = d_ref.repeat(g_kd.shape[0], 1, 1, 1)
            model.zero_grad()
            if not args.re_weight:
                gl_ref = l2_layer_loss(model, g_kd + d_ref_exp, args1, device)
                jl_ref = l2_layer_loss(model, j_kd + d_ref_exp, args2, device)
                pl_ref = l2_layer_loss(model, p_kd + d_ref_exp, args3, device)
            else:
                gl_ref = l2_layer_loss_weight(model, g_kd + d_ref_exp, g_kd, args1, num_copies, device)
                jl_ref = l2_layer_loss_weight(model, j_kd + d_ref_exp, j_kd, args2, num_copies, device)
                pl_ref = l2_layer_loss_weight(model, p_kd + d_ref_exp, p_kd, args3, num_copies, device)
            L_ref = gl_ref * weights["gauss"] + jl_ref * weights["jigsaw"] + pl_ref * weights["perlin"]
            grad_current = torch.autograd.grad(L_ref, d_ref, create_graph=True, retain_graph=True)[0]

            v = grad_current.detach().sign()
            v = v / (v.norm() + 1e-12)
            gamma = args.neighbor_step * math.sqrt(delta.numel())

            # Two-sided curvature (no grad needed)
            def loss_at_no_grad(center, shift_v):
                d_exp = (center + shift_v).repeat(g_kd.shape[0], 1, 1, 1)
                model.zero_grad()
                if not args.re_weight:
                    gl = l2_layer_loss(model, g_kd + d_exp, args1, device)
                    jl = l2_layer_loss(model, j_kd + d_exp, args2, device)
                    pl = l2_layer_loss(model, p_kd + d_exp, args3, device)
                else:
                    gl = l2_layer_loss_weight(model, g_kd + d_exp, g_kd, args1, num_copies, device)
                    jl = l2_layer_loss_weight(model, j_kd + d_exp, j_kd, args2, num_copies, device)
                    pl = l2_layer_loss_weight(model, p_kd + d_exp, p_kd, args3, num_copies, device)
                return gl * weights["gauss"] + jl * weights["jigsaw"] + pl * weights["perlin"]

            with torch.no_grad():
                center = delta.detach()
                L_0 = loss_at_no_grad(center, 0.0)
                L_plus = loss_at_no_grad(center, gamma * v)
                L_minus = loss_at_no_grad(center, -gamma * v)
            curvature = (L_plus - 2 * L_0 + L_minus) / (gamma ** 2 + 1e-12)

            # Lanczos HVP uses clean graph (no grid_sample)
            def hvp_fn(vec):
                grad_dot_vec = (grad_current * vec).sum()
                return torch.autograd.grad(grad_dot_vec, d_ref, retain_graph=True)[0].detach()

            lambda_min, lambda_max = lanczos_extremes(hvp_fn, d_ref, steps=args.lanczos_steps, seed=args.seed + i)
            H_spectral_norm = max(abs(lambda_min), abs(lambda_max))
            neg_lambda_min_activation = lambda_max

            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([i, curvature.item(), lambda_min, lambda_max, H_spectral_norm,
                                 neg_lambda_min_activation, loss.item(), loss_near.item(),
                                 args.surrogate_model, args.alpha, args.neighbor_step, args.prior, args.seed])

            del d_ref, L_ref, grad_current, g_kd, j_kd, p_kd  # free graph memory
            torch.cuda.empty_cache()

        # 比较当前扰动与邻域扰动的损失
        alpha = args.alpha
        loss_total = loss + alpha * torch.norm((loss - loss_near), 2)
        # 打印信息
        print(f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")
        # 反向传播更新
        loss_total.backward()
        prev_grad = delta.grad.clone().detach()
        grad = delta.grad.detach().view(-1)

        if prev_grad_flat is not None:
            cos_sim = torch.nn.functional.cosine_similarity(
                grad.unsqueeze(0),
                prev_grad_flat.unsqueeze(0),
                dim=1
            ).item()
            grad_sims.append(cos_sim)

        prev_grad_flat = grad.clone()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)
        # Free graph after optimizer step
        del loss, loss_near, loss_total, grad
        if i % 100 != 0:
            pass  # curvature already cleans up its own
        torch.cuda.empty_cache()
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        # -------- 每 100 轮保存 UAP + 耗时 --------
        if i % 100 == 0 and i > 0:
            elapsed = time.time() - start_time
            ckpt_path = os.path.join(save_dir, f"delta_iter_{i}.npy")
            np.save(ckpt_path, delta.cpu().detach().numpy())
            with open(time_log_path, "a") as f:
                f.write(f"iter {i:5d}  |  elapsed: {elapsed:.1f}s  |  {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            print(f"[Checkpoint] Saved at iter {i} -> {ckpt_path}  (elapsed {elapsed:.1f}s)")

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            np.save(os.path.join(save_dir, f"delta_iter_{i}_fooling_check.npy"), delta.cpu().detach().numpy())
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
