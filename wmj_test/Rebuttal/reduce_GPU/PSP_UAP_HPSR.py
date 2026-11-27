import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
import copy
import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss_HPSR import *
from strategy import *
debug = False
from torchvision.utils import save_image
import time
import torch
from semantic_aug_hpsr import *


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

def save_diverse_deltas(diverse_deltas, save_dir="result/diverse_deltas"):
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
    base_save = "/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/reduce_GPU/result/Midstate"
    save_dir = os.path.join(base_save, subdir)
    os.makedirs(save_dir, exist_ok=True)

    time_log_path = os.path.join(save_dir, "time_log.txt")
    start_time = time.time()
    train_time = 0.0
    test_time = 0.0
    test_count = 0
    train_gpu_mb = 0
    test_gpu_mb = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    args1 = copy.deepcopy(args)
    args2 = copy.deepcopy(args)
    args3 = copy.deepcopy(args)
    # 移动模型到目标设备
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        t_iter = time.time()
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
                # 获取三个先验
                if args.surrogate_model in ("resnet152", "efficientnet_b2", "regnet_y_8gf"):
                    args1 = curriculum_strategy_gauss_resnet152(iter_num, args)
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                    args3 = curriculum_strategy_perlin_resnet152(iter_num, args3)
                else:
                    args1 = curriculum_strategy_gauss(iter_num, args)
                    args2 = curriculum_strategy_jigsaw(iter_num, args2)
                    args3 = curriculum_strategy_perlin(iter_num, args3)

                gauss_batch = get_gauss_prior(args=args1)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)
                perlin_batch = get_perlin_prior(args=args3)

                if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    perlin_prior = perlin_batch.detach().to(device)

                    def apply_input_transform(semantic_delta, semantic_priors_kd, semantic_delta_near,
                                              args, random_batch, device):
                        for j in range(semantic_delta.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = \
                                    rotate_fill_prior(semantic_delta[j], semantic_priors_kd[j],
                                                      semantic_delta_near[j], args, random_batch, device)
                            elif prob.item() < 2 / 3:
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = \
                                    scaling_transform(semantic_delta[j], semantic_priors_kd[j],
                                                      semantic_delta_near[j], args, device)
                            else:
                                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = \
                                    shuffle_only(semantic_delta[j], semantic_priors_kd[j],
                                                 semantic_delta_near[j], num_block=args.shuffle_block)
                        return semantic_delta, semantic_priors_kd, semantic_delta_near

                    deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
                    eps = args.neighbor_step
                    delta_near = delta - eps * prev_grad.sign()
                    deltas_near = delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

                    priors_cfg = [
                        ('gauss',  gauss_batch,  gauss_prior,  args1),
                        ('jigsaw', jigsaw_batch, jigsaw_prior, args2),
                        ('perlin', perlin_batch, perlin_prior, args3),
                    ]

                    ac_vals = {}
                    for pname, pbatch, pprior, pargs in priors_cfg:
                        prior_expanded = pprior.repeat(num_copies, 1, 1, 1)
                        semantic_priors = (prior_expanded + deltas).to(device)
                        for j in range(semantic_priors.size(0)):
                            semantic_priors[j] = random_crop_and_resize(
                                semantic_priors[j].unsqueeze(0), prior=pbatch,
                                scale_crop=(0.08, 1), ratio_crop=(3./4., 4./3.)).squeeze(0)

                        sem_delta = semantic_priors.detach() + deltas
                        sem_delta_near = semantic_priors.detach() + deltas_near
                        sem_kd = semantic_priors.detach()
                        sem_delta, sem_kd, sem_delta_near = apply_input_transform(
                            sem_delta, sem_kd, sem_delta_near, pargs, pbatch, device)

                        # ac + loss 从同一前向提取（单阶段），释放中间张量
                        if args.re_weight:
                            loss_main, ac_main = l2_layer_loss_weight(
                                model, sem_delta, sem_kd, pargs, num_copies, device, return_ac=True)
                            loss_near, ac_near = l2_layer_loss_weight(
                                model, sem_delta_near, sem_kd, pargs, num_copies, device, return_ac=True)
                        else:
                            with torch.no_grad():
                                ac_main = kd_loss(model(sem_delta), model(sem_kd), T=pargs.temper)
                                ac_near = kd_loss(model(sem_delta_near), model(sem_kd), T=pargs.temper)
                            loss_main = l2_layer_loss(model, sem_delta, pargs, device)
                            loss_near = l2_layer_loss(model, sem_delta_near, pargs, device)

                        ac_vals[pname] = ac_main
                        ac_vals[pname + '_near'] = ac_near
                        ac_vals[pname + '_loss'] = loss_main
                        ac_vals[pname + '_loss_near'] = loss_near
                        del prior_expanded, semantic_priors, sem_delta, sem_delta_near, sem_kd

                    weights, weights_near = compute_prior_weights(
                        ac_vals['gauss'], ac_vals['jigsaw'], ac_vals['perlin'],
                        ac_vals['gauss_near'], ac_vals['jigsaw_near'], ac_vals['perlin_near'],
                        sharpness=args.sharpness)

        model.zero_grad()
        loss = ac_vals['gauss_loss'] * weights["gauss"] + ac_vals['jigsaw_loss'] * weights["jigsaw"] + ac_vals['perlin_loss'] * weights["perlin"]
        loss_near = ac_vals['gauss_loss_near'] * weights_near["gauss"] + ac_vals['jigsaw_loss_near'] * weights_near["jigsaw"] + ac_vals['perlin_loss_near'] * weights_near["perlin"]
        alpha = args.alpha
        loss_total = loss + alpha * torch.norm((loss - loss_near), 2)
        print(f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")

        if torch.isnan(loss_total) or torch.isinf(loss_total):
            print("[WARN] NaN/Inf loss detected, skipping this iteration")
            optimizer.zero_grad()
            continue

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
        train_time += time.time() - t_iter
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
            # snapshot 训练阶段 GPU 峰值
            if torch.cuda.is_available():
                train_gpu_mb = max(train_gpu_mb, torch.cuda.max_memory_allocated() / 1024**2)
            t_test = time.time()
            np.save(os.path.join(save_dir, f"delta_iter_{i}_fooling_check.npy"), delta.cpu().detach().numpy())
            print("保存成功")
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw} 柏林图像：{countperlin}")
            print("\nGetting latest fooling rate...")
            save_diverse_deltas(deltas)
            print("diverse_delta保存成功")
            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            test_time += time.time() - t_test
            test_count += 1
            if torch.cuda.is_available():
                test_gpu_mb = max(test_gpu_mb, torch.cuda.max_memory_allocated() / 1024**2)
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

    # ======== 统计汇总 ========
    total_elapsed = time.time() - start_time
    gpu_peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
    gpu_reserved = torch.cuda.max_memory_reserved() / 1024**2 if torch.cuda.is_available() else 0
    avg_iter = train_time / iter_num if iter_num > 0 else 0
    avg_test = test_time / test_count if test_count > 0 else 0

    stats_path = os.path.join(base_save, "all_stats.txt")
    with open(stats_path, "a") as f:
        f.write(f"# {'='*50}\n# {subdir}\n# {'='*50}\n")
        f.write(f"total_time:     {total_elapsed:8.1f} s\n")
        f.write(f"train_time:     {train_time:8.1f} s  (avg {avg_iter:.2f}s/iter)\n")
        f.write(f"test_time:      {test_time:8.1f} s  (avg {avg_test:.1f}s/eval, {test_count} calls)\n")
        f.write(f"iterations:     {iter_num}\n")
        f.write(f"best_FR:        {best_fooling_rate:.4f}\n")
        f.write(f"GPU_train_peak: {train_gpu_mb:8.0f} MB  (训练阶段)\n")
        f.write(f"GPU_test_peak:  {test_gpu_mb:8.0f} MB  (含 FR 评估)\n")
        f.write(f"GPU_total_peak: {gpu_peak:8.0f} MB  (reserved {gpu_reserved:.0f} MB)\n\n")

    print(f"[Stats] total={total_elapsed:.0f}s | train={train_time:.0f}s ({avg_iter:.2f}s/iter) | "
          f"test={test_time:.0f}s ({avg_test:.0f}s/eval) | "
          f"GPU_train={train_gpu_mb:.0f}MB GPU_test={test_gpu_mb:.0f}MB GPU_total={gpu_peak:.0f}MB")

    return best_uap
