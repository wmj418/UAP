"""
HPSR-only Lanczos λ_max: track Hessian curvature of L_total across training.
Every 100 iters, compute λ_max using a fixed prior library (pre-generated, reused).
Only 1000 iters. Report Early/Mid/Late median + IQR.
"""
import os, csv, copy, math, argparse
import numpy as np
import torch
import torch.optim as optim
import torchvision.models as tv_models
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PSP_UAP_HPSR import lanczos_extremes
from loss_HPSR import l2_layer_loss_weight, kd_loss, get_fooling_rate, get_rate_of_saturation
from loss_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from functions_HPSR import get_data_loader
from PSP_HPSR_strategy import *
from semantic_aug_hpsr import random_crop_and_resize


def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def build_kd(prior_batch, prior_tensor, delta, num_copies, device):
    d_tile = delta.repeat(num_copies * prior_batch.size(0), 1, 1, 1)
    pe = prior_tensor.repeat(num_copies, 1, 1, 1)
    sp = (pe + d_tile).to(device)
    for j in range(sp.size(0)):
        sp[j] = random_crop_and_resize(sp[j].unsqueeze(0), prior=prior_batch,
            scale_crop=(0.08, 1), ratio_crop=(3./4., 4./3.)).squeeze(0)
    return sp.detach(), d_tile


def compute_lambda_max(model, delta, g_kd, j_kd, p_kd, w, args_list, num_copies, device, lanczos_steps, seed, alpha, neighbor_step, epsilon):
    """λ_max of ∇²L_total (what HPSR actually minimizes)."""
    d_ref = delta.detach().clone().requires_grad_(True)
    d_exp = d_ref.repeat(g_kd.shape[0], 1, 1, 1)
    model.zero_grad()

    # L_base
    gl = l2_layer_loss_weight(model, g_kd + d_exp, g_kd, args_list[0], num_copies, device)
    jl = l2_layer_loss_weight(model, j_kd + d_exp, j_kd, args_list[1], num_copies, device)
    pl = l2_layer_loss_weight(model, p_kd + d_exp, p_kd, args_list[2], num_copies, device)
    L_base = gl * w["gauss"] + jl * w["jigsaw"] + pl * w["perlin"]

    # L_near (in-graph for SR Hessian contribution)
    g = torch.autograd.grad(L_base, d_ref, create_graph=False, retain_graph=True)[0]
    delta_n = torch.clamp(d_ref - neighbor_step * g.detach().sign(), -epsilon, epsilon)
    dn_exp = delta_n.repeat(g_kd.shape[0], 1, 1, 1)
    model.zero_grad()
    gln = l2_layer_loss_weight(model, g_kd + dn_exp, g_kd, args_list[0], num_copies, device)
    jln = l2_layer_loss_weight(model, j_kd + dn_exp, j_kd, args_list[1], num_copies, device)
    pln = l2_layer_loss_weight(model, p_kd + dn_exp, p_kd, args_list[2], num_copies, device)
    L_near = gln * w["gauss"] + jln * w["jigsaw"] + pln * w["perlin"]

    L_total = L_base + alpha * torch.norm(L_base - L_near, 2)
    grad = torch.autograd.grad(L_total, d_ref, create_graph=True, retain_graph=True)[0]

    def hvp_fn(vec):
        gv = (grad * vec).sum()
        return torch.autograd.grad(gv, d_ref, retain_graph=True)[0].detach()

    _, lm = lanczos_extremes(hvp_fn, d_ref, steps=lanczos_steps, seed=seed)
    del d_ref, L_total, grad
    return lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--surrogate_model', default='vgg16')
    ap.add_argument('--data_path', default='/home/ubuntu/tanzhi/data/Imagenet/val')
    ap.add_argument('--val_dataset_name', default='imagenet')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_copies', type=int, default=5)
    ap.add_argument('--prior_batch', type=int, default=1)
    ap.add_argument('--prior', default='hybrid')
    ap.add_argument('--p_rate', type=float, default=1.0)
    ap.add_argument('--temper', type=float, default=5.0)
    ap.add_argument('--neighbor_step', type=float, default=0.01)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--sharpness', type=float, default=4.0)
    ap.add_argument('--seed', type=int, default=126)
    ap.add_argument('--epsilon', type=float, default=10/255)
    ap.add_argument('--uap_lr', type=float, default=0.1)
    ap.add_argument('--std', type=int, default=10)
    ap.add_argument('--fre', type=int, default=1)
    ap.add_argument('--angle', type=float, default=6)
    ap.add_argument('--delta_size', type=int, default=224)
    ap.add_argument('--input_transform', action='store_true')
    ap.add_argument('--gauss_t0', type=int, default=400)
    ap.add_argument('--gauss_gamma', type=int, default=10)
    ap.add_argument('--re_weight', action='store_true')
    ap.add_argument('--p_active', action='store_true')
    ap.add_argument('--patience_interval', type=int, default=999)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max_iter', type=int, default=1000)
    ap.add_argument('--lanczos_steps', type=int, default=15)
    ap.add_argument('--eval_prior_sets', type=int, default=10)
    ap.add_argument('--output_dir', default='./lanczos_results')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, f"lanczos_hpsr_{args.surrogate_model}.csv")

    model = tv_models.__dict__[args.surrogate_model](pretrained=True).to(device).eval()

    # ============ Pre-generate fixed prior library ============
    print(f"Generating {args.eval_prior_sets} fixed prior sets...")
    prior_lib = []
    for ps in range(args.eval_prior_sets):
        seed_all(args.seed + ps)
        ea = copy.deepcopy(args)
        gb = get_gauss_prior(args=ea)
        jb = get_jigsaw(torch.zeros(1,3,224,224,device=device), ea, filter=True)
        pb = get_perlin_prior(args=ea)
        gp = gb.detach().to(device)
        jp = jb.detach().to(device)
        pp = pb.detach().to(device)
        z = torch.zeros(1,3,224,224,device=device)
        gk, _ = build_kd(gb, gp, z, args.num_copies, device)
        jk, _ = build_kd(jb, jp, z, args.num_copies, device)
        pk, _ = build_kd(pb, pp, z, args.num_copies, device)
        prior_lib.append((gk, jk, pk, [ea, ea, ea]))
        torch.cuda.empty_cache()

    equal_w = {"gauss": 1/3, "jigsaw": 1/3, "perlin": 1/3}

    # ============ Train HPSR + Lanczos every 100 iters ============
    print(f"Training HPSR {args.surrogate_model} (α={args.alpha}) for {args.max_iter} iters...")
    seed_all(args.seed)
    eps_uap = args.epsilon
    xi_min, xi_max = -eps_uap, eps_uap

    delta = (xi_min - xi_max) * torch.rand(1, 3, 224, 224, device=device) + xi_max
    delta.requires_grad = True
    prev_grad = torch.zeros_like(delta)
    optimizer = optim.Adam([delta], lr=args.uap_lr)

    arg_g = copy.deepcopy(args)
    arg_j = copy.deepcopy(args)
    arg_p = copy.deepcopy(args)
    num_copies = args.num_copies

    sat_threshold, sat_min = 0.00001, 0.5
    sat_prev = 0.0
    sat_should_rescale = False
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fr = 0.0

    _, val_loader = get_data_loader(args.val_dataset_name, args.data_path,
                                     surrogate_model=args.surrogate_model, batch_size=args.batch_size)

    results = []
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["iter"] + [f"lm_s{s}" for s in range(args.eval_prior_sets)])

    pbar = tqdm(range(args.max_iter), desc=f"HPSR {args.surrogate_model}")
    for i in pbar:
        optimizer.zero_grad()
        iter_since_last_fooling += 1

        arg_g = curriculum_strategy_gauss(i, arg_g)
        arg_j = curriculum_strategy_jigsaw(i, arg_j)
        arg_p = curriculum_strategy_perlin(i, arg_p)

        gauss_batch = get_gauss_prior(args=arg_g)
        jigsaw_batch = get_jigsaw(delta, arg_j, filter=True)
        perlin_batch = get_perlin_prior(args=arg_p)
        gauss_prior = gauss_batch.detach().to(device)
        jigsaw_prior = jigsaw_batch.detach().to(device)
        perlin_prior = perlin_batch.detach().to(device)

        g_kd, deltas_t = build_kd(gauss_batch, gauss_prior, delta, num_copies, device)
        j_kd, _ = build_kd(jigsaw_batch, jigsaw_prior, delta, num_copies, device)
        p_kd, _ = build_kd(perlin_batch, perlin_prior, delta, num_copies, device)

        delta_near = torch.clamp(delta - args.neighbor_step * prev_grad.sign(), xi_min, xi_max)
        d_near_tile = delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

        with torch.no_grad():
            ac_g = kd_loss(model(g_kd + deltas_t), model(g_kd), T=arg_g.temper)
            ac_j = kd_loss(model(j_kd + deltas_t), model(j_kd), T=arg_j.temper)
            ac_p = kd_loss(model(p_kd + deltas_t), model(p_kd), T=arg_p.temper)
            ac_gn = kd_loss(model(g_kd + d_near_tile), model(g_kd), T=arg_g.temper)
            ac_jn = kd_loss(model(j_kd + d_near_tile), model(j_kd), T=arg_j.temper)
            ac_pn = kd_loss(model(p_kd + d_near_tile), model(p_kd), T=arg_p.temper)

        from PSP_UAP_HPSR import compute_prior_weights
        weights, weights_near = compute_prior_weights(ac_g, ac_j, ac_p, ac_gn, ac_jn, ac_pn, sharpness=args.sharpness)

        args_list = [arg_g, arg_j, arg_p]
        # Training loss
        def L(d, priors, w):
            d_exp = d.repeat(priors[0].shape[0], 1, 1, 1)
            model.zero_grad()
            gl = l2_layer_loss_weight(model, priors[0] + d_exp, priors[0], args_list[0], num_copies, device)
            jl = l2_layer_loss_weight(model, priors[1] + d_exp, priors[1], args_list[1], num_copies, device)
            pl = l2_layer_loss_weight(model, priors[2] + d_exp, priors[2], args_list[2], num_copies, device)
            return gl * w["gauss"] + jl * w["jigsaw"] + pl * w["perlin"]

        loss_base = L(delta, (g_kd, j_kd, p_kd), weights)
        loss_near = L(delta_near, (g_kd, j_kd, p_kd), weights_near)
        loss_total = loss_base + args.alpha * torch.norm(loss_base - loss_near, 2)
        loss_total.backward()

        prev_grad = delta.grad.clone().detach()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        # Saturation + FR check
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = abs(sat - sat_prev)
        sat_prev = sat
        if sat_change < sat_threshold and sat > sat_min:
            sat_should_rescale = True
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            curr_fr = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            pbar.set_postfix({"FR": f"{curr_fr*100:.1f}%"})
            if curr_fr > best_fr:
                best_fr = curr_fr
                iter_since_last_best = 0
            else:
                iter_since_last_best += 1
            if iter_since_last_best >= args.patience_interval:
                print(f"Early stop at iter {i}")
                break
        if sat_should_rescale:
            with torch.no_grad():
                delta.data = delta.data / 2 if iter_since_last_best < args.patience_interval - 1 else delta.data * 0.8
            sat_should_rescale = False

        # ===== Lanczos every 100 iters (use fixed prior library) =====
        if i % 100 == 0:
            lm_set = []
            for ps, (gk, jk, pk, al) in enumerate(prior_lib):
                lm = compute_lambda_max(model, delta, gk, jk, pk, equal_w, al, num_copies, device, args.lanczos_steps, args.seed + ps, args.alpha, args.neighbor_step, args.epsilon)
                lm_set.append(lm)
                torch.cuda.empty_cache()
            results.append((i, lm_set))
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([i] + lm_set)

        del g_kd, j_kd, p_kd, gauss_batch, jigsaw_batch, perlin_batch
        torch.cuda.empty_cache()

    # ============ Summary ============
    n = len(results)
    if n == 0:
        print("No results."); return

    groups = {"Early": results[:n//3], "Mid": results[n//3:2*n//3], "Late": results[2*n//3:]}

    def stage_med_iqr(rows):
        vals = [v for _, s in rows for v in s]
        m = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        return m, iqr

    print(f"\n{'='*70}")
    print(f"HPSR λ_max of L_total  |  {args.surrogate_model}  |  α={args.alpha}  |  {n} checkpoints")
    print(f"{'='*70}")
    print(f"{'Stage':<10} {'λ_max (med)':>14} {'IQR':>12}")
    print("-" * 40)

    e_m, e_i = stage_med_iqr(groups["Early"])
    m_m, m_i = stage_med_iqr(groups["Mid"])
    l_m, l_i = stage_med_iqr(groups["Late"])
    print(f"{'Early':<10} {e_m:>14.4f} {e_i:>12.4f}")
    print(f"{'Mid':<10}   {m_m:>14.4f} {m_i:>12.4f}")
    print(f"{'Late':<10}  {l_m:>14.4f} {l_i:>12.4f}")

    delta_lm = l_m - e_m
    trend = "FLATTENING" if delta_lm < 0 else ("SHARPENING" if delta_lm > 0 else "FLAT")
    print(f"\n  Late - Early = {delta_lm:+.4f}  =>  {trend}")
    print(f"\n[Saved] {csv_path}")


if __name__ == "__main__":
    main()
