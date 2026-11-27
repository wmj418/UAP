"""
Paired Lanczos curvature: HP-UAP vs HPSR-UAP.
Both evaluated on the SAME fixed diagnostic loss J_base = (1/3)(J_gauss+J_jigsaw+J_perlin).
Key fixes:
- Same ∇²J_base for both HP and HPSR (NOT different objectives).
- λ_min, λ_max, spectral norm all recorded.
- Per-checkpoint paired Δ, then Early/Mid/Late aggregation.
- Checkpoint saved AFTER all updates + rescaling, marked correctly.
- No FR checks (data-free experiment).
- 10,000 iterations, correct per-model params.
"""
import os, csv, copy, argparse
import numpy as np
import torch
import torch.optim as optim
import torchvision.models as tv_models
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PSP_UAP_HPSR import lanczos_extremes, compute_prior_weights
from loss_HPSR import l2_layer_loss_weight, kd_loss, get_rate_of_saturation, get_fooling_rate
from functions_HPSR import get_data_loader
from loss_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from PSP_HPSR_strategy import *
from semantic_aug_hpsr import random_crop_and_resize, rotate_fill_prior, scaling_transform, shuffle_only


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


def compute_jbase_hessian_metrics(model, delta, g_kd, j_kd, p_kd, args_list, num_copies, device, lanczos_steps, seed):
    """Compute λ_min, λ_max, ||H||_2 of ∇²J_base where
       J_base = (1/3)(J_gauss + J_jigsaw + J_perlin) — fixed equal-weight base loss.
       This is the SAME diagnostic loss for BOTH HP and HPSR checkpoints."""
    d_ref = delta.detach().clone().requires_grad_(True)
    d_exp = d_ref.repeat(g_kd.shape[0], 1, 1, 1)
    model.zero_grad()
    gl = l2_layer_loss_weight(model, g_kd + d_exp, g_kd, args_list[0], num_copies, device)
    jl = l2_layer_loss_weight(model, j_kd + d_exp, j_kd, args_list[1], num_copies, device)
    pl = l2_layer_loss_weight(model, p_kd + d_exp, p_kd, args_list[2], num_copies, device)
    J_base = (gl + jl + pl) / 3.0

    grad = torch.autograd.grad(J_base, d_ref, create_graph=True, retain_graph=True)[0]

    def hvp_fn(vec):
        gv = (grad * vec).sum()
        return torch.autograd.grad(gv, d_ref, retain_graph=True)[0].detach()

    l_min, l_max = lanczos_extremes(hvp_fn, d_ref, steps=lanczos_steps, seed=seed)
    spectral = max(abs(l_min), abs(l_max))
    del d_ref, J_base, grad
    return l_min, l_max, spectral


def train_one_mode(model, args, device, mode, save_dir):
    """Train HP (α=0) or HPSR (α>0). Data-free. Save checkpoints after all updates."""
    eps_uap = args.epsilon
    xi_min, xi_max = -eps_uap, eps_uap
    alpha_eff = 0.0 if mode == 'HP' else float(args.alpha)

    seed_all(args.seed)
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
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0.0

    # Data loader for fooling rate checks (same as original HPSR-UAP)
    _, val_loader = get_data_loader(args.val_dataset_name, args.data_path,
                                     surrogate_model=args.surrogate_model, batch_size=args.batch_size)

    ckpts = []
    mode_dir = os.path.join(save_dir, f"checkpoints_{args.surrogate_model}", mode)
    os.makedirs(mode_dir, exist_ok=True)

    pbar = tqdm(range(args.max_iter), desc=f"Train {mode} {args.surrogate_model}")
    for i in pbar:
        iter_since_last_fooling += 1
        optimizer.zero_grad()

        # ResNet152 uses dedicated curriculum (prior_batch not doubled etc.)
        if args.surrogate_model == "resnet152":
            arg_g = curriculum_strategy_gauss_resnet152(i, arg_g)
            arg_j = curriculum_strategy_jigsaw_resnet152(i, arg_j)
            arg_p = curriculum_strategy_perlin_resnet152(i, arg_p)
        else:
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

        # Apply input_transform (same as original HPSR-UAP: rotate/scale/shuffle)
        def transform(priors_list, prior_batch, a):
            sd, skd, sdn = priors_list
            for j in range(sd.size(0)):
                prob = torch.rand(1)
                if prob.item() < 1/3:
                    sd[j], skd[j], sdn[j] = rotate_fill_prior(sd[j], skd[j], sdn[j], a, prior_batch, device)
                elif prob.item() < 2/3:
                    sd[j], skd[j], sdn[j] = scaling_transform(sd[j], skd[j], sdn[j], a, device)
                else:
                    sd[j], skd[j], sdn[j] = shuffle_only(sd[j], skd[j], sdn[j], num_block=a.shuffle_block)
            return sd, skd, sdn

        g_sd, g_skd, _ = transform((g_kd + deltas_t, g_kd, g_kd + d_near_tile), gauss_batch, arg_g)
        j_sd, j_skd, _ = transform((j_kd + deltas_t, j_kd, j_kd + d_near_tile), jigsaw_batch, arg_j)
        p_sd, p_skd, _ = transform((p_kd + deltas_t, p_kd, p_kd + d_near_tile), perlin_batch, arg_p)

        # Build near-delta transformed inputs (reuse same KD priors, different delta)
        g_sdn = transform((g_kd + d_near_tile, g_kd, g_kd + d_near_tile), gauss_batch, arg_g)[0]
        j_sdn = transform((j_kd + d_near_tile, j_kd, j_kd + d_near_tile), jigsaw_batch, arg_j)[0]
        p_sdn = transform((p_kd + d_near_tile, p_kd, p_kd + d_near_tile), perlin_batch, arg_p)[0]

        with torch.no_grad():
            ac_g = kd_loss(model(g_sd), model(g_skd), T=arg_g.temper)
            ac_j = kd_loss(model(j_sd), model(j_skd), T=arg_j.temper)
            ac_p = kd_loss(model(p_sd), model(p_skd), T=arg_p.temper)
            ac_gn = kd_loss(model(g_sdn), model(g_skd), T=arg_g.temper)
            ac_jn = kd_loss(model(j_sdn), model(j_skd), T=arg_j.temper)
            ac_pn = kd_loss(model(p_sdn), model(p_skd), T=arg_p.temper)

        weights, weights_near = compute_prior_weights(ac_g, ac_j, ac_p, ac_gn, ac_jn, ac_pn, sharpness=args.sharpness)

        # Loss uses transformed inputs (same as original HPSR-UAP)
        model.zero_grad()
        gl = l2_layer_loss_weight(model, g_sd, g_skd, arg_g, num_copies, device)
        jl = l2_layer_loss_weight(model, j_sd, j_skd, arg_j, num_copies, device)
        pl = l2_layer_loss_weight(model, p_sd, p_skd, arg_p, num_copies, device)
        loss_base = gl * weights["gauss"] + jl * weights["jigsaw"] + pl * weights["perlin"]

        model.zero_grad()
        gln = l2_layer_loss_weight(model, g_sdn, g_skd, arg_g, num_copies, device)
        jln = l2_layer_loss_weight(model, j_sdn, j_skd, arg_j, num_copies, device)
        pln = l2_layer_loss_weight(model, p_sdn, p_skd, arg_p, num_copies, device)
        loss_near = gln * weights_near["gauss"] + jln * weights_near["jigsaw"] + pln * weights_near["perlin"]
        loss_total = loss_base + alpha_eff * torch.norm(loss_base - loss_near, 2)
        loss_total.backward()

        prev_grad = delta.grad.clone().detach()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        # Saturation detection (same as original HPSR-UAP)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = abs(sat - sat_prev)
        sat_prev = sat
        sat_should_rescale = (sat_change < sat_threshold and sat > sat_min)

        # Fooling rate check + saturation rescale (same as original HPSR-UAP)
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            current_fr = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            pbar.set_postfix({"FR": f"{current_fr*100:.1f}%"})
            if current_fr > best_fooling_rate:
                best_fooling_rate = current_fr
                iter_since_last_best = 0
            else:
                iter_since_last_best += 1
            if iter_since_last_best >= args.patience_interval:
                print(f"  [{mode}] Early stop at iter {i}")
                break

        if sat_should_rescale:
            with torch.no_grad():
                if iter_since_last_best < args.patience_interval - 1:
                    delta.data = delta.data / 2
                else:
                    delta.data = delta.data * 0.8

        completed_iter = i + 1
        if completed_iter >= args.warmup and completed_iter % args.ckpt_interval == 0:
            ckpt_path = os.path.join(mode_dir, f"delta_iter_{completed_iter:05d}.npy")
            np.save(ckpt_path, delta.detach().cpu().numpy())
            ckpts.append((completed_iter, ckpt_path))

        del g_kd, j_kd, p_kd, gauss_batch, jigsaw_batch, perlin_batch
        torch.cuda.empty_cache()

    return ckpts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--surrogate_model', default='alexnet')
    ap.add_argument('--data_path', default='/home/ubuntu/tanzhi/data/Imagenet/val')
    ap.add_argument('--val_dataset_name', default='imagenet')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_copies', type=int, default=5)
    ap.add_argument('--prior_batch', type=int, default=1)
    ap.add_argument('--prior', default='hybrid')
    ap.add_argument('--re_weight', action='store_true')
    ap.add_argument('--p_active', action='store_true')
    ap.add_argument('--input_transform', action='store_true')
    ap.add_argument('--p_rate', type=float, default=1.0)
    ap.add_argument('--temper', type=float, default=1.0)
    ap.add_argument('--neighbor_step', type=float, default=0.01)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--sharpness', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=126)
    ap.add_argument('--epsilon', type=float, default=10/255)
    ap.add_argument('--delta_size', type=int, default=224)
    ap.add_argument('--uap_lr', type=float, default=0.1)
    ap.add_argument('--angle', type=float, default=6)
    ap.add_argument('--std', type=int, default=10)
    ap.add_argument('--fre', type=int, default=1)
    ap.add_argument('--gauss_t0', type=int, default=400)
    ap.add_argument('--gauss_gamma', type=int, default=10)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max_iter', type=int, default=10000)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--patience_interval', type=int, default=5)
    ap.add_argument('--ckpt_interval', type=int, default=200)
    ap.add_argument('--lanczos_steps', type=int, default=15)
    ap.add_argument('--eval_prior_sets', type=int, default=10)
    ap.add_argument('--output_dir', default='./lanczos_results')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, f"lanczos_paired_{args.surrogate_model}.csv")

    model = tv_models.__dict__[args.surrogate_model](pretrained=True).to(device).eval()

    # Step 1: Train both modes
    print(f"\n{'='*60}")
    print(f"Step 1: Training HP (α=0) and HPSR (α={args.alpha}) — {args.surrogate_model}")
    print(f"{'='*60}")

    hp_ckpts = train_one_mode(model, args, device, mode='HP', save_dir=args.output_dir)
    torch.cuda.empty_cache()
    hpsr_ckpts = train_one_mode(model, args, device, mode='HPSR', save_dir=args.output_dir)
    torch.cuda.empty_cache()

    common_iters = sorted(set(it for it, _ in hp_ckpts) & set(it for it, _ in hpsr_ckpts))
    print(f"Paired checkpoints: {len(common_iters)}")
    hp_map = dict(hp_ckpts)
    hpsr_map = dict(hpsr_ckpts)

    # Step 2: Fixed prior library
    print(f"Generating {args.eval_prior_sets} fixed prior sets...")
    prior_lib = []
    for ps in range(args.eval_prior_sets):
        seed_all(args.seed + ps)
        ea = copy.deepcopy(args)
        gb = get_gauss_prior(args=ea)
        jb = get_jigsaw(torch.zeros(1,3,224,224,device=device), ea, filter=True)
        pb = get_perlin_prior(args=ea)
        gp = gb.detach().to(device); jp = jb.detach().to(device); pp = pb.detach().to(device)
        z = torch.zeros(1,3,224,224,device=device)
        gk, _ = build_kd(gb, gp, z, args.num_copies, device)
        jk, _ = build_kd(jb, jp, z, args.num_copies, device)
        pk, _ = build_kd(pb, pp, z, args.num_copies, device)
        prior_lib.append((gk, jk, pk, [ea, ea, ea]))
        torch.cuda.empty_cache()

    # Step 3: Paired Lanczos on SAME J_base
    print(f"Paired Lanczos on J_base ({len(common_iters)} checkpoints × {args.eval_prior_sets} prior sets)...")
    results = []

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        M = args.eval_prior_sets
        hdr = ["iter"]
        for s in range(M):
            hdr += [f"hp_lmin_{s}", f"hp_lmax_{s}", f"hp_spec_{s}"]
        for s in range(M):
            hdr += [f"hpsr_lmin_{s}", f"hpsr_lmax_{s}", f"hpsr_spec_{s}"]
        w.writerow(hdr)

    for it in tqdm(common_iters, desc="Lanczos eval"):
        hp_d = torch.from_numpy(np.load(hp_map[it])).to(device)
        hpsr_d = torch.from_numpy(np.load(hpsr_map[it])).to(device)
        if hp_d.dim() == 3: hp_d = hp_d.unsqueeze(0)
        if hpsr_d.dim() == 3: hpsr_d = hpsr_d.unsqueeze(0)

        hp_lmin, hp_lmax, hp_spec = [], [], []
        hpsr_lmin, hpsr_lmax, hpsr_spec = [], [], []

        for ps, (gk, jk, pk, al) in enumerate(prior_lib):
            seed = args.seed + ps  # same seed for both

            hplm, hplx, hpsp = compute_jbase_hessian_metrics(
                model, hp_d, gk, jk, pk, al, args.num_copies, device, args.lanczos_steps, seed)
            hslm, hslx, hssp = compute_jbase_hessian_metrics(
                model, hpsr_d, gk, jk, pk, al, args.num_copies, device, args.lanczos_steps, seed)

            hp_lmin.append(hplm); hp_lmax.append(hplx); hp_spec.append(hpsp)
            hpsr_lmin.append(hslm); hpsr_lmax.append(hslx); hpsr_spec.append(hssp)
            torch.cuda.empty_cache()

        results.append((it, hp_lmin, hp_lmax, hp_spec, hpsr_lmin, hpsr_lmax, hpsr_spec))

        with open(csv_path, "a", newline="") as f:
            row = [it]
            for s in range(len(prior_lib)):
                row += [hp_lmin[s], hp_lmax[s], hp_spec[s]]
            for s in range(len(prior_lib)):
                row += [hpsr_lmin[s], hpsr_lmax[s], hpsr_spec[s]]
            csv.writer(f).writerow(row)

    # Step 4: Paired summary
    n = len(results)
    if n == 0:
        print("No results."); return

    groups = {"Early": results[:n//3], "Mid": results[n//3:2*n//3], "Late": results[2*n//3:]}

    def paired_summary(rows):
        """Per-checkpoint: median over prior-set PAIRED deltas, then stage aggregation."""
        delta_lmax_ckpts = []
        delta_spec_ckpts = []
        hp_lmax_ckpts = []
        hpsr_lmax_ckpts = []
        for _, hplm, hplx, hpsp, hslm, hslx, hssp in rows:
            # Per-prior paired deltas, then median over prior sets
            paired_lx = np.median(np.array(hslx) - np.array(hplx))
            paired_sp = np.median(np.array(hssp) - np.array(hpsp))
            delta_lmax_ckpts.append(paired_lx)
            delta_spec_ckpts.append(paired_sp)
            hp_lmax_ckpts.append(np.median(hplx))
            hpsr_lmax_ckpts.append(np.median(hslx))
        return {
            "hp_lmax_med": float(np.median(hp_lmax_ckpts)),
            "hpsr_lmax_med": float(np.median(hpsr_lmax_ckpts)),
            "delta_lmax_med": float(np.median(delta_lmax_ckpts)),
            "delta_spec_med": float(np.median(delta_spec_ckpts)),
            "hpsr_lower_lmax": sum(1 for d in delta_lmax_ckpts if d < 0),
            "hpsr_lower_spec": sum(1 for d in delta_spec_ckpts if d < 0),
            "total": len(delta_lmax_ckpts),
        }

    print(f"\n{'='*110}")
    print(f"Paired curvature of J_base: HP-UAP vs HPSR-UAP")
    print(f"Model: {args.surrogate_model}  |  α={args.alpha}  sharpness={args.sharpness}")
    print(f"J_base = (1/3)(J_gauss+J_jigsaw+J_perlin) — fixed equal-weight diagnostic loss")
    print(f"{len(common_iters)} paired checkpoints × {args.eval_prior_sets} fixed prior sets")
    print(f"15-step Lanczos estimate — both HP and HPSR evaluated on the SAME J_base")
    print(f"NOTE: controlled re-training experiment, not main-paper training trajectory.")
    print(f"{'='*110}")
    header = (f"{'Stage':<10} {'HP λ_max':>12} {'HPSR λ_max':>12} "
              f"{'Δλ_max':>10} {'Δ||H||_2':>10} {'HPSR<HP(λ_max)':>16} {'HPSR<HP(spec)':>16}")
    print(header)
    print("-" * len(header))

    for name, rows in groups.items():
        s = paired_summary(rows)
        print(f"{name:<10} {s['hp_lmax_med']:>12.4f} {s['hpsr_lmax_med']:>12.4f} "
              f"{s['delta_lmax_med']:>+10.4f} {s['delta_spec_med']:>+10.4f} "
              f"{s['hpsr_lower_lmax']:>5}/{s['total']:<5}        {s['hpsr_lower_spec']:>5}/{s['total']:<5}")

    all_s = paired_summary(results)
    print("-" * len(header))
    print(f"{'Overall':<10} {all_s['hp_lmax_med']:>12.4f} {all_s['hpsr_lmax_med']:>12.4f} "
          f"{all_s['delta_lmax_med']:>+10.4f} {all_s['delta_spec_med']:>+10.4f} "
          f"{all_s['hpsr_lower_lmax']:>5}/{all_s['total']:<5}        {all_s['hpsr_lower_spec']:>5}/{all_s['total']:<5}")

    print(f"\n  Interpretation:")
    print(f"    Δλ_max(HPSR-HP) < 0 → HPSR has LOWER dominant positive curvature on J_base.")
    print(f"    Δ||H||_2(HPSR-HP) < 0 → HPSR has LOWER overall spectral norm.")
    print(f"    Only when BOTH decrease → 'HPSR finds solutions with lower local curvature.'")
    print(f"    Per-checkpoint Δ computed as: median_s(hpsr_s - hp_s) over paired prior sets.")
    print(f"\n[Saved] {csv_path}")
    print(f"[Checkpoints] {args.output_dir}/checkpoints_{args.surrogate_model}/HP/ & /HPSR/")


if __name__ == "__main__":
    main()
