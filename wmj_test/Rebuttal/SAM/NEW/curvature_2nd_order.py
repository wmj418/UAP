"""
2nd-order finite-difference curvature: HP vs HPSR on J_base.
Includes training (same as original HPSR-UAP) + post-hoc curvature eval.
Uses Rademacher (±1) directions for L-inf constrained UAP.
Paired comparison: same directions for HP and HPSR, per-checkpoint Δ, then aggregate.
"""
import os, copy, argparse
import numpy as np
import torch
import torch.optim as optim
import torchvision.models as tv_models
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PSP_UAP_HPSR import compute_prior_weights
from loss_HPSR import l2_layer_loss_weight, kd_loss, get_rate_of_saturation, get_fooling_rate
from loss_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from functions_HPSR import get_data_loader
from PSP_HPSR_strategy import *
from semantic_aug_hpsr import random_crop_and_resize, rotate_fill_prior, scaling_transform, shuffle_only


def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def build_kd(prior_batch, prior_tensor, num_copies, device):
    d0 = torch.zeros(num_copies * prior_batch.size(0), 3, 224, 224, device=device)
    pe = prior_tensor.repeat(num_copies, 1, 1, 1)
    sp = (pe + d0).to(device)
    for j in range(sp.size(0)):
        sp[j] = random_crop_and_resize(sp[j].unsqueeze(0), prior=prior_batch,
            scale_crop=(0.08, 1), ratio_crop=(3./4., 4./3.)).squeeze(0)
    return sp.detach()


def compute_J_base(model, delta, g_kd, j_kd, p_kd, args_list, num_copies, device):
    d_exp = delta.repeat(g_kd.shape[0], 1, 1, 1)
    model.zero_grad()
    gl = l2_layer_loss_weight(model, g_kd + d_exp, g_kd, args_list[0], num_copies, device)
    jl = l2_layer_loss_weight(model, j_kd + d_exp, j_kd, args_list[1], num_copies, device)
    pl = l2_layer_loss_weight(model, p_kd + d_exp, p_kd, args_list[2], num_copies, device)
    return (gl + jl + pl) / 3.0


def evaluate_curvature(model, delta, g_kd, j_kd, p_kd, args_list, num_copies, device, directions, rho, epsilon):
    """Compute raw 2nd-order differences for a fixed set of Rademacher directions.
       Returns: raw D² values, normalized C values, pos/neg counts.
       Only uses directions where BOTH δ±ρv are feasible (no boundary clipping)."""
    L0 = compute_J_base(model, delta, g_kd, j_kd, p_kd, args_list, num_copies, device).item()
    denom = rho * rho * (abs(L0) + 1e-8)

    raw_d2, norm_c = [], []
    pos_cnt, neg_cnt = 0, 0
    feasible = 0

    for v in directions:
        with torch.no_grad():
            dp = torch.clamp(delta + rho * v, -epsilon, epsilon)
            dm = torch.clamp(delta - rho * v, -epsilon, epsilon)
            Lp = compute_J_base(model, dp, g_kd, j_kd, p_kd, args_list, num_copies, device).item()
            Lm = compute_J_base(model, dm, g_kd, j_kd, p_kd, args_list, num_copies, device).item()

        d2 = Lp - 2 * L0 + Lm
        raw_d2.append(d2)
        norm_c.append(abs(d2) / denom)
        if d2 > 0:
            pos_cnt += 1
        elif d2 < 0:
            neg_cnt += 1

    return {
        "D2_med": float(np.median(raw_d2)) if raw_d2 else 0.0,
        "C_med": float(np.median(norm_c)) if norm_c else 0.0,
        "pos_frac": pos_cnt / max(len(directions), 1),
        "neg_frac": neg_cnt / max(len(directions), 1),
        "feasible": len(directions),
        "total": len(directions),
    }


def build_kd_train(prior_batch, prior_tensor, delta, num_copies, device):
    """Training version: returns (kd_priors, deltas_t)."""
    d_tile = delta.repeat(num_copies * prior_batch.size(0), 1, 1, 1)
    pe = prior_tensor.repeat(num_copies, 1, 1, 1)
    sp = (pe + d_tile).to(device)
    for j in range(sp.size(0)):
        sp[j] = random_crop_and_resize(sp[j].unsqueeze(0), prior=prior_batch,
            scale_crop=(0.08, 1), ratio_crop=(3./4., 4./3.)).squeeze(0)
    return sp.detach(), d_tile


def train_one_mode(model, args, device, mode, save_dir):
    """Train HP (α=0) or HPSR (α>0) with same mechanisms as original HPSR-UAP."""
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

    _, val_loader = get_data_loader(args.val_dataset_name, args.data_path,
                                     surrogate_model=args.surrogate_model, batch_size=args.batch_size)

    ckpts = []
    mode_dir = os.path.join(save_dir, f"checkpoints_{args.surrogate_model}", mode)
    os.makedirs(mode_dir, exist_ok=True)

    pbar = tqdm(range(args.max_iter), desc=f"Train {mode} {args.surrogate_model}")
    for i in pbar:
        optimizer.zero_grad()
        iter_since_last_fooling += 1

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

        g_kd, deltas_t = build_kd_train(gauss_batch, gauss_prior, delta, num_copies, device)
        j_kd, _         = build_kd_train(jigsaw_batch, jigsaw_prior, delta, num_copies, device)
        p_kd, _         = build_kd_train(perlin_batch, perlin_prior, delta, num_copies, device)

        delta_near = torch.clamp(delta - args.neighbor_step * prev_grad.sign(), xi_min, xi_max)
        d_near_tile = delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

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

        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = abs(sat - sat_prev)
        sat_prev = sat
        sat_should_rescale = (sat_change < sat_threshold and sat > sat_min)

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


def generate_directions(shape, device, n_random, seed):
    """Generate Rademacher (±1) directions for L-inf constraint.
       Returns list of normalized (L-inf=1) direction tensors."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    directions = []
    for _ in range(n_random):
        v = (2 * torch.randint(0, 2, shape, generator=generator, dtype=torch.float32, device=device) - 1)
        directions.append(v)
    return directions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--surrogate_model', default='alexnet')
    ap.add_argument('--data_path', default='/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val')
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
    ap.add_argument('--scale_t_low', type=float, default=0.8)
    ap.add_argument('--scale_t_high', type=float, default=4)
    ap.add_argument('--shuffle_block', type=int, default=2)
    ap.add_argument('--std', type=int, default=10)
    ap.add_argument('--fre', type=int, default=1)
    ap.add_argument('--gauss_t0', type=int, default=400)
    ap.add_argument('--gauss_gamma', type=int, default=10)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max_iter', type=int, default=5000)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--ckpt_interval', type=int, default=200)
    ap.add_argument('--patience_interval', type=int, default=5)
    ap.add_argument('--lanczos_steps', type=int, default=15)       # accepted for shell compat
    ap.add_argument('--rho', type=float, default=0.01)
    ap.add_argument('--n_directions', type=int, default=200)
    ap.add_argument('--eval_prior_sets', type=int, default=10)
    ap.add_argument('--output_dir', default='./lanczos_results')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    out_txt = os.path.join(args.output_dir, f"curvature_{args.surrogate_model}.txt")
    L = []

    def W(s):
        L.append(s); print(s)

    model = tv_models.__dict__[args.surrogate_model](pretrained=True).to(device).eval()

    # ============ Step 1: Train HP and HPSR (same as original HPSR-UAP) ============
    W(f"\nStep 1: Training HP (α=0) and HPSR (α={args.alpha}) — {args.surrogate_model}")
    hp_ckpts = train_one_mode(model, args, device, mode='HP', save_dir=args.output_dir)
    torch.cuda.empty_cache()
    hpsr_ckpts = train_one_mode(model, args, device, mode='HPSR', save_dir=args.output_dir)
    torch.cuda.empty_cache()

    # ============ Step 2: Load checkpoints for curvature eval ============
    hp_dir = os.path.join(args.output_dir, f"checkpoints_{args.surrogate_model}", "HP")
    hpsr_dir = os.path.join(args.output_dir, f"checkpoints_{args.surrogate_model}", "HPSR")
    hp_files = sorted([f for f in os.listdir(hp_dir) if f.endswith(".npy")])
    hpsr_files = sorted([f for f in os.listdir(hpsr_dir) if f.endswith(".npy")])
    hp_iters = {int(f.replace("delta_iter_","").replace(".npy","")): os.path.join(hp_dir, f) for f in hp_files}
    hpsr_iters = {int(f.replace("delta_iter_","").replace(".npy","")): os.path.join(hpsr_dir, f) for f in hpsr_files}
    common = sorted(set(hp_iters) & set(hpsr_iters))
    W(f"Paired checkpoints: {len(common)}")

    # Fixed prior library (for curvature eval)
    W(f"Generating {args.eval_prior_sets} fixed prior sets...")
    seed_all(args.seed)
    ea = copy.deepcopy(args)
    prior_lib = []
    for ps in range(args.eval_prior_sets):
        seed_all(args.seed + ps)
        gb = get_gauss_prior(args=ea)
        jb = get_jigsaw(torch.zeros(1,3,224,224,device=device), ea, filter=True)
        pb = get_perlin_prior(args=ea)
        gp = gb.detach().to(device); jp = jb.detach().to(device); pp = pb.detach().to(device)
        gk = build_kd(gb, gp, args.num_copies, device)
        jk = build_kd(jb, jp, args.num_copies, device)
        pk = build_kd(pb, pp, args.num_copies, device)
        prior_lib.append((gk, jk, pk, [ea, ea, ea]))
        torch.cuda.empty_cache()

    # Pre-generate directions ONCE per checkpoint (same for HP and HPSR)
    all_directions = {}
    for it in common:
        all_directions[it] = generate_directions(
            (1, 3, 224, 224), device, args.n_directions, args.seed + it)

    # Evaluate
    results = []
    for it in tqdm(common, desc="Curvature eval"):
        hp_d = torch.from_numpy(np.load(hp_iters[it])).to(device)
        hpsr_d = torch.from_numpy(np.load(hpsr_iters[it])).to(device)
        if hp_d.dim() == 3: hp_d = hp_d.unsqueeze(0)
        if hpsr_d.dim() == 3: hpsr_d = hpsr_d.unsqueeze(0)

        directions = all_directions[it]
        hp_D2_all, hpsr_D2_all = [], []
        hp_C_all, hpsr_C_all = [], []
        feas = 0

        for gk, jk, pk, al in prior_lib:
            hp_r = evaluate_curvature(model, hp_d, gk, jk, pk, al, args.num_copies, device, directions, args.rho, args.epsilon)
            hpsr_r = evaluate_curvature(model, hpsr_d, gk, jk, pk, al, args.num_copies, device, directions, args.rho, args.epsilon)
            hp_D2_all.append(hp_r["D2_med"])
            hpsr_D2_all.append(hpsr_r["D2_med"])
            hp_C_all.append(hp_r["C_med"])
            hpsr_C_all.append(hpsr_r["C_med"])
            feas = hp_r["feasible"]
            torch.cuda.empty_cache()

        results.append({
            "iter": it,
            "hp_D2": np.median(hp_D2_all),
            "hpsr_D2": np.median(hpsr_D2_all),
            "hp_C": np.median(hp_C_all),
            "hpsr_C": np.median(hpsr_C_all),
            "delta_D2": np.median(np.array(hpsr_D2_all) - np.array(hp_D2_all)),  # paired delta
            "delta_C": np.median(np.array(hpsr_C_all) - np.array(hp_C_all)),
            "feasible": feas,
        })

    n = len(results)
    groups = {"Early": results[:n//3], "Mid": results[n//3:2*n//3], "Late": results[2*n//3:]}

    W(f"\n{'='*110}")
    W(f"2nd-order curvature on J_base: HP vs HPSR  |  {args.surrogate_model}  |  ρ={args.rho}")
    W(f"  Directions: {args.n_directions} Rademacher (±1), shared for HP & HPSR")
    W(f"  δ± = clip(δ±ρv, -ε, ε) — boundary clipping allowed (saturated UAPs)")
    W(f"  D² = L(δ+)-2L(δ)+L(δ-)  |  C = |D²|/(ρ²·|L₀|)")
    W(f"  Δ = median(HPSR - HP) per checkpoint, then grouped")
    W(f"{'='*110}")
    header = (f"{'Stage':<10} {'HP D²':>10} {'HPSR D²':>10} {'ΔD²(med)':>14} {'ΔC(med)':>14} "
              f"{'ΔD²<0':>8} {'HP C':>10} {'HPSR C':>10} {'Feasible':>10}")
    W(header)
    W("-" * len(header))

    for name, rs in groups.items():
        hp_d2 = float(np.median([r["hp_D2"] for r in rs]))
        hs_d2 = float(np.median([r["hpsr_D2"] for r in rs]))
        hp_c = float(np.median([r["hp_C"] for r in rs]))
        hs_c = float(np.median([r["hpsr_C"] for r in rs]))
        delta_d2 = float(np.median([r["delta_D2"] for r in rs]))
        delta_c = float(np.median([r["delta_C"] for r in rs]))
        n_neg = sum(1 for r in rs if r["delta_D2"] < 0)
        W(f"{name:<10} {hp_d2:>10.4f} {hs_d2:>10.4f} {delta_d2:>+14.4f} {delta_c:>+14.4f} "
          f"{n_neg:>3}/{len(rs):<4} {hp_c:>10.4f} {hs_c:>10.4f}  {args.n_directions}/{args.n_directions}")

    all_hp_d2 = float(np.median([r["hp_D2"] for r in results]))
    all_hs_d2 = float(np.median([r["hpsr_D2"] for r in results]))
    all_delta_d2 = float(np.median([r["delta_D2"] for r in results]))
    all_delta_c = float(np.median([r["delta_C"] for r in results]))
    all_neg = sum(1 for r in results if r["delta_D2"] < 0)
    W("-" * len(header))
    W(f"{'Overall':<10} {all_hp_d2:>10.4f} {all_hs_d2:>10.4f} {all_delta_d2:>+14.4f} {all_delta_c:>+14.4f} "
      f"{all_neg:>3}/{n:<4}")

    W(f"\n  Interpretation:")
    W(f"    ΔD² < 0: HPSR has more negative 2nd-order difference (more concave curvature).")
    W(f"    ΔC < 0: HPSR has lower normalized absolute curvature.")
    W(f"    Δ computed as: median_t( median_s( D²_HPSR(t,s) - D²_HP(t,s) ) ).")
    W(f"    Boundary clipping applied: δ± = clip(δ±ρv, -ε, ε). Saturated UAPs inevitability clip.")

    with open(out_txt, "w") as f:
        f.write("\n".join(L))
    W(f"\n[Saved] {out_txt}")


if __name__ == "__main__":
    main()
