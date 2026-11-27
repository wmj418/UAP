"""
PGD-based neighborhood sharpness + FR stability: HP vs HPSR (final UAPs).
Matches naming: PSPUAP_HPSR_{temper}_{angle}_{ncopies}_{model}_dataset=imagenet_p_rate={pr}_seed={seed}_prior=hybrid_{sharpness}_{alpha}_{input_transform}.npy
"""
import argparse, os, glob, re, csv
import numpy as np
import torch
import torchvision.models as tv_models
from tqdm import tqdm
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Must match training env: torch hub cache location
import torch.hub
torch.hub.set_dir('/home/ubuntu/tanzhi/TRMUAP-main/TorchHub')
from PSP_UAP_HPSR import psp_uap, compute_prior_weights, lanczos_extremes
from loss_HPSR import l2_layer_loss_weight, l2_layer_loss, get_fooling_rate, kd_loss
from functions_HPSR import get_data_loader, prepare_for_model
from loss_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from PSP_HPSR_strategy import *
from semantic_aug_hpsr import random_crop_and_resize

PGD_STEPS = 10
PGD_LR = 0.5            # step size = rho * PGD_LR / PGD_STEPS
RHO_VALUES = [0.5/255, 1.0/255, 2.0/255, 4.0/255]
FR_SAMPLES = 1000        # images for FR evaluation

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--uap_dir', default='/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/SAM/NEW/result')
    p.add_argument('--data_path', default='/home/ubuntu/tanzhi/data/Imagenet/val')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--output', default='./sharpness_pgd_results.csv')
    p.add_argument('--device', default='cuda')
    p.add_argument('--num_copies', type=int, default=5)
    return p.parse_args()


def parse_uap_filename(fname):
    """Parse 'PSPUAP_HPSR_5.0_6_5_vgg19_dataset=imagenet_p_rate=1.0_seed=6666_prior=hybrid_4.0_0.5_True.npy'"""
    m = re.match(
        r'PSPUAP_HPSR_([\d.]+)_([\d.]+)_(\d+)_(\w+)_dataset=(\w+)_p_rate=([\d.]+)_seed=(\d+)_prior=(\w+)_([\d.]+)_([\d.]+)_(\w+)\.npy',
        fname)
    if not m:
        return None
    return {
        'temper': float(m.group(1)), 'angle': float(m.group(2)),
        'num_copies': int(m.group(3)), 'model': m.group(4),
        'dataset': m.group(5), 'p_rate': float(m.group(6)),
        'seed': int(m.group(7)), 'prior': m.group(8),
        'sharpness': float(m.group(9)), 'alpha': float(m.group(10)),
        'input_transform': m.group(11) == 'True',
    }


def load_uap(path, device):
    uap = np.load(path).astype(np.float32)
    uap = torch.from_numpy(uap).to(device)
    if uap.dim() == 3:
        uap = uap.unsqueeze(0)
    return uap


def project_linf(x, center, rho, eps=10/255):
    delta = x - center
    delta = torch.clamp(delta, -rho, rho)
    return torch.clamp(center + delta, -eps, eps)


def compute_weighted_loss(model, delta, args, num_copies, device, priors_kd, weights):
    g_kd, j_kd, p_kd = priors_kd['gauss'], priors_kd['jigsaw'], priors_kd['perlin']
    d = delta.repeat(g_kd.shape[0], 1, 1, 1)
    gl = l2_layer_loss_weight(model, g_kd + d, g_kd, args, num_copies, device)
    jl = l2_layer_loss_weight(model, j_kd + d, j_kd, args, num_copies, device)
    pl = l2_layer_loss_weight(model, p_kd + d, p_kd, args, num_copies, device)
    return gl * weights["gauss"] + jl * weights["jigsaw"] + pl * weights["perlin"]


def pgd_sharpness(model, delta_init, args, num_copies, device, priors_kd, weights, rho, steps):
    delta = delta_init.clone().detach().requires_grad_(True)
    step_size = rho / steps * 2.0
    worst = -float('inf')
    for _ in range(steps):
        loss = compute_weighted_loss(model, delta, args, num_copies, device, priors_kd, weights)
        if loss.item() > worst:
            worst = loss.item()
        grad = torch.autograd.grad(loss, delta)[0]
        delta = delta + step_size * grad.sign()
        delta = project_linf(delta, delta_init, rho)
        delta = delta.detach().requires_grad_(True)
    with torch.no_grad():
        final = compute_weighted_loss(model, delta, args, num_copies, device, priors_kd, weights)
    return max(worst, final.item())


def generate_fixed_priors(args, device, num_copies, surrogate):
    gauss_batch = get_gauss_prior(args=args)
    jigsaw_batch = get_jigsaw(torch.zeros(1,3,224,224), args, filter=True)
    perlin_batch = get_perlin_prior(args=args)
    if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
        return None, None
    gauss_prior = gauss_batch.detach().to(device)
    jigsaw_prior = jigsaw_batch.detach().to(device)
    perlin_prior = perlin_batch.detach().to(device)
    d0 = torch.zeros(num_copies * gauss_batch.size(0), 3, 224, 224, device=device)
    def build(p, p_prior):
        pe = p_prior.repeat(num_copies, 1, 1, 1)
        sp = (pe + d0).to(device)
        for j in range(sp.size(0)):
            sp[j] = random_crop_and_resize(sp[j].unsqueeze(0), prior=p,
                scale_crop=(0.08, 1), ratio_crop=(3./4., 4./3.)).squeeze(0)
        return sp.detach()
    g_kd = build(gauss_batch, gauss_prior)
    j_kd = build(jigsaw_batch, jigsaw_prior)
    p_kd = build(perlin_batch, perlin_prior)
    with torch.no_grad():
        ac_g = l2_layer_loss(surrogate, g_kd, args, device)
        ac_j = l2_layer_loss(surrogate, j_kd, args, device)
        ac_p = l2_layer_loss(surrogate, p_kd, args, device)
    weights, _ = compute_prior_weights(ac_g, ac_j, ac_p, sharpness=args.sharpness)
    return {'gauss': g_kd, 'jigsaw': j_kd, 'perlin': p_kd}, weights


def main():
    cli = parse_args()
    device = torch.device(cli.device if torch.cuda.is_available() else 'cpu')

    # Find and index all UAP files
    uap_files = glob.glob(os.path.join(cli.uap_dir, "PSPUAP_HPSR_*.npy"))
    uap_index = defaultdict(dict)  # (model, seed) -> {alpha: path}
    for f in uap_files:
        info = parse_uap_filename(os.path.basename(f))
        if info:
            uap_index[(info['model'], info['seed'])][info['alpha']] = f

    # Find HP-HPSR pairs
    pairs = []
    for (model, seed), alphas in uap_index.items():
        if 0.0 in alphas:
            for a in alphas:
                if a > 0:
                    pairs.append((model, seed, alphas[0.0], alphas[a], a))
    if not pairs:
        print("No HP-HPSR pairs found!")
        return

    print(f"Found {len(pairs)} HP-HPSR pairs across {len(uap_index)} (model,seed) combos")

    val_loader, _ = get_data_loader('imagenet', cli.data_path, batch_size=cli.batch_size)

    base_args = argparse.Namespace(
        surrogate_model='', val_dataset_name='imagenet', delta_size=224,
        num_copies=cli.num_copies, prior_batch=1, re_weight=True, temper=5,
        sharpness=4, neighbor_step=0.01, alpha=0.0, seed=126,
        epsilon=10/255, angle=6, scale_t_low=0.8, scale_t_high=4,
        shuffle_block=2, gauss_t0=400, gauss_gamma=10, std=10, fre=1,
        prior='hybrid', p_active=True, p_rate=1.0,
    )

    rows = []
    model_cache = {}

    for model_name, seed, hp_path, hpsr_path, alpha in tqdm(pairs, desc="Evaluating"):
        if model_name not in model_cache:
            base_args.surrogate_model = model_name
            surrogate = prepare_for_model(base_args, model_name, device, initialize=True)
            surrogate.eval()
            model_cache[model_name] = surrogate
        else:
            surrogate = model_cache[model_name]

        # Fixed priors for this model
        priors_kd, weights = generate_fixed_priors(base_args, device, cli.num_copies, surrogate)
        if priors_kd is None:
            continue

        hp_uap = load_uap(hp_path, device)
        hpsr_uap = load_uap(hpsr_path, device)

        hp_center = compute_weighted_loss(surrogate, hp_uap, base_args, cli.num_copies, device, priors_kd, weights).item()
        hpsr_center = compute_weighted_loss(surrogate, hpsr_uap, base_args, cli.num_copies, device, priors_kd, weights).item()

        # FR at center
        hp_fr = get_fooling_rate(surrogate, torch.clamp(hp_uap, -10/255, 10/255), val_loader, device)
        hpsr_fr = get_fooling_rate(surrogate, torch.clamp(hpsr_uap, -10/255, 10/255), val_loader, device)

        for rho in RHO_VALUES:
            hp_worst = pgd_sharpness(surrogate, hp_uap, base_args, cli.num_copies, device, priors_kd, weights, rho, PGD_STEPS)
            hpsr_worst = pgd_sharpness(surrogate, hpsr_uap, base_args, cli.num_copies, device, priors_kd, weights, rho, PGD_STEPS)
            hp_s = hp_worst - hp_center
            hpsr_s = hpsr_worst - hpsr_center
            flatness_gain = 1.0 - hpsr_s / (hp_s + 1e-9)

            rows.append({
                'model': model_name, 'seed': seed, 'alpha': alpha, 'rho': rho,
                'hp_sharpness': hp_s, 'hpsr_sharpness': hpsr_s,
                'flatness_gain': flatness_gain,
                'hp_fr': hp_fr, 'hpsr_fr': hpsr_fr,
                'fr_delta': hpsr_fr - hp_fr,
            })

    # ---- Save ----
    if rows:
        with open(cli.output, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {cli.output}")

    # ---- Summary ----
    print("\n" + "=" * 100)
    print("SUMMARY: Median Flatness Gain (>0=HPSR flatter) and FR Delta")
    print("=" * 100)
    print(f"{'Model':<14} {'rho':>12} {'FlatGain':>10} {'FR_delta':>10} {'#pairs':>8}")
    print("-" * 65)
    models_seen = sorted(set(r['model'] for r in rows))
    for model_name in models_seen:
        for rho in RHO_VALUES:
            subs = [r for r in rows if r['model'] == model_name and abs(r['rho'] - rho) < 1e-8]
            if subs:
                fg = np.median([r['flatness_gain'] for r in subs])
                fd = np.median([r['fr_delta'] for r in subs])
                print(f"{model_name:<14} {rho:>12.6f} {fg:>10.4f} {fd:>10.4f} {len(subs):>8}")
    print("=" * 100)
    print("FlatGain > 0 => HPSR flatter; FR_delta < 0 => HPSR more stable")


if __name__ == '__main__':
    main()
