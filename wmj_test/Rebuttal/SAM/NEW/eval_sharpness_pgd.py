"""
PGD-based neighborhood sharpness + FR stability: HP vs HPSR (final UAPs).
Matches naming: PSPUAP_HPSR_{temper}_{angle}_{ncopies}_{model}_dataset=imagenet_p_rate={pr}_seed={seed}_prior=hybrid_{sharpness}_{alpha}_{input_transform}.npy
"""
import argparse, os, glob, re, csv, math, random
import numpy as np
import torch
import torchvision.models as tv_models
from tqdm import tqdm
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Must match training env: torch hub cache location
import torch.hub
torch.hub.set_dir('/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub')
from PSP_UAP_HPSR import psp_uap, compute_prior_weights, lanczos_extremes
from loss_HPSR import l2_layer_loss_weight, l2_layer_loss, get_fooling_rate, kd_loss
from functions_HPSR import get_data_loader, prepare_for_model
from loss_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from PSP_HPSR_strategy import *
from semantic_aug_hpsr import random_crop_and_resize

DEFAULT_RHO_PIXELS = "0.5,1,2,4,8"
MODEL_NEIGHBOR_STEPS = {
    "alexnet": 0.01, "vgg16": 0.01, "vgg19": 0.01,
    "resnet152": 0.005, "googlenet": 0.01,
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--uap_dir', default='/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/SAM/NEW/result')
    p.add_argument('--data_path', default='/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--output', default='./sharpness_pgd_results_v2.csv')
    p.add_argument('--device', default='cuda')
    p.add_argument('--num_copies', type=int, default=5)
    p.add_argument('--pgd_steps', type=int, default=20)
    p.add_argument('--pgd_restarts', type=int, default=10)
    p.add_argument('--pgd_step_factor', type=float, default=2.0)
    p.add_argument('--rho_values', default=DEFAULT_RHO_PIXELS,
                   help='Comma-separated L-inf radii in pixel-value units, divided by 255')
    p.add_argument('--fr_samples', type=int, default=1000)
    p.add_argument('--eval_prior_sets', type=int, default=3)
    p.add_argument('--eval_seed', type=int, default=2026)
    p.add_argument('--sharpness_tol', type=float, default=1e-12)
    p.add_argument('--models', default='', help='Comma-separated model filter, e.g. googlenet')
    return p.parse_args()


def parse_rho_values(text):
    values = []
    for token in text.split(","):
        value = float(token.strip())
        if value <= 0:
            raise ValueError("All rho values must be positive")
        values.append(value / 255.0)
    if not values:
        raise ValueError("At least one rho value is required")
    return values


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pairing_key(info):
    return (
        info["model"], info["seed"], info["dataset"], info["temper"],
        info["angle"], info["num_copies"], info["p_rate"], info["prior"],
        info["input_transform"],
    )


def limited_loader(data_loader, max_samples):
    seen = 0
    for images, labels in data_loader:
        if max_samples > 0 and seen >= max_samples:
            break
        if max_samples > 0 and seen + images.size(0) > max_samples:
            keep = max_samples - seen
            images, labels = images[:keep], labels[:keep]
        seen += images.size(0)
        yield images, labels


def evaluate_fooling_rate(model, delta, data_loader, device, max_samples):
    return get_fooling_rate(
        model,
        torch.clamp(delta, -10 / 255, 10 / 255),
        limited_loader(data_loader, max_samples),
        device,
    )


def flatness_gain_with_status(hp_sharpness, hpsr_sharpness, tolerance):
    """Return flatness_gain = 1 - hpsr/hp.
       When HP too small for ratio, report raw difference as gain proxy."""
    if hp_sharpness <= tolerance:
        if hpsr_sharpness <= tolerance:
            return 0.0, "both_near_zero"
        # HP near zero, HPSR measurable → HPSR is SHARPER → negative gain
        return hp_sharpness - hpsr_sharpness, "hp_near_zero"
    return 1.0 - hpsr_sharpness / hp_sharpness, "valid"


# Default HPSR training params per model (used when not in filename)
MODEL_DEFAULTS = {
    "alexnet":   {"sharpness": 0.5, "alpha": 1.0},
    "vgg16":     {"sharpness": 4.0, "alpha": 0.5},
    "vgg19":     {"sharpness": 1.0, "alpha": 0.5},
    "resnet152": {"sharpness": 4.0, "alpha": 1.0},
    "googlenet": {"sharpness": 1.0, "alpha": 0.5},
}

def build_eval_args(info):
    defaults = MODEL_DEFAULTS.get(info["model"], {"sharpness": 1.0, "alpha": 0.5})
    return argparse.Namespace(
        surrogate_model=info["model"],
        val_dataset_name=info["dataset"],
        delta_size=224,
        num_copies=info["num_copies"],
        prior_batch=1,
        re_weight=True,
        temper=info["temper"],
        sharpness=info.get("sharpness", defaults["sharpness"]),
        neighbor_step=MODEL_NEIGHBOR_STEPS.get(info["model"], 0.01),
        alpha=info.get("alpha", defaults["alpha"]),
        seed=info["seed"],
        epsilon=10 / 255,
        angle=info["angle"],
        scale_t_low=0.8,
        scale_t_high=4,
        shuffle_block=2,
        gauss_t0=400,
        gauss_gamma=10,
        std=10,
        fre=1,
        prior=info["prior"],
        p_active=True,
        p_rate=info["p_rate"],
        input_transform=info["input_transform"],
    )


def parse_uap_filename(fname):
    """Parse filenames:
       HP:   PSPUAP_HP_{temper}_{angle}_{ncopies}_{model}_dataset={ds}_p_rate={pr}_seed={seed}_prior={p}_{input_transform}.npy
       HPSR: PSPUAP_HPSR_{temper}_{angle}_{ncopies}_{model}_dataset={ds}_p_rate={pr}_seed={seed}_prior={p}_{input_transform}.npy
    """
    m = re.match(
        r'PSPUAP_(HP|HPSR)_([\d.]+)_([\d.]+)_(\d+)_(\w+)_dataset=(\w+)_p_rate=([\d.]+)_seed=(\d+)_prior=(\w+)_(\w+)\.npy',
        fname)
    if not m:
        return None
    return {
        'mode': m.group(1),
        'temper': float(m.group(2)), 'angle': float(m.group(3)),
        'num_copies': int(m.group(4)), 'model': m.group(5),
        'dataset': m.group(6), 'p_rate': float(m.group(7)),
        'seed': int(m.group(8)), 'prior': m.group(9),
        'input_transform': m.group(10) == 'True',
    }


def load_uap(path, device):
    uap = np.load(path).astype(np.float32)
    if uap.ndim == 4:
        if uap.shape[0] != 1:
            raise ValueError(f"Expected one UAP in {path}, got shape {uap.shape}")
        uap = uap[0]
    if uap.ndim != 3:
        raise ValueError(f"Expected CHW/HWC UAP in {path}, got shape {uap.shape}")
    if uap.shape[0] != 3 and uap.shape[-1] == 3:
        uap = np.transpose(uap, (2, 0, 1))
    if uap.shape[0] != 3:
        raise ValueError(f"Expected three UAP channels in {path}, got {uap.shape}")

    max_abs = float(np.max(np.abs(uap)))
    if max_abs > 1.0:
        uap = uap / 255.0
        max_abs = float(np.max(np.abs(uap)))
    if max_abs > 10 / 255 + 1e-4:
        raise ValueError(
            f"UAP in {path} exceeds the 10/255 constraint: max={max_abs:.6f}"
        )
    return torch.from_numpy(np.ascontiguousarray(uap)).unsqueeze(0).to(device)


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


def pgd_sharpness(
    model,
    delta_init,
    args,
    num_copies,
    device,
    priors_kd,
    weights,
    rho,
    steps,
    restarts,
    step_factor,
    generator,
):
    with torch.no_grad():
        center_loss = compute_weighted_loss(
            model, delta_init, args, num_copies, device, priors_kd, weights
        ).item()
    best_loss = center_loss
    best_delta = delta_init.clone().detach()
    step_size = rho * step_factor / steps

    for restart in range(restarts):
        if restart == 0:
            delta = delta_init.clone().detach()
        else:
            noise = (
                2.0
                * torch.rand(
                    delta_init.shape,
                    dtype=delta_init.dtype,
                    device=delta_init.device,
                    generator=generator,
                )
                - 1.0
            ) * rho
            delta = project_linf(delta_init + noise, delta_init, rho)

        delta = delta.requires_grad_(True)
        for _ in range(steps):
            loss = compute_weighted_loss(
                model, delta, args, num_copies, device, priors_kd, weights
            )
            if loss.item() > best_loss:
                best_loss = loss.item()
                best_delta = delta.detach().clone()
            grad = torch.autograd.grad(loss, delta)[0]
            delta = delta + step_size * grad.sign()
            delta = project_linf(delta, delta_init, rho)
            delta = delta.detach().requires_grad_(True)

        with torch.no_grad():
            final_loss = compute_weighted_loss(
                model, delta, args, num_copies, device, priors_kd, weights
            ).item()
        if final_loss > best_loss:
            best_loss = final_loss
            best_delta = delta.detach().clone()

    return center_loss, best_loss, best_delta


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
    if cli.pgd_steps < 1 or cli.pgd_restarts < 1:
        raise ValueError("PGD steps and restarts must be positive")
    if cli.pgd_step_factor <= 0:
        raise ValueError("PGD step factor must be positive")
    if cli.eval_prior_sets < 1:
        raise ValueError("At least one evaluation prior set is required")
    if cli.fr_samples == 0 or cli.fr_samples < -1:
        raise ValueError("FR samples must be positive, or -1 for the full loader")

    rho_values = parse_rho_values(cli.rho_values)
    device = torch.device(cli.device if torch.cuda.is_available() else "cpu")
    seed_everything(cli.eval_seed)

    uap_files = glob.glob(os.path.join(cli.uap_dir, "PSPUAP_*.npy"))
    uap_index = defaultdict(dict)
    for file_path in uap_files:
        info = parse_uap_filename(os.path.basename(file_path))
        if info:
            key = pairing_key(info)
            mode = info["mode"]
            if mode in uap_index[key]:
                print(f"Warning: duplicate mode {mode} for key {key}, skipping {file_path}")
                continue
            uap_index[key][mode] = (file_path, info)

    pairs = []
    for key, modes in uap_index.items():
        if "HP" not in modes or "HPSR" not in modes:
            continue
        hp_path, hp_info = modes["HP"]
        hpsr_path, hpsr_info = modes["HPSR"]
        pairs.append((key, hp_path, hpsr_path, hpsr_info))
    pairs.sort(key=lambda item: (item[0][0], item[0][1]))

    if cli.models:
        model_filter = set(m.strip() for m in cli.models.split(","))
        pairs = [p for p in pairs if p[3]["model"] in model_filter]
        print(f"Filtered to models: {model_filter} -> {len(pairs)} pairs")

    if not pairs:
        print("No exactly matched HP-HPSR pairs found!")
        return

    print(
        f"Found {len(pairs)} exactly matched HP-HPSR pairs; "
        f"PGD={cli.pgd_steps} steps x {cli.pgd_restarts} restarts; "
        f"prior sets={cli.eval_prior_sets}"
    )

    val_loader, _ = get_data_loader(
        "imagenet", cli.data_path, batch_size=cli.batch_size
    )
    rows = []
    model_cache = {}
    prior_cache = {}
    model_offsets = {
        "alexnet": 10000,
        "vgg16": 20000,
        "vgg19": 30000,
        "resnet152": 40000,
        "googlenet": 50000,
    }

    for key, hp_path, hpsr_path, info in tqdm(pairs, desc="Evaluating"):
        model_name = info["model"]
        seed = info["seed"]
        eval_args = build_eval_args(info)
        alpha = eval_args.alpha

        if model_name not in model_cache:
            surrogate = prepare_for_model(
                eval_args, model_name, device, initialize=True
            )
            surrogate.eval()
            model_cache[model_name] = surrogate
        else:
            surrogate = model_cache[model_name]

        prior_sets = []
        for set_index in range(cli.eval_prior_sets):
            cache_key = (
                model_name,
                info["temper"],
                info["num_copies"],
                set_index,
            )
            if cache_key not in prior_cache:
                prior_seed = (
                    cli.eval_seed
                    + model_offsets.get(model_name, 90000)
                    + set_index
                )
                seed_everything(prior_seed)
                prior_args = argparse.Namespace(**vars(eval_args))
                prior_args.seed = prior_seed
                generated = generate_fixed_priors(
                    prior_args,
                    device,
                    info["num_copies"],
                    surrogate,
                )
                if generated[0] is None:
                    raise RuntimeError(
                        f"Failed to generate evaluation priors for {model_name}"
                    )
                prior_cache[cache_key] = generated
            prior_sets.append(prior_cache[cache_key])

        hp_uap = load_uap(hp_path, device)
        hpsr_uap = load_uap(hpsr_path, device)
        hp_saturation = float(
            torch.isclose(
                hp_uap.abs(),
                torch.tensor(10 / 255, device=device),
                atol=1e-6,
                rtol=0,
            ).float().mean()
        )
        hpsr_saturation = float(
            torch.isclose(
                hpsr_uap.abs(),
                torch.tensor(10 / 255, device=device),
                atol=1e-6,
                rtol=0,
            ).float().mean()
        )

        hp_fr = evaluate_fooling_rate(
            surrogate, hp_uap, val_loader, device, cli.fr_samples
        )
        hpsr_fr = evaluate_fooling_rate(
            surrogate, hpsr_uap, val_loader, device, cli.fr_samples
        )

        for rho_index, rho in enumerate(rho_values):
            hp_raw_values = []
            hpsr_raw_values = []
            hp_normalized_values = []
            hpsr_normalized_values = []
            hp_center_values = []
            hpsr_center_values = []
            hp_candidate = hp_uap
            hpsr_candidate = hpsr_uap
            hp_candidate_score = -float("inf")
            hpsr_candidate_score = -float("inf")

            for set_index, (priors_kd, weights) in enumerate(prior_sets):
                generator = torch.Generator(device=device)
                generator.manual_seed(
                    cli.eval_seed
                    + model_offsets.get(model_name, 90000)
                    + seed * 101
                    + rho_index * 1009
                    + set_index * 10007
                )
                hp_center, hp_worst, hp_delta_worst = pgd_sharpness(
                    surrogate,
                    hp_uap,
                    eval_args,
                    info["num_copies"],
                    device,
                    priors_kd,
                    weights,
                    rho,
                    cli.pgd_steps,
                    cli.pgd_restarts,
                    cli.pgd_step_factor,
                    generator,
                )
                generator.manual_seed(
                    cli.eval_seed
                    + model_offsets.get(model_name, 90000)
                    + seed * 101
                    + rho_index * 1009
                    + set_index * 10007
                )
                hpsr_center, hpsr_worst, hpsr_delta_worst = pgd_sharpness(
                    surrogate,
                    hpsr_uap,
                    eval_args,
                    info["num_copies"],
                    device,
                    priors_kd,
                    weights,
                    rho,
                    cli.pgd_steps,
                    cli.pgd_restarts,
                    cli.pgd_step_factor,
                    generator,
                )

                hp_raw = max(0.0, hp_worst - hp_center)
                hpsr_raw = max(0.0, hpsr_worst - hpsr_center)
                common_scale = max(abs(hp_center), cli.sharpness_tol)
                hp_normalized = hp_raw / common_scale
                hpsr_normalized = hpsr_raw / common_scale

                hp_raw_values.append(hp_raw)
                hpsr_raw_values.append(hpsr_raw)
                hp_normalized_values.append(hp_normalized)
                hpsr_normalized_values.append(hpsr_normalized)
                hp_center_values.append(hp_center)
                hpsr_center_values.append(hpsr_center)

                if hp_normalized > hp_candidate_score:
                    hp_candidate_score = hp_normalized
                    hp_candidate = hp_delta_worst
                if hpsr_normalized > hpsr_candidate_score:
                    hpsr_candidate_score = hpsr_normalized
                    hpsr_candidate = hpsr_delta_worst

            hp_sharpness = float(np.mean(hp_raw_values))
            hpsr_sharpness = float(np.mean(hpsr_raw_values))
            hp_normalized = float(np.mean(hp_normalized_values))
            hpsr_normalized = float(np.mean(hpsr_normalized_values))
            flatness_gain, gain_status = flatness_gain_with_status(
                hp_normalized, hpsr_normalized, cli.sharpness_tol
            )

            hp_worst_fr = evaluate_fooling_rate(
                surrogate, hp_candidate, val_loader, device, cli.fr_samples
            )
            hpsr_worst_fr = evaluate_fooling_rate(
                surrogate, hpsr_candidate, val_loader, device, cli.fr_samples
            )
            hp_fr_drop = hp_fr - hp_worst_fr
            hpsr_fr_drop = hpsr_fr - hpsr_worst_fr
            fr_stability_gain = hp_fr_drop - hpsr_fr_drop

            rows.append({
                "model": model_name,
                "seed": seed,
                "alpha": alpha,
                "rho": rho,
                "rho_pixel": rho * 255,
                "hp_center_loss": float(np.mean(hp_center_values)),
                "hpsr_center_loss": float(np.mean(hpsr_center_values)),
                "hp_sharpness": hp_sharpness,
                "hpsr_sharpness": hpsr_sharpness,
                "hp_normalized_sharpness": hp_normalized,
                "hpsr_normalized_sharpness": hpsr_normalized,
                "hp_normalized_sd": float(np.std(hp_normalized_values, ddof=1))
                    if len(hp_normalized_values) > 1 else 0.0,
                "hpsr_normalized_sd": float(np.std(hpsr_normalized_values, ddof=1))
                    if len(hpsr_normalized_values) > 1 else 0.0,
                "flatness_gain": flatness_gain,
                "gain_status": gain_status,
                "hp_fr": hp_fr,
                "hpsr_fr": hpsr_fr,
                "center_fr_delta": hpsr_fr - hp_fr,
                "hp_worst_fr": hp_worst_fr,
                "hpsr_worst_fr": hpsr_worst_fr,
                "hp_fr_drop": hp_fr_drop,
                "hpsr_fr_drop": hpsr_fr_drop,
                "fr_stability_gain": fr_stability_gain,
                "hp_saturation": hp_saturation,
                "hpsr_saturation": hpsr_saturation,
                "eval_prior_sets": cli.eval_prior_sets,
                "pgd_steps": cli.pgd_steps,
                "pgd_restarts": cli.pgd_restarts,
            })

    if rows:
        output_dir = os.path.dirname(os.path.abspath(cli.output))
        os.makedirs(output_dir, exist_ok=True)
        with open(cli.output, "w", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {cli.output}")

    print("\n" + "=" * 118)
    print("PAIRED PGD SHARPNESS AND FOOLING-RATE STABILITY")
    print("=" * 118)
    print(
        f"{'Model':<14} {'rho(px)':>8} {'ΔS raw':>12} {'HP raw':>12} {'HPSR raw':>12} "
        f"{'HP norm':>10} {'HPSR norm':>10} {'CenterFR':>10} {'FRStab':>10}"
    )
    print("-" * 104)

    models_seen = sorted({row["model"] for row in rows})
    for model_name in models_seen:
        for rho in rho_values:
            subset = [
                row for row in rows
                if row["model"] == model_name
                and math.isclose(row["rho"], rho, rel_tol=0, abs_tol=1e-12)
            ]
            if not subset:
                continue
            delta_raw = float(np.median([row["hp_sharpness"] - row["hpsr_sharpness"] for row in subset]))
            hp_raw = float(np.median([row["hp_sharpness"] for row in subset]))
            hpsr_raw = float(np.median([row["hpsr_sharpness"] for row in subset]))
            hp_norm = float(np.median([row["hp_normalized_sharpness"] for row in subset]))
            hpsr_norm = float(np.median([row["hpsr_normalized_sharpness"] for row in subset]))
            center_delta = float(np.median([row["center_fr_delta"] for row in subset]))
            stability_gain = float(np.median([row["fr_stability_gain"] for row in subset]))
            print(
                f"{model_name:<14} {rho * 255:>8.2f} {delta_raw:>+12.6f} {hp_raw:>12.6f} {hpsr_raw:>12.6f} "
                f"{hp_norm:>10.6f} {hpsr_norm:>10.6f} {center_delta:>10.4f} {stability_gain:>10.4f}"
            )

    print("=" * 118)
    print("ΔS raw = HP_sharpness_raw - HPSR_sharpness_raw.  >0 = HPSR is flatter.")
    print("HP/HPSR norm = raw / |center_loss|.  Smaller = flatter neighborhood.")
    print("CenterFR > 0: HPSR has higher center-UAP fooling rate.")
    print("FRStab > 0: HPSR has smaller fooling-rate drop at loss-worst neighbor.")


if __name__ == "__main__":
    main()
