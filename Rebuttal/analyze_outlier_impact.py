"""
Analyze how useless priors affect convergence and difficulty ranking.
Compares: normal hybrid (3 priors) vs hybrid_extreme (5 priors = 3 + 2 useless).
Tracks: weight allocation, loss contribution, KL ranking, convergence speed.
"""
import copy, os, json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from types import SimpleNamespace
from collections import defaultdict
from tqdm import tqdm

from functions import img_preprocess, normalize
from trmuap_HPSR import (
    get_gauss_prior, get_jigsaw, get_perlin_prior,
    get_blank_prior, l2_layer_loss, kd_loss,
)
from strategy_V1 import (
    curriculum_strategy_gauss, curriculum_strategy_jigsaw, curriculum_strategy_perlin,
)

IMAGENET_NORM_MEAN = [0.485, 0.456, 0.406]
IMAGENET_NORM_STD = [0.229, 0.224, 0.225]


def model_normalize(x):
    """Prior is in [-0.5, 0.5] after img_preprocess/255. Shift to [0,1] then ImageNet norm."""
    mean = torch.tensor(IMAGENET_NORM_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_NORM_STD, device=x.device).view(1, 3, 1, 1)
    return (x + 0.5 - mean) / std


def sample_kl(logits_adv, logits_clean, T=1.0):
    log_q = F.log_softmax(logits_adv / T, dim=1)
    p = F.softmax(logits_clean / T, dim=1)
    return F.kl_div(log_q, p, reduction='none').sum(1)


def compute_difficulty_ranks(model, uap, priors_dict, device):
    """Compute KL-based difficulty ranking for a set of priors."""
    mean_kl = {}
    with torch.no_grad():
        for name, p in priors_dict.items():
            p_adv = torch.clamp(p + uap, -0.5, 0.5)
            kl = sample_kl(model(model_normalize(p_adv)), model(model_normalize(p)))
            mean_kl[name] = float(kl.mean().cpu())
    ranked = sorted(mean_kl, key=mean_kl.get, reverse=True)
    return mean_kl, ranked


def run_analysis(model_name, uap_path, device, iterations=200):
    """Analyze outlier impact using a pre-trained UAP."""
    print(f"\n{'='*70}")
    print(f"Model: {model_name}, UAP: {os.path.basename(uap_path)}")
    print(f"{'='*70}")

    model = getattr(models, model_name)(pretrained=True).to(device).eval()
    uap = np.load(uap_path).astype(np.float32)
    if uap.ndim == 4: uap = uap[0]
    if uap.ndim == 2: uap = uap[np.newaxis, ...]
    uap = torch.from_numpy(uap).to(device)
    if uap.dim() == 3:
        uap = uap.unsqueeze(0)

    args = SimpleNamespace(
        prior_batch=1, std=10, fre=1, gauss_t0=400, gauss_gamma=10,
        delta_size=224, surrogate_model=model_name, prior="hybrid_extreme",
        p_active=True, p_rate=1.0, n_active=False, n_rate=0.0, lam=1.0,
        sharpness=4.0, neighbor_step=0.01,
    )

    args_g = copy.deepcopy(args)
    args_j = copy.deepcopy(args)
    args_p = copy.deepcopy(args)

    # Track metrics over iterations
    history = defaultdict(list)

    for it in tqdm(range(iterations), desc=f"Analyzing {model_name}"):
        args_g = curriculum_strategy_gauss(it, args_g)
        args_j = curriculum_strategy_jigsaw(it, args_j)
        args_p = curriculum_strategy_perlin(it, args_p)

        gauss = get_gauss_prior(args=args_g).to(device)
        jigsaw = get_jigsaw(torch.zeros_like(uap).squeeze(0), args_j, filter=True).to(device)
        perlin = get_perlin_prior(args=args_p).to(device)
        blank = get_blank_prior(args).to(device)

        priors = {
            "Gauss": gauss, "Jigsaw": jigsaw, "Perlin": perlin, "Blank": blank,
        }

        # 1. Difficulty ranking
        mean_kl, ranked = compute_difficulty_ranks(model, uap, priors, device)
        for name, kl_val in mean_kl.items():
            history[f"kl_{name}"].append(kl_val)

        # 2. KD weights (5-prior)
        kl_tensor = torch.tensor([mean_kl[p] for p in priors.keys()], dtype=torch.float32)
        norm_diff = (kl_tensor - kl_tensor.mean()).abs().clamp(min=1e-8)
        score = (1.0 / norm_diff) ** args.sharpness
        weights = (score / score.sum()).tolist()
        for i, name in enumerate(priors.keys()):
            history[f"weight_{name}"].append(weights[i])

        # 3. Loss contribution per prior
        with torch.no_grad():
            for name, p in priors.items():
                loss_val = l2_layer_loss(model, uap + p, args, device)[0].item()
                history[f"loss_{name}"].append(loss_val)

        # 4. Which group occupies "medium" (index 2 in 5-prior ranking)
        history["medium_occupant"].append(ranked[2])
        history["hard_occupants"].append(tuple(ranked[3:]))

        del gauss, jigsaw, perlin, blank
        torch.cuda.empty_cache()

    # ==================== REPORT ====================
    prior_names = list(priors.keys())
    normal_priors = {"Gauss", "Jigsaw", "Perlin"}
    outlier_priors = {"Blank"}

    print(f"\n--- Weight Distribution (mean over {iterations} iters) ---")
    print(f"{'Prior':<12} {'Mean Wt':>10} {'Std Wt':>10} {'Min Wt':>10} {'Max Wt':>10}")
    print("-" * 55)
    for name in prior_names:
        w = history[f"weight_{name}"]
        print(f"{name:<12} {np.mean(w):>10.4f} {np.std(w):>10.4f} {np.min(w):>10.4f} {np.max(w):>10.4f}")

    normal_wt = sum(np.mean(history[f"weight_{n}"]) for n in normal_priors)
    outlier_wt = sum(np.mean(history[f"weight_{o}"]) for o in outlier_priors)
    print(f"\n  Normal prior total weight: {normal_wt:.4f}")
    print(f"  Outlier prior total weight: {outlier_wt:.4f}")
    print(f"  => Outliers get {outlier_wt/(normal_wt+outlier_wt)*100:.1f}% of total weight")

    print(f"\n--- Loss Contribution (mean over {iterations} iters) ---")
    for name in prior_names:
        l = history[f"loss_{name}"]
        print(f"  {name:<12}: {np.mean(l):.2f} +- {np.std(l):.2f}")

    print(f"\n--- Difficulty Ranking ---")
    print(f"  Mean KL values:")
    for name in prior_names:
        kl = history[f"kl_{name}"]
        print(f"    {name:<12}: {np.mean(kl):>8.4f} +- {np.std(kl):>6.4f}")

    # Medium occupancy
    med_counts = defaultdict(int)
    for occ in history["medium_occupant"]:
        med_counts[occ] += 1
    print(f"\n  Medium-difficulty occupancy:")
    for name in prior_names:
        pct = med_counts[name] / iterations * 100
        print(f"    {name:<12}: {pct:>5.1f}%")

    # Convergence stability: do KL values stabilize over time?
    kl_stability = {}
    for name in prior_names:
        vals = history[f"kl_{name}"]
        half = len(vals) // 2
        early_mean, late_mean = np.mean(vals[:half]), np.mean(vals[half:])
        kl_stability[name] = abs(late_mean - early_mean) / (abs(early_mean) + 1e-9)

    print(f"\n--- KL Stability (|late_mean - early_mean| / |early_mean|, lower = more stable) ---")
    for name in prior_names:
        print(f"    {name:<12}: {kl_stability[name]:.4f}")

    # Key conclusion
    outlier_in_medium = sum(med_counts[o] for o in outlier_priors)
    print(f"\n{'='*60}")
    print(f"CONCLUSION")
    print(f"{'='*60}")
    print(f"  Outlier weight share: {outlier_wt/(normal_wt+outlier_wt)*100:.1f}%")
    print(f"  Outlier medium occupancy: {outlier_in_medium}/{iterations} ({outlier_in_medium/iterations*100:.1f}%)")
    if outlier_in_medium < iterations * 0.1 and outlier_wt < 0.3:
        print(f"  >> Outliers do NOT disrupt difficulty ranking or training process.")
    elif outlier_in_medium < iterations * 0.3:
        print(f"  >> Outliers have minor impact; difficulty ranking is largely preserved.")
    else:
        print(f"  >> WARNING: Outliers significantly disrupt difficulty ranking!")
    print(f"{'='*60}")

    return history


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--uap_dir', default='/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/robust_test/results')
    ap.add_argument('--model', default='vgg16')
    ap.add_argument('--iterations', type=int, default=200)
    ap.add_argument('--device', default='cuda')
    cli = ap.parse_args()

    device = torch.device(cli.device if torch.cuda.is_available() else 'cpu')

    # Find hybrid UAP
    import glob
    pattern = os.path.join(cli.uap_dir, f"*{cli.model}*prior=hybrid_*.npy")
    files = glob.glob(pattern)
    if files:
        uap_path = files[0]
        run_analysis(cli.model, uap_path, device, cli.iterations)
    else:
        print(f"No UAP found matching: {pattern}")
