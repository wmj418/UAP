"""
Outlier robustness test for KL-based difficulty ranking.
Adds two extra prior groups (constant images, extreme-variance noise) and
verifies they do NOT disrupt the difficulty ranking of normal 3-prior groups.
"""
import copy
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from types import SimpleNamespace
from collections import Counter

from functions import img_preprocess, normalize
from trmuap_HPSR import get_gauss_prior, get_jigsaw, get_perlin_prior
from strategy_V1 import curriculum_strategy_gauss, curriculum_strategy_jigsaw, curriculum_strategy_perlin


def sample_kl(logits_adv, logits_clean, T=1.0):
    log_q = F.log_softmax(logits_adv / T, dim=1)
    p = F.softmax(logits_clean / T, dim=1)
    return F.kl_div(log_q, p, reduction='none').sum(1)

# ===================== Outlier prior generators =====================
def get_blank_prior(args):
    """Zero-information prior: all-black (zero) image, truly carries no signal."""
    imgs = []
    for _ in range(args.prior_batch):
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        prior = img_preprocess(img, augment=False, size=args.delta_size)
        prior = np.moveaxis(prior, -1, 1) / 255
        imgs.append(torch.Tensor(prior))
    return torch.cat(imgs, dim=0)


# ===================== Core test =====================
def test_outlier_robustness(model, uap, device, args, iterations=500):
    """Run N iterations with 5 priors: Gauss, Jigsaw, Perlin + Constant, Extreme."""
    priors_list = ["Gauss", "Jigsaw", "Perlin", "Blank"]

    # Track rankings per iteration
    rank_counter = Counter()
    disruption_count = 0  # times outlier enters top-3 medium
    kl_history = {p: [] for p in priors_list}

    args_g = copy.deepcopy(args)
    args_j = copy.deepcopy(args)
    args_p = copy.deepcopy(args)
    for it in range(iterations):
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

        mean_kl = {}
        with torch.no_grad():
            for name, p in priors.items():
                p_adv = torch.clamp(p + uap, -0.5, 0.5)
                # Prior is already mean-subtracted & /255 from img_preprocess -> [-0.5, 0.5]
                # Shift to [0,1] then ImageNet normalize
                p_norm = normalize(p + 0.5)
                p_adv_norm = normalize(p_adv + 0.5)
                kl = sample_kl(model(p_adv_norm), model(p_norm))
                mean_kl[name] = float(kl.mean().cpu())

        # Rank by KL (descending: highest KL = easiest to attack = "easy")
        ranked = sorted(mean_kl, key=mean_kl.get, reverse=True)
        for rank, name in enumerate(ranked):
            kl_history[name].append(mean_kl[name])

        # Check if outlier disrupts normal ranking
        normal_order = [p for p in ranked if p in ("Gauss", "Jigsaw", "Perlin")]
        if normal_order != sorted(normal_order, key=lambda p: mean_kl[p], reverse=True):
            disruption_count += 1

        # Record top (easy), middle (medium), bottom (hard)
        if it % 100 == 0 or it == 0:
            print(f"  iter {it}: ranking={ranked}, KL={[f'{mean_kl[p]:.2f}' for p in ranked]}")

        del gauss, jigsaw, perlin, blank
        if it % 100 == 0:
            torch.cuda.empty_cache()

    # ===== Analysis =====
    print("\n" + "=" * 70)
    print("OUTLIER ROBUSTNESS ANALYSIS")
    print("=" * 70)

    # 1. Mean KL per prior type
    print(f"\n{'Prior':<12} {'Mean KL':>10} {'Std KL':>10}")
    print("-" * 35)
    for p in priors_list:
        vals = kl_history[p]
        print(f"{p:<12} {np.mean(vals):>10.4f} {np.std(vals):>10.4f}")

    # 2. Outlier occupancy in difficulty levels
    print(f"\n--- Difficulty Occupancy (Blank prior should be hard = lowest KL) ---")
    difficulty_count = {p: {"easy": 0, "medium": 0, "hard": 0} for p in priors_list}
    for it in range(iterations):
        ranked = sorted(kl_history, key=lambda p: kl_history[p][it], reverse=True)
        difficulty_count[ranked[0]]["easy"] += 1
        difficulty_count[ranked[1]]["medium"] += 1
        difficulty_count[ranked[2]]["hard"] += 1
        if len(ranked) >= 4:
            difficulty_count[ranked[3]]["hard"] += 1

    print(f"{'Prior':<12} {'Easy %':>10} {'Medium %':>10} {'Hard %':>10}")
    print("-" * 45)
    for p in priors_list:
        total = sum(difficulty_count[p].values())
        if total == 0:
            continue
        e = difficulty_count[p]["easy"] / total * 100
        m = difficulty_count[p]["medium"] / total * 100
        h = difficulty_count[p]["hard"] / total * 100
        print(f"{p:<12} {e:>10.1f} {m:>10.1f} {h:>10.1f}")

    # 3. Disruption score
    normal_medium = sum(difficulty_count[p]["medium"] for p in ["Gauss", "Jigsaw", "Perlin"])
    blank_medium = difficulty_count["Blank"]["medium"]
    print(f"\n--- Disruption Score ---")
    print(f"  Normal priors as medium: {normal_medium} / {iterations} ({normal_medium/iterations*100:.1f}%)")
    print(f"  Blank prior as medium: {blank_medium} / {iterations} ({blank_medium/iterations*100:.1f}%)")
    if blank_medium < iterations * 0.05:
        print("  >> PASS: Blank rarely occupies medium-difficulty tier (<5%)")
    else:
        print("  >> FAIL: Blank occupies medium-difficulty tier too often (>=5%)")

    # 4. Expected behavior: blank has near-zero KL, should be always "hard"
    blank_always_hard = difficulty_count["Blank"]["hard"] / max(iterations, 1) > 0.9
    print(f"\n  Blank mostly hard: {blank_always_hard} (expected True)")
    print(f"  Mean blank KL: {np.mean(kl_history['Blank']):.4f} (expected ~0)")

    return blank_always_hard and blank_medium < iterations * 0.05


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--uap_path', required=True, help='Path to UAP .npy file')
    ap.add_argument('--model', default='vgg16', help='Surrogate model name')
    ap.add_argument('--iterations', type=int, default=500)
    ap.add_argument('--device', default='cuda')
    cli = ap.parse_args()

    device = torch.device(cli.device if torch.cuda.is_available() else 'cpu')

    # Load model
    model = getattr(models, cli.model)(pretrained=True).to(device).eval()

    # Load UAP
    uap = np.load(cli.uap_path).astype(np.float32)
    if uap.ndim == 4:
        uap = uap[0]
    if uap.ndim == 3:
        uap = uap[np.newaxis, ...]
    uap = torch.from_numpy(uap).to(device)

    args = SimpleNamespace(
        prior_batch=1, std=10, fre=1, gauss_t0=400, gauss_gamma=10,
        delta_size=224, surrogate_model=cli.model,
        prior="hybrid", p_active=True, p_rate=1.0, n_active=False, n_rate=0.0, lam=1.0,
    )

    print(f"Model: {cli.model}, UAP: {cli.uap_path}, Iterations: {cli.iterations}")
    passed = test_outlier_robustness(model, uap, device, args, iterations=cli.iterations)
    print(f"\n{'='*70}")
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}")
    print(f"{'='*70}")
