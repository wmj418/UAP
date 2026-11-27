"""
Prior-group feature coverage analysis with KL-based difficulty.
Tests: do medium-difficulty priors (moderate perturbation response) cover
more of the feature space than easy or hard ones?
"""
import argparse
import os
from types import SimpleNamespace
import numpy as np
import torch
from torchvision.transforms import Normalize
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import feature_coverage_revised as base
from run_feature_coverage_dynamic_uap import UAPCheckpointLoader, validate_uap_files


DEFAULT_OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"
DEFAULT_UAP_DIR = "/mnt/experiment_data/tanzhi/PSP_UAP/Plot/delta"
IMAGENET_NORM = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
PRIOR_COLORS = {"Gauss": "#E63946", "Jigsaw": "#2A9D8F", "Perlin": "#457B9D"}
DIFF_MARKERS = {"easy": "o", "medium": "s", "hard": "^"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--stage-interval", type=int, default=400)
    parser.add_argument("--base-prior-batch", type=int, default=4)
    parser.add_argument("--uap-dir", default=DEFAULT_UAP_DIR)
    parser.add_argument("--uap-step", type=int, default=100)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def states_for_iteration(iteration, stage_interval, base_prior_batch):
    stage = iteration // stage_interval
    mult = 2 ** stage
    prior_batch = base_prior_batch * mult
    return stage, {
        "Gauss":  SimpleNamespace(prior_batch=prior_batch, std=min(10 * mult, 127)),
        "Jigsaw": SimpleNamespace(prior_batch=prior_batch, fre=mult),
        "Perlin": SimpleNamespace(prior_batch=prior_batch, perlin_scale=max(120 / mult, 10)),
    }


def difficulty_labels_from_kl(kl_values, prior_labels_arr):
    """Global 3-way percentile split on KL, independent of prior type."""
    kl_flat = np.concatenate([v.ravel() for v in kl_values])
    lo, hi = np.percentile(kl_flat, [33.33, 66.66])
    labels = np.empty(len(kl_flat), dtype=object)
    labels[kl_flat <= lo] = "easy"
    labels[(kl_flat > lo) & (kl_flat <= hi)] = "medium"
    labels[kl_flat > hi] = "hard"
    return labels.tolist()


def pca_coverage(features, mask):
    """Convex hull area of masked subset / total hull area, in PCA 2D."""
    X_all = np.concatenate(features, axis=0)
    if X_all.shape[0] < 4 or X_all.shape[1] < 2:
        return 0.0
    pca = PCA(n_components=2, random_state=0)
    X_2d = pca.fit_transform(X_all)
    try:
        total_area = ConvexHull(X_2d).volume
    except Exception:
        return 0.0
    if total_area <= 0:
        return 0.0
    X_sub = X_2d[mask]
    if X_sub.shape[0] < 4:
        return 0.0
    try:
        sub_area = ConvexHull(X_sub).volume
    except Exception:
        return 0.0
    return (sub_area / total_area) * 100.0


def main():
    cli = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoints = validate_uap_files(cli.uap_dir, cli.iterations, cli.uap_step)
    print(f"UAP checkpoints: {checkpoints}")

    model = base.models.vgg16(pretrained=True).to(device).eval()
    extractor = base.FeatureExtractor(model)
    uap_loader = UAPCheckpointLoader(cli.uap_dir, cli.uap_step, device)

    features, prior_labels_list, stage_labels_list, kl_values = [], [], [], []

    for iteration in range(cli.iterations):
        stage, states = states_for_iteration(iteration, cli.stage_interval, cli.base_prior_batch)
        uap = uap_loader.for_iteration(iteration) * 255

        gauss = base.get_gauss_prior_with_tools(states["Gauss"]).to(device)
        jigsaw = base.get_jigsaw_prior_with_tools(states["Jigsaw"]).to(device)
        perlin = base.get_perlin_prior_with_tools(states["Perlin"]).to(device)

        gauss_adv = torch.clamp(gauss + uap, -127.5, 127.5)
        jigsaw_adv = torch.clamp(jigsaw + uap, -127.5, 127.5)
        perlin_adv = torch.clamp(perlin + uap, -127.5, 127.5)

        with torch.inference_mode():
            f_g = extractor(IMAGENET_NORM(gauss / 255)).cpu().numpy()
            f_j = extractor(IMAGENET_NORM(jigsaw / 255)).cpu().numpy()
            f_p = extractor(IMAGENET_NORM(perlin / 255)).cpu().numpy()
            kl_g = base.sample_kl(model(IMAGENET_NORM(gauss_adv / 255)),
                                  model(IMAGENET_NORM(gauss / 255))).cpu().numpy()
            kl_j = base.sample_kl(model(IMAGENET_NORM(jigsaw_adv / 255)),
                                  model(IMAGENET_NORM(jigsaw / 255))).cpu().numpy()
            kl_p = base.sample_kl(model(IMAGENET_NORM(perlin_adv / 255)),
                                  model(IMAGENET_NORM(perlin / 255))).cpu().numpy()

        for prior, feat, kl in (("Gauss", f_g, kl_g), ("Jigsaw", f_j, kl_j), ("Perlin", f_p, kl_p)):
            features.append(feat)
            kl_values.append(kl)
            n = feat.shape[0]
            prior_labels_list.extend([prior] * n)
            stage_labels_list.extend([stage] * n)

        del gauss, jigsaw, perlin, gauss_adv, jigsaw_adv, perlin_adv
        if (iteration + 1) % 200 == 0:
            print(f"Iteration {iteration + 1}/{cli.iterations} done (stage={stage}).")

    # ---- Global KL-based difficulty ----
    prior_arr = np.array(prior_labels_list)
    stage_arr = np.array(stage_labels_list)
    diff_arr = np.array(difficulty_labels_from_kl(kl_values, prior_arr))
    X_all = np.concatenate(features, axis=0)
    n_total = X_all.shape[0]
    print(f"\nTotal samples: {n_total}")

    # ==================== Coverage by difficulty ====================
    print("\n" + "=" * 80)
    print("FEATURE COVERAGE BY KL-DIFFICULTY (PCA 2D Convex Hull)")
    print("=" * 80)
    print(f"{'Difficulty':<12} {'#Samples':>10} {'Coverage %':>12}")
    print("-" * 50)
    for diff in ("easy", "medium", "hard"):
        mask = diff_arr == diff
        cov = pca_coverage(features, mask)
        print(f"{diff:<12} {np.sum(mask):>10} {cov:>12.2f}%")
    print(f"{'ALL':<12} {n_total:>10} {'100.00':>12}%")

    # ==================== Coverage by prior × difficulty ====================
    print("\n" + "=" * 80)
    print("PER-PRIOR × DIFFICULTY COVERAGE")
    print("=" * 80)
    print(f"{'Prior':<10} {'Difficulty':<12} {'#Samples':>10} {'Coverage %':>12}")
    print("-" * 60)
    for prior in ("Gauss", "Jigsaw", "Perlin"):
        for diff in ("easy", "medium", "hard"):
            mask = (prior_arr == prior) & (diff_arr == diff)
            cov = pca_coverage(features, mask)
            print(f"{prior:<10} {diff:<12} {np.sum(mask):>10} {cov:>12.2f}%")

    # ==================== Medium vs Easy+Hard overlap ====================
    easy_mask = diff_arr == "easy"
    med_mask = diff_arr == "medium"
    hard_mask = diff_arr == "hard"
    med_cov = pca_coverage(features, med_mask)
    easy_hard_cov = pca_coverage(features, easy_mask | hard_mask)
    print(f"\n  Medium-only coverage:  {med_cov:.2f}%")
    print(f"  Easy+Hard coverage:   {easy_hard_cov:.2f}%")
    print(f"  Medium covers {med_cov/easy_hard_cov*100:.1f}% of the Easy+Hard area" if easy_hard_cov > 0 else "")

    # ==================== t-SNE visualization ====================
    print("\nGenerating t-SNE plot (difficulty-colored)...")
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, perplexity=50, random_state=0, n_jobs=-1)
    indices = np.random.RandomState(0).choice(n_total, min(n_total, 5000), replace=False)
    X_tsne = tsne.fit_transform(X_all[indices])
    d_sub = diff_arr[indices]
    p_sub = prior_arr[indices]

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, diff in zip(axes, ("easy", "medium", "hard")):
        dm = d_sub == diff
        ax.scatter(X_tsne[~dm, 0], X_tsne[~dm, 1], c='lightgray', s=3, alpha=0.3, zorder=1)
        for prior in ("Gauss", "Jigsaw", "Perlin"):
            pm = p_sub == prior
            pts = X_tsne[dm & pm]
            if len(pts) > 0:
                ax.scatter(pts[:, 0], pts[:, 1], c=PRIOR_COLORS[prior], s=12,
                           alpha=0.8, label=prior, zorder=2)
        ax.set_title(f"{diff.upper()} (KL difficulty)", fontsize=14)
        ax.set_xticks([]); ax.set_yticks([])
        if diff == "hard":
            ax.legend(fontsize=9, loc='best')
    fig.tight_layout()

    save_prefix = os.path.join(cli.output_dir, "prior_difficulty_coverage")
    for fmt in ("png", "svg", "pdf"):
        fig.savefig(f"{save_prefix}.{fmt}", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {save_prefix}.*")

    # ==================== Summary bar chart ====================
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    categories = []
    cov_values = []
    for prior in ("Gauss", "Jigsaw", "Perlin"):
        for diff in ("easy", "medium", "hard"):
            mask = (prior_arr == prior) & (diff_arr == diff)
            categories.append(f"{prior}\n{diff}")
            cov_values.append(pca_coverage(features, mask))
    colors = [PRIOR_COLORS[c.split('\n')[0]] for c in categories]
    alphas = [0.4 if 'easy' in c else (1.0 if 'hard' in c else 0.75) for c in categories]
    bars = ax2.bar(range(len(categories)), cov_values, color=colors, alpha=alphas, edgecolor='black', linewidth=0.5)
    ax2.set_xticks(range(len(categories)))
    ax2.set_xticklabels(categories, fontsize=8)
    ax2.set_ylabel("PCA 2D Coverage %")
    ax2.set_title("Feature Space Coverage by Prior Type × Difficulty")
    legend_elements = [Line2D([0], [0], color=PRIOR_COLORS[p], lw=4, label=p) for p in PRIOR_COLORS]
    ax2.legend(handles=legend_elements, fontsize=10)
    fig2.tight_layout()
    for fmt in ("png", "svg", "pdf"):
        fig2.savefig(f"{save_prefix}_barchart.{fmt}", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved barchart to {save_prefix}_barchart.*")


if __name__ == "__main__":
    main()
