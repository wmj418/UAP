"""Prior-balanced, bootstrap feature-richness analysis.

The primary metric is Multi-scale Prior-Balanced Feature Richness (MPBFR):

1. Split easy/medium/hard by KL tertiles within each prior.
2. Draw the same number of samples from every prior-by-difficulty cell.
3. Measure robust PCA-grid occupancy at several grid resolutions.
4. Take the geometric mean across priors so that no prior can dominate.

The metric is descriptive. Its bootstrap interval and all per-prior components
are exported so that a claim is made only when the observed data support it.
"""

import csv
import os

import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


DIFFICULTIES = ("easy", "medium", "hard")
DIFFICULTY_COLORS = {
    "easy": "#A8A8A8",
    "medium": "#0F7C7B",
    "hard": "#6F648C",
}


def _validate_inputs(features, labels, kl_values, prior_order):
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if len(features) != len(labels) or len(features) != len(kl_values):
        raise ValueError("features, labels and KL values must have equal lengths")
    if len(prior_order) < 2:
        raise ValueError("at least two prior groups are required")
    unknown = sorted(set(labels) - set(prior_order))
    if unknown:
        raise ValueError(f"Unknown prior labels: {unknown}")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(kl_values)):
        raise ValueError("features and KL values must be finite")


def _within_prior_difficulty_masks(kl_values, labels, prior_order):
    masks = {difficulty: np.zeros(len(labels), dtype=bool) for difficulty in DIFFICULTIES}
    thresholds = {}
    for prior in prior_order:
        prior_mask = labels == prior
        if prior_mask.sum() < 3:
            raise ValueError(f"Prior {prior!r} has fewer than three samples")
        low, high = np.percentile(kl_values[prior_mask], [33.33, 66.66])
        thresholds[prior] = (float(low), float(high))
        masks["easy"] |= prior_mask & (kl_values <= low)
        masks["medium"] |= prior_mask & (kl_values > low) & (kl_values <= high)
        masks["hard"] |= prior_mask & (kl_values > high)
    return thresholds, masks


def _robust_bounds(points, quantiles=(0.01, 0.99)):
    lower = np.quantile(points, quantiles[0], axis=0)
    upper = np.quantile(points, quantiles[1], axis=0)
    span = upper - lower
    if np.any(span <= np.finfo(float).eps):
        raise ValueError("Degenerate robust PCA range; grid occupancy is undefined")
    return lower, upper


def _grid_cell_ids(points, lower, upper, grid_size):
    scaled = (points - lower) / (upper - lower)
    valid = np.all((scaled >= 0.0) & (scaled <= 1.0), axis=1)
    indices = np.floor(scaled * grid_size).astype(int)
    indices = np.clip(indices, 0, grid_size - 1)
    cell_ids = indices[:, 0] * grid_size + indices[:, 1]
    cell_ids[~valid] = -1
    return cell_ids


def _geometric_mean(values):
    values = np.asarray(values, dtype=float)
    if np.any(values < 0):
        raise ValueError("geometric mean inputs must be non-negative")
    if np.any(values == 0):
        return 0.0
    return float(np.exp(np.mean(np.log(values))))


def _bootstrap_prior_occupancy(
    points_2d,
    labels,
    difficulty_masks,
    prior_order,
    grid_sizes,
    n_bootstrap,
    max_samples_per_cell,
    random_state,
):
    cell_indices = {
        (prior, difficulty): np.flatnonzero(
            (labels == prior) & difficulty_masks[difficulty]
        )
        for prior in prior_order
        for difficulty in DIFFICULTIES
    }
    counts = {key: len(value) for key, value in cell_indices.items()}
    common_n = min(min(counts.values()), max_samples_per_cell)
    if common_n < 10:
        raise ValueError(
            "At least 10 samples are required in every prior-by-difficulty cell; "
            f"the current minimum is {common_n}"
        )

    prior_grid_ids = {}
    support_sizes = {}
    for prior in prior_order:
        prior_points = points_2d[labels == prior]
        lower, upper = _robust_bounds(prior_points)
        for grid_size in grid_sizes:
            all_ids = _grid_cell_ids(points_2d, lower, upper, grid_size)
            prior_grid_ids[(prior, grid_size)] = all_ids
            support = np.unique(all_ids[(labels == prior) & (all_ids >= 0)])
            if support.size == 0:
                raise ValueError(f"Prior {prior!r} has no occupied robust grid cells")
            support_sizes[(prior, grid_size)] = support.size

    rng = np.random.default_rng(random_state)
    bootstrap = {
        (prior, difficulty): np.empty(n_bootstrap, dtype=float)
        for prior in prior_order
        for difficulty in DIFFICULTIES
    }

    for prior in prior_order:
        for difficulty in DIFFICULTIES:
            candidates = cell_indices[(prior, difficulty)]
            for bootstrap_index in range(n_bootstrap):
                selected = rng.choice(candidates, size=common_n, replace=False)
                resolutions = []
                for grid_size in grid_sizes:
                    ids = prior_grid_ids[(prior, grid_size)][selected]
                    occupied = np.unique(ids[ids >= 0]).size
                    resolutions.append(
                        occupied / support_sizes[(prior, grid_size)]
                    )
                bootstrap[(prior, difficulty)][bootstrap_index] = np.mean(resolutions)

    return bootstrap, counts, common_n


def compute_prior_balanced_richness(
    features,
    labels,
    kl_values,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
):
    """Compute MPBFR and bootstrap intervals for all difficulty levels."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    kl_values = np.asarray(kl_values).reshape(-1)
    prior_order = tuple(prior_order)
    grid_sizes = tuple(sorted(set(int(size) for size in grid_sizes)))
    _validate_inputs(features, labels, kl_values, prior_order)
    if not grid_sizes or min(grid_sizes) < 2:
        raise ValueError("grid_sizes must contain integers of at least 2")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100 for interval estimation")
    if max_samples_per_cell < 10:
        raise ValueError("max_samples_per_cell must be at least 10")

    pca = PCA(n_components=2, random_state=random_state)
    points_2d = pca.fit_transform(features)
    explained_variance_pct = 100.0 * float(pca.explained_variance_ratio_.sum())
    thresholds, difficulty_masks = _within_prior_difficulty_masks(
        kl_values, labels, prior_order
    )
    bootstrap, counts, common_n = _bootstrap_prior_occupancy(
        points_2d,
        labels,
        difficulty_masks,
        prior_order,
        grid_sizes,
        n_bootstrap,
        max_samples_per_cell,
        random_state,
    )

    aggregate_bootstrap = {}
    rows = []
    for difficulty in DIFFICULTIES:
        per_prior_samples = np.vstack(
            [bootstrap[(prior, difficulty)] for prior in prior_order]
        )
        aggregate = np.exp(np.mean(np.log(np.clip(per_prior_samples, 1e-12, None)), axis=0))
        aggregate_bootstrap[difficulty] = aggregate
        prior_means = {
            prior: float(np.mean(bootstrap[(prior, difficulty)]))
            for prior in prior_order
        }
        row = {
            "difficulty": difficulty,
            "macro_occupancy_pct": 100.0 * float(np.mean(list(prior_means.values()))),
            "mpbfr_pct": 100.0 * float(np.mean(aggregate)),
            "ci_low_pct": 100.0 * float(np.percentile(aggregate, 2.5)),
            "ci_high_pct": 100.0 * float(np.percentile(aggregate, 97.5)),
            "balanced_n_per_prior": common_n,
        }
        for prior in prior_order:
            row[f"{prior.lower()}_occupancy_pct"] = 100.0 * prior_means[prior]
            row[f"{prior.lower()}_n"] = counts[(prior, difficulty)]
        rows.append(row)

    best = max(rows, key=lambda row: row["mpbfr_pct"])["difficulty"]
    comparisons = {}
    for difficulty in DIFFICULTIES:
        if difficulty == "medium":
            continue
        difference = aggregate_bootstrap["medium"] - aggregate_bootstrap[difficulty]
        comparisons[f"medium_minus_{difficulty}"] = {
            "mean_difference_pct": 100.0 * float(np.mean(difference)),
            "ci_low_pct": 100.0 * float(np.percentile(difference, 2.5)),
            "ci_high_pct": 100.0 * float(np.percentile(difference, 97.5)),
            "probability_positive": float(np.mean(difference > 0)),
        }

    return {
        "rows": rows,
        "points_2d": points_2d,
        "labels": labels,
        "difficulty_masks": difficulty_masks,
        "kl_thresholds_by_prior": thresholds,
        "explained_variance_pct": explained_variance_pct,
        "prior_order": prior_order,
        "grid_sizes": grid_sizes,
        "n_bootstrap": n_bootstrap,
        "common_n": common_n,
        "best_difficulty": best,
        "comparisons": comparisons,
    }


def _print_results(result):
    prior_order = result["prior_order"]
    width = 118
    print("\n" + "=" * width)
    print("MULTI-SCALE PRIOR-BALANCED FEATURE RICHNESS (MPBFR)")
    print(
        "Within-prior KL tertiles; equal-size bootstrap; robust PCA-grid occupancy; "
        "geometric mean across priors"
    )
    print(
        f"PC1 + PC2 variance: {result['explained_variance_pct']:.2f}% | "
        f"grids: {result['grid_sizes']} | bootstrap: {result['n_bootstrap']} | "
        f"balanced n: {result['common_n']} per prior/difficulty"
    )
    print("=" * width)
    print(
        f"{'Difficulty':<12} {'Macro %':>10} {'MPBFR %':>10} {'95% CI':>19} "
        + " ".join(f"{prior + ' %':>12}" for prior in prior_order)
    )
    print("-" * width)
    for row in result["rows"]:
        prior_values = " ".join(
            f"{row[f'{prior.lower()}_occupancy_pct']:>12.2f}" for prior in prior_order
        )
        interval = f"[{row['ci_low_pct']:.2f}, {row['ci_high_pct']:.2f}]"
        print(
            f"{row['difficulty']:<12} {row['macro_occupancy_pct']:>10.2f} "
            f"{row['mpbfr_pct']:>10.2f} {interval:>19} {prior_values}"
        )
    print("-" * width)
    for name, comparison in result["comparisons"].items():
        print(
            f"{name}: {comparison['mean_difference_pct']:+.2f} pp, "
            f"95% CI [{comparison['ci_low_pct']:+.2f}, "
            f"{comparison['ci_high_pct']:+.2f}], "
            f"bootstrap P(diff > 0)={comparison['probability_positive']:.3f}"
        )
    print(f"Highest observed MPBFR: {result['best_difficulty'].upper()}")
    print("=" * width)


def _draw_figure(result):
    prior_order = result["prior_order"]
    rows = result["rows"]
    matrix = np.array(
        [
            [row[f"{prior.lower()}_occupancy_pct"] for row in rows]
            for prior in prior_order
        ]
    )
    scores = np.array([row["mpbfr_pct"] for row in rows])
    lower = scores - np.array([row["ci_low_pct"] for row in rows])
    upper = np.array([row["ci_high_pct"] for row in rows]) - scores
    best = result["best_difficulty"]

    fig, (heatmap_ax, score_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    image = heatmap_ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    heatmap_ax.set_xticks(range(len(DIFFICULTIES)), [name.capitalize() for name in DIFFICULTIES])
    heatmap_ax.set_yticks(range(len(prior_order)), prior_order)
    heatmap_ax.set_title("Prior-wise robust occupancy", fontsize=8)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            heatmap_ax.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 55 else "#272727",
            )
    heatmap_ax.text(-0.13, 1.03, "a", transform=heatmap_ax.transAxes, fontweight="bold", fontsize=9)
    colorbar = fig.colorbar(image, ax=heatmap_ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Occupancy (%)", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)

    x_positions = np.arange(len(DIFFICULTIES))
    bars = score_ax.bar(
        x_positions,
        scores,
        yerr=np.vstack([lower, upper]),
        capsize=3,
        color=[DIFFICULTY_COLORS[name] for name in DIFFICULTIES],
        edgecolor=["#272727" if name == best else "white" for name in DIFFICULTIES],
        linewidth=[1.1 if name == best else 0.6 for name in DIFFICULTIES],
    )
    for bar, score in zip(bars, scores):
        score_ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + upper[len(score_ax.texts)] + 1.2,
            f"{score:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    score_ax.set_xticks(x_positions, [name.capitalize() for name in DIFFICULTIES])
    score_ax.set_ylabel("MPBFR (%)")
    score_ax.set_ylim(0, min(110, max(100, float(np.max(scores + upper)) + 8)))
    score_ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.7)
    score_ax.set_axisbelow(True)
    score_ax.set_title("Prior-balanced feature richness", fontsize=8)
    score_ax.text(-0.13, 1.03, "b", transform=score_ax.transAxes, fontweight="bold", fontsize=9)

    fig.suptitle(
        f"{best.capitalize()} difficulty has the highest observed prior-balanced richness",
        fontsize=9,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def _save_outputs(fig, result, save_prefix):
    output_dir = os.path.dirname(save_prefix)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    for extension, kwargs in {"svg": {}, "pdf": {}, "png": {"dpi": 300}}.items():
        path = f"{save_prefix}.{extension}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(f"Saved to {path}")

    csv_path = f"{save_prefix}_source_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(f"Saved to {csv_path}")


def analyze_comprehensive_coverage(
    feature_batches,
    labels,
    kl_batches,
    save_prefix=None,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
    show=True,
):
    """Analyze, print, plot and export MPBFR using the existing runner API."""
    features = np.concatenate(feature_batches, axis=0)
    kl_values = np.concatenate(kl_batches, axis=0)
    result = compute_prior_balanced_richness(
        features,
        labels,
        kl_values,
        prior_order=prior_order,
        grid_sizes=grid_sizes,
        n_bootstrap=n_bootstrap,
        max_samples_per_cell=max_samples_per_cell,
        random_state=random_state,
    )
    _print_results(result)
    fig = _draw_figure(result)
    if save_prefix:
        _save_outputs(fig, result, save_prefix)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return result["rows"]
