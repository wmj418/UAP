"""Comprehensive feature-diversity analysis for curriculum priors.

The public entry point accepts the existing ``feats``, ``labs`` and ``kls``
objects. It preserves raw PCA convex-hull coverage, adds normalized Shannon
evenness across priors, and reports their geometric mean as a descriptive
comprehensive-diversity score.
"""

import csv
import os

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


DIFFICULTY_COLORS = {
    "easy": "#A8A8A8",
    "medium": "#0F7C7B",
    "hard": "#6F648C",
}

PRIOR_COLORS = {
    "Gauss": "#B64342",
    "Jigsaw": "#3775BA",
    "Perlin": "#D18F2F",
}


def _convex_hull_area(points):
    """Return a 2D convex-hull area, or zero for a degenerate point set."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except Exception:
        return 0.0


def normalized_shannon_evenness(counts):
    """Return Shannon evenness in [0, 1], normalized by all expected groups."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or counts.size < 2 or counts.sum() <= 0:
        return 0.0
    probabilities = counts[counts > 0] / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / np.log(counts.size))


def comprehensive_score(spatial_coverage, prior_evenness):
    """Geometric mean of two fractions in [0, 1]."""
    spatial_coverage = float(np.clip(spatial_coverage, 0.0, 1.0))
    prior_evenness = float(np.clip(prior_evenness, 0.0, 1.0))
    return float(np.sqrt(spatial_coverage * prior_evenness))


def _difficulty_masks(kl_values):
    thresholds = np.percentile(kl_values, [33.33, 66.66])
    return thresholds, {
        "easy": kl_values <= thresholds[0],
        "medium": (kl_values > thresholds[0]) & (kl_values <= thresholds[1]),
        "hard": kl_values > thresholds[1],
    }


def _validate_inputs(features, labels, kl_values, prior_order):
    if features.ndim != 2:
        raise ValueError("features must be a 2D array after concatenation")
    if len(features) != len(labels) or len(features) != len(kl_values):
        raise ValueError("features, labels and KL values must have equal lengths")
    unknown = sorted(set(labels) - set(prior_order))
    if unknown:
        raise ValueError(f"Unknown prior labels: {unknown}")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(kl_values)):
        raise ValueError("features and KL values must be finite")


def compute_comprehensive_coverage(
    features,
    labels,
    kl_values,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
):
    """Compute PCA coverage, source balance and comprehensive diversity."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    kl_values = np.asarray(kl_values).reshape(-1)
    _validate_inputs(features, labels, kl_values, prior_order)

    pca = PCA(n_components=2, random_state=0)
    points_2d = pca.fit_transform(features)
    explained_variance_pct = 100.0 * float(pca.explained_variance_ratio_.sum())
    thresholds, masks = _difficulty_masks(kl_values)

    total_hull_area = _convex_hull_area(points_2d)
    if total_hull_area <= 0:
        raise ValueError("The global PCA convex hull is degenerate; coverage is undefined")

    rows = []
    for difficulty, mask in masks.items():
        counts = [int(np.sum(mask & (labels == prior))) for prior in prior_order]
        hull_area = _convex_hull_area(points_2d[mask])
        spatial_fraction = float(np.clip(hull_area / total_hull_area, 0.0, 1.0))
        evenness = normalized_shannon_evenness(counts)
        score = comprehensive_score(spatial_fraction, evenness)
        row = {
            "difficulty": difficulty,
            "n_samples": int(mask.sum()),
            "hull_area": hull_area,
            "spatial_coverage_pct": 100.0 * spatial_fraction,
            "prior_evenness_pct": 100.0 * evenness,
            "comprehensive_diversity_pct": 100.0 * score,
        }
        row.update(
            {f"n_{prior.lower()}": count for prior, count in zip(prior_order, counts)}
        )
        rows.append(row)

    return {
        "rows": rows,
        "points_2d": points_2d,
        "difficulty_masks": masks,
        "kl_thresholds": thresholds,
        "explained_variance_pct": explained_variance_pct,
        "prior_order": tuple(prior_order),
        "labels": labels,
    }


def _print_results(result):
    rows = result["rows"]
    prior_order = result["prior_order"]
    best = max(rows, key=lambda row: row["comprehensive_diversity_pct"])

    print("\n" + "=" * 108)
    print("COMPREHENSIVE FEATURE DIVERSITY")
    print("Score = sqrt(PCA hull coverage x normalized Shannon evenness across priors)")
    print(
        "PCA variance explained by PC1 + PC2: "
        f"{result['explained_variance_pct']:.2f}%"
    )
    print("=" * 108)
    print(
        f"{'Difficulty':<12} {'#Samples':>10} {'Hull %':>10} "
        f"{'Evenness %':>13} {'Comprehensive %':>18} "
        + " ".join(f"{prior:>9}" for prior in prior_order)
    )
    print("-" * 108)
    for row in rows:
        prior_counts = " ".join(
            f"{row[f'n_{prior.lower()}']:>9}" for prior in prior_order
        )
        print(
            f"{row['difficulty']:<12} {row['n_samples']:>10} "
            f"{row['spatial_coverage_pct']:>9.2f}% "
            f"{row['prior_evenness_pct']:>12.2f}% "
            f"{row['comprehensive_diversity_pct']:>17.2f}% {prior_counts}"
        )
    print("-" * 108)
    print(f"Most comprehensive difficulty: {best['difficulty'].upper()}")
    print("=" * 108)


def _draw_figure(result):
    rows = result["rows"]
    points_2d = result["points_2d"]
    labels = result["labels"]
    masks = result["difficulty_masks"]
    prior_order = result["prior_order"]
    best = max(rows, key=lambda row: row["comprehensive_diversity_pct"])[
        "difficulty"
    ]

    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(
        2, 3, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.22
    )
    scatter_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    summary_ax = fig.add_subplot(grid[1, :])

    x_pad = 0.04 * max(np.ptp(points_2d[:, 0]), 1.0)
    y_pad = 0.04 * max(np.ptp(points_2d[:, 1]), 1.0)
    x_limits = (points_2d[:, 0].min() - x_pad, points_2d[:, 0].max() + x_pad)
    y_limits = (points_2d[:, 1].min() - y_pad, points_2d[:, 1].max() + y_pad)

    for panel_label, ax, row in zip("abc", scatter_axes, rows):
        difficulty = row["difficulty"]
        mask = masks[difficulty]
        ax.scatter(
            points_2d[:, 0],
            points_2d[:, 1],
            s=3,
            color="#D8D8D8",
            alpha=0.16,
            linewidths=0,
            rasterized=True,
        )
        for prior in prior_order:
            prior_mask = mask & (labels == prior)
            ax.scatter(
                points_2d[prior_mask, 0],
                points_2d[prior_mask, 1],
                s=7,
                color=PRIOR_COLORS[prior],
                alpha=0.58,
                linewidths=0,
                rasterized=True,
            )

        selected = points_2d[mask]
        if selected.shape[0] >= 3:
            try:
                hull = ConvexHull(selected)
                polygon = selected[hull.vertices]
                polygon = np.vstack([polygon, polygon[0]])
                ax.plot(
                    polygon[:, 0],
                    polygon[:, 1],
                    color=DIFFICULTY_COLORS[difficulty],
                    linewidth=1.2,
                )
            except Exception:
                pass

        ax.set_title(
            f"{difficulty.capitalize()}\n"
            f"coverage {row['spatial_coverage_pct']:.1f}% | "
            f"evenness {row['prior_evenness_pct']:.1f}%",
            fontsize=7.5,
            fontweight="bold" if difficulty == best else "normal",
            color=DIFFICULTY_COLORS[difficulty],
        )
        ax.text(
            -0.10,
            1.04,
            panel_label,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="bottom",
        )
        ax.set(xlim=x_limits, ylim=y_limits, xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_linewidth(1.35 if difficulty == best else 0.65)
            spine.set_color(DIFFICULTY_COLORS[difficulty])

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=5,
            markerfacecolor=PRIOR_COLORS[prior],
            markeredgecolor="none",
            label=prior,
        )
        for prior in prior_order
    ]
    scatter_axes[1].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.9,
    )

    metric_names = [
        "PCA hull\ncoverage",
        "Prior\nevenness",
        "Comprehensive\ndiversity",
    ]
    x_positions = np.arange(len(metric_names))
    group_width = 0.24
    for index, row in enumerate(rows):
        difficulty = row["difficulty"]
        values = [
            row["spatial_coverage_pct"],
            row["prior_evenness_pct"],
            row["comprehensive_diversity_pct"],
        ]
        bars = summary_ax.bar(
            x_positions + (index - 1) * group_width,
            values,
            width=group_width * 0.88,
            color=DIFFICULTY_COLORS[difficulty],
            label=difficulty.capitalize(),
            edgecolor="#272727" if difficulty == best else "white",
            linewidth=1.0 if difficulty == best else 0.5,
        )
        for bar, value in zip(bars, values):
            summary_ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.4,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
            )

    summary_ax.set_xticks(x_positions)
    summary_ax.set_xticklabels(metric_names, fontsize=7.5)
    summary_ax.set_ylabel("Score (%)", fontsize=8)
    summary_ax.set_ylim(0, 108)
    summary_ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.65)
    summary_ax.set_axisbelow(True)
    summary_ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7
    )
    summary_ax.text(
        -0.035,
        1.02,
        "d",
        transform=summary_ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
    )
    summary_ax.spines["top"].set_visible(False)
    summary_ax.spines["right"].set_visible(False)
    fig.suptitle(
        f"{best.capitalize()} difficulty provides the most comprehensive diversity",
        fontsize=10,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.01,
        "Comprehensive diversity is a descriptive geometric mean; "
        "source metrics are shown separately.",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color="#606060",
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.10, top=0.90)
    return fig


def _save_outputs(fig, rows, save_prefix):
    output_dir = os.path.dirname(save_prefix)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for extension, kwargs in {
        "svg": {},
        "pdf": {},
        "png": {"dpi": 300},
    }.items():
        output_path = f"{save_prefix}.{extension}"
        fig.savefig(output_path, bbox_inches="tight", **kwargs)
        print(f"Saved to {output_path}")

    csv_path = f"{save_prefix}_source_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {csv_path}")


def analyze_comprehensive_coverage(
    feature_batches,
    labels,
    kl_batches,
    save_prefix=None,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    show=True,
):
    """Analyze, print, plot and optionally export comprehensive diversity.

    Parameters match the ``feats``, ``labs`` and ``kls`` variables in the
    curriculum script. The score is descriptive and is always displayed beside
    its two source metrics so that the interpretation remains auditable.
    """
    features = np.concatenate(feature_batches, axis=0)
    kl_values = np.concatenate(kl_batches, axis=0)
    result = compute_comprehensive_coverage(
        features, labels, kl_values, prior_order=prior_order
    )
    _print_results(result)
    fig = _draw_figure(result)
    if save_prefix:
        _save_outputs(fig, result["rows"], save_prefix)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return result["rows"]
