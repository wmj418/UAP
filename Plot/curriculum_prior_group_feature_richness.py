"""Self-contained stage- and prior-balanced MPBFR analysis."""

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


def _validate_inputs(features, prior_labels, difficulty_labels, stage_labels, kl_values, prior_order):
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    n_samples = len(features)
    if not all(
        len(values) == n_samples
        for values in (prior_labels, difficulty_labels, stage_labels, kl_values)
    ):
        raise ValueError("features and all label/value arrays must have equal lengths")
    unknown_priors = sorted(set(prior_labels) - set(prior_order))
    if unknown_priors:
        raise ValueError(f"Unknown prior labels: {unknown_priors}")
    unknown_difficulties = sorted(set(difficulty_labels) - set(DIFFICULTIES))
    if unknown_difficulties:
        raise ValueError(f"Unknown difficulty labels: {unknown_difficulties}")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(kl_values)):
        raise ValueError("features and KL values must be finite")


def _robust_bounds(points, quantiles=(0.01, 0.99)):
    lower = np.quantile(points, quantiles[0], axis=0)
    upper = np.quantile(points, quantiles[1], axis=0)
    if np.any(upper - lower <= np.finfo(float).eps):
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


def _bootstrap_stratum_occupancy(
    points_2d,
    stratum_labels,
    difficulty_labels,
    strata_order,
    grid_sizes,
    n_bootstrap,
    max_samples_per_cell,
    random_state,
):
    cell_indices = {
        (stratum, difficulty): np.flatnonzero(
            (stratum_labels == stratum) & (difficulty_labels == difficulty)
        )
        for stratum in strata_order
        for difficulty in DIFFICULTIES
    }
    counts = {key: len(indices) for key, indices in cell_indices.items()}
    common_n = min(min(counts.values()), max_samples_per_cell)
    if common_n < 10:
        raise ValueError(
            "At least 10 samples are required in every prior-stage-difficulty "
            f"cell; current minimum is {common_n}"
        )

    all_grid_ids = {}
    support_sizes = {}
    for stratum in strata_order:
        stratum_mask = stratum_labels == stratum
        lower, upper = _robust_bounds(points_2d[stratum_mask])
        for grid_size in grid_sizes:
            ids = _grid_cell_ids(points_2d, lower, upper, grid_size)
            all_grid_ids[(stratum, grid_size)] = ids
            support = np.unique(ids[stratum_mask & (ids >= 0)])
            if support.size == 0:
                raise ValueError(f"Stratum {stratum!r} has no occupied grid cells")
            support_sizes[(stratum, grid_size)] = support.size

    rng = np.random.default_rng(random_state)
    bootstrap = {
        key: np.empty(n_bootstrap, dtype=float) for key in cell_indices
    }
    for stratum in strata_order:
        for difficulty in DIFFICULTIES:
            candidates = cell_indices[(stratum, difficulty)]
            for bootstrap_index in range(n_bootstrap):
                selected = rng.choice(candidates, size=common_n, replace=False)
                occupancy_by_resolution = []
                for grid_size in grid_sizes:
                    ids = all_grid_ids[(stratum, grid_size)][selected]
                    occupied = np.unique(ids[ids >= 0]).size
                    occupancy_by_resolution.append(
                        occupied / support_sizes[(stratum, grid_size)]
                    )
                bootstrap[(stratum, difficulty)][bootstrap_index] = np.mean(
                    occupancy_by_resolution
                )
    return bootstrap, counts, common_n


def compute_curriculum_balanced_richness(
    features,
    prior_labels,
    difficulty_labels,
    stage_labels,
    kl_values,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
):
    """Compute MPBFR with equal weight for every prior and curriculum stage."""
    features = np.asarray(features)
    prior_labels = np.asarray(prior_labels)
    difficulty_labels = np.asarray(difficulty_labels)
    stage_labels = np.asarray(stage_labels, dtype=int)
    kl_values = np.asarray(kl_values).reshape(-1)
    prior_order = tuple(prior_order)
    grid_sizes = tuple(sorted(set(int(size) for size in grid_sizes)))
    _validate_inputs(
        features,
        prior_labels,
        difficulty_labels,
        stage_labels,
        kl_values,
        prior_order,
    )
    if not grid_sizes or min(grid_sizes) < 2:
        raise ValueError("grid_sizes must contain integers of at least 2")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    if max_samples_per_cell < 10:
        raise ValueError("max_samples_per_cell must be at least 10")

    stages = tuple(sorted(set(stage_labels)))
    if stages != tuple(range(len(stages))):
        raise ValueError(f"Curriculum stages must be consecutive from zero, got {stages}")

    pca = PCA(n_components=2, random_state=random_state)
    points_2d = pca.fit_transform(features)
    explained_variance_pct = 100.0 * float(pca.explained_variance_ratio_.sum())
    stratum_labels = np.array(
        [f"{prior}@S{stage}" for prior, stage in zip(prior_labels, stage_labels)]
    )
    strata_order = tuple(
        f"{prior}@S{stage}" for prior in prior_order for stage in stages
    )
    bootstrap, counts, common_n = _bootstrap_stratum_occupancy(
        points_2d,
        stratum_labels,
        difficulty_labels,
        strata_order,
        grid_sizes,
        n_bootstrap,
        max_samples_per_cell,
        random_state,
    )

    aggregate_bootstrap = {}
    rows = []
    for difficulty in DIFFICULTIES:
        all_strata = np.vstack(
            [bootstrap[(stratum, difficulty)] for stratum in strata_order]
        )
        aggregate = np.exp(
            np.mean(np.log(np.clip(all_strata, 1e-12, None)), axis=0)
        )
        aggregate_bootstrap[difficulty] = aggregate
        difficulty_mask = difficulty_labels == difficulty
        row = {
            "difficulty": difficulty,
            "macro_occupancy_pct": 100.0 * float(np.mean(all_strata)),
            "mpbfr_pct": 100.0 * float(np.mean(aggregate)),
            "ci_low_pct": 100.0 * float(np.percentile(aggregate, 2.5)),
            "ci_high_pct": 100.0 * float(np.percentile(aggregate, 97.5)),
            "balanced_n_per_prior_stage": common_n,
            "n_curriculum_stages": len(stages),
            "kl_mean": float(np.mean(kl_values[difficulty_mask])),
            "kl_median": float(np.median(kl_values[difficulty_mask])),
        }
        for prior in prior_order:
            prior_stage_samples = np.vstack(
                [bootstrap[(f"{prior}@S{stage}", difficulty)] for stage in stages]
            )
            prior_aggregate = np.exp(
                np.mean(np.log(np.clip(prior_stage_samples, 1e-12, None)), axis=0)
            )
            row[f"{prior.lower()}_occupancy_pct"] = 100.0 * float(
                np.mean(prior_aggregate)
            )
            row[f"{prior.lower()}_n"] = int(
                np.sum(difficulty_mask & (prior_labels == prior))
            )
            for stage in stages:
                stratum = f"{prior}@S{stage}"
                values = bootstrap[(stratum, difficulty)]
                row[f"{prior.lower()}_s{stage}_occupancy_pct"] = 100.0 * float(
                    np.mean(values)
                )
                row[f"{prior.lower()}_s{stage}_n"] = counts[(stratum, difficulty)]
        rows.append(row)

    comparisons = {}
    for alternative in ("easy", "hard"):
        difference = aggregate_bootstrap["medium"] - aggregate_bootstrap[alternative]
        comparisons[f"medium_minus_{alternative}"] = {
            "mean_difference_pct": 100.0 * float(np.mean(difference)),
            "ci_low_pct": 100.0 * float(np.percentile(difference, 2.5)),
            "ci_high_pct": 100.0 * float(np.percentile(difference, 97.5)),
            "probability_positive": float(np.mean(difference > 0)),
        }

    return {
        "rows": rows,
        "prior_order": prior_order,
        "grid_sizes": grid_sizes,
        "n_bootstrap": n_bootstrap,
        "common_n": common_n,
        "curriculum_stages": stages,
        "explained_variance_pct": explained_variance_pct,
        "best_difficulty": max(rows, key=lambda row: row["mpbfr_pct"])["difficulty"],
        "comparisons": comparisons,
    }


def _print_results(result):
    width = 130
    print("\n" + "=" * width)
    print("CURRICULUM- AND PRIOR-BALANCED FEATURE RICHNESS (MPBFR)")
    print(
        "Explicit difficulty groups; equal bootstrap weight for every prior x "
        "curriculum-stage cell; multi-scale robust PCA occupancy"
    )
    print(
        f"PC1 + PC2 variance: {result['explained_variance_pct']:.2f}% | "
        f"stages: {result['curriculum_stages']} | grids: {result['grid_sizes']} | "
        f"bootstrap: {result['n_bootstrap']} | balanced cell n: {result['common_n']}"
    )
    print("=" * width)
    print(
        f"{'Difficulty':<12} {'MPBFR %':>10} {'95% CI':>19} {'KL mean':>12} "
        + " ".join(f"{prior + ' %':>12}" for prior in result["prior_order"])
    )
    print("-" * width)
    for row in result["rows"]:
        interval = f"[{row['ci_low_pct']:.2f}, {row['ci_high_pct']:.2f}]"
        prior_values = " ".join(
            f"{row[f'{prior.lower()}_occupancy_pct']:>12.2f}"
            for prior in result["prior_order"]
        )
        print(
            f"{row['difficulty']:<12} {row['mpbfr_pct']:>10.2f} "
            f"{interval:>19} {row['kl_mean']:>12.6f} {prior_values}"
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
    rows = result["rows"]
    prior_order = result["prior_order"]
    matrix = np.array(
        [
            [row[f"{prior.lower()}_occupancy_pct"] for row in rows]
            for prior in prior_order
        ]
    )
    scores = np.array([row["mpbfr_pct"] for row in rows])
    lower_error = scores - np.array([row["ci_low_pct"] for row in rows])
    upper_error = np.array([row["ci_high_pct"] for row in rows]) - scores
    best = result["best_difficulty"]

    fig, (heatmap_ax, score_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    image = heatmap_ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    heatmap_ax.set_xticks(range(3), [name.capitalize() for name in DIFFICULTIES])
    heatmap_ax.set_yticks(range(len(prior_order)), prior_order)
    heatmap_ax.set_title("Prior-wise stage-balanced occupancy", fontsize=8)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            heatmap_ax.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white" if value > 55 else "#272727",
            )
    heatmap_ax.text(-0.13, 1.03, "a", transform=heatmap_ax.transAxes, fontweight="bold", fontsize=9)
    colorbar = fig.colorbar(image, ax=heatmap_ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Occupancy (%)")

    x_positions = np.arange(3)
    bars = score_ax.bar(
        x_positions,
        scores,
        yerr=np.vstack([lower_error, upper_error]),
        capsize=3,
        color=[DIFFICULTY_COLORS[name] for name in DIFFICULTIES],
        edgecolor=["#272727" if name == best else "white" for name in DIFFICULTIES],
        linewidth=[1.1 if name == best else 0.6 for name in DIFFICULTIES],
    )
    for index, (bar, score) in enumerate(zip(bars, scores)):
        score_ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + upper_error[index] + 1.2,
            f"{score:.1f}",
            ha="center",
            va="bottom",
        )
    score_ax.set_xticks(x_positions, [name.capitalize() for name in DIFFICULTIES])
    score_ax.set_ylabel("MPBFR (%)")
    score_ax.set_ylim(0, min(110, max(100, float(np.max(scores + upper_error)) + 8)))
    score_ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.7)
    score_ax.set_axisbelow(True)
    score_ax.set_title("Curriculum-balanced feature richness", fontsize=8)
    score_ax.text(-0.13, 1.03, "b", transform=score_ax.transAxes, fontweight="bold", fontsize=9)

    fig.suptitle(
        f"{best.capitalize()} difficulty has the highest observed balanced richness",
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
    for extension, kwargs in {
        "svg": {},
        "pdf": {},
        "tiff": {"dpi": 600},
        "png": {"dpi": 300},
    }.items():
        path = f"{save_prefix}.{extension}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(f"Saved to {path}")

    csv_path = f"{save_prefix}_source_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    print(f"Saved to {csv_path}")


def analyze_curriculum_prior_group_richness(
    feature_batches,
    prior_labels,
    difficulty_labels,
    stage_labels,
    kl_batches,
    save_prefix=None,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
    show=True,
):
    """Compute, report, plot and export curriculum-balanced MPBFR."""
    features = np.concatenate(feature_batches, axis=0)
    kl_values = np.concatenate(kl_batches, axis=0)
    result = compute_curriculum_balanced_richness(
        features,
        prior_labels,
        difficulty_labels,
        stage_labels,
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
