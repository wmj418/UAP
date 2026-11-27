"""MPBFR analysis for explicitly assigned prior difficulty groups."""

import numpy as np
from sklearn.decomposition import PCA

import comprehensive_feature_coverage as core


DIFFICULTIES = ("easy", "medium", "hard")


def _validate_difficulty_labels(difficulty_labels, n_samples):
    difficulty_labels = np.asarray(difficulty_labels)
    if len(difficulty_labels) != n_samples:
        raise ValueError("difficulty_labels must match the number of feature samples")
    unknown = sorted(set(difficulty_labels) - set(DIFFICULTIES))
    if unknown:
        raise ValueError(f"Unknown difficulty labels: {unknown}")
    return difficulty_labels


def compute_explicit_prior_group_richness(
    features,
    prior_labels,
    difficulty_labels,
    kl_values,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
):
    """Compute MPBFR using experimental difficulty labels rather than KL bins."""
    features = np.asarray(features)
    prior_labels = np.asarray(prior_labels)
    kl_values = np.asarray(kl_values).reshape(-1)
    prior_order = tuple(prior_order)
    grid_sizes = tuple(sorted(set(int(size) for size in grid_sizes)))
    core._validate_inputs(features, prior_labels, kl_values, prior_order)
    difficulty_labels = _validate_difficulty_labels(difficulty_labels, len(features))
    if not grid_sizes or min(grid_sizes) < 2:
        raise ValueError("grid_sizes must contain integers of at least 2")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")

    pca = PCA(n_components=2, random_state=random_state)
    points_2d = pca.fit_transform(features)
    explained_variance_pct = 100.0 * float(pca.explained_variance_ratio_.sum())
    difficulty_masks = {
        difficulty: difficulty_labels == difficulty for difficulty in DIFFICULTIES
    }

    bootstrap, counts, common_n = core._bootstrap_prior_occupancy(
        points_2d,
        prior_labels,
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
        aggregate = np.exp(
            np.mean(np.log(np.clip(per_prior_samples, 1e-12, None)), axis=0)
        )
        aggregate_bootstrap[difficulty] = aggregate
        prior_means = {
            prior: float(np.mean(bootstrap[(prior, difficulty)]))
            for prior in prior_order
        }
        difficulty_mask = difficulty_masks[difficulty]
        row = {
            "difficulty": difficulty,
            "macro_occupancy_pct": 100.0 * float(np.mean(list(prior_means.values()))),
            "mpbfr_pct": 100.0 * float(np.mean(aggregate)),
            "ci_low_pct": 100.0 * float(np.percentile(aggregate, 2.5)),
            "ci_high_pct": 100.0 * float(np.percentile(aggregate, 97.5)),
            "balanced_n_per_prior": common_n,
            "kl_mean": float(np.mean(kl_values[difficulty_mask])),
            "kl_median": float(np.median(kl_values[difficulty_mask])),
        }
        for prior in prior_order:
            cell_mask = difficulty_mask & (prior_labels == prior)
            row[f"{prior.lower()}_occupancy_pct"] = 100.0 * prior_means[prior]
            row[f"{prior.lower()}_n"] = counts[(prior, difficulty)]
            row[f"{prior.lower()}_kl_mean"] = float(np.mean(kl_values[cell_mask]))
        rows.append(row)

    best = max(rows, key=lambda row: row["mpbfr_pct"])["difficulty"]
    comparisons = {}
    for difficulty in ("easy", "hard"):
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
        "labels": prior_labels,
        "difficulty_labels": difficulty_labels,
        "difficulty_masks": difficulty_masks,
        "explained_variance_pct": explained_variance_pct,
        "prior_order": prior_order,
        "grid_sizes": grid_sizes,
        "n_bootstrap": n_bootstrap,
        "common_n": common_n,
        "best_difficulty": best,
        "comparisons": comparisons,
    }


def _print_results(result):
    width = 126
    prior_order = result["prior_order"]
    print("\n" + "=" * width)
    print("EXPLICIT PRIOR-GROUP FEATURE RICHNESS (MPBFR)")
    print(
        "Difficulty is assigned by prior parameters; equal-size bootstrap; "
        "multi-scale robust PCA occupancy; geometric mean across priors"
    )
    print(
        f"PC1 + PC2 variance: {result['explained_variance_pct']:.2f}% | "
        f"grids: {result['grid_sizes']} | bootstrap: {result['n_bootstrap']} | "
        f"balanced n: {result['common_n']} per prior/difficulty"
    )
    print("=" * width)
    print(
        f"{'Difficulty':<12} {'MPBFR %':>10} {'95% CI':>19} {'KL mean':>12} "
        + " ".join(f"{prior + ' %':>12}" for prior in prior_order)
    )
    print("-" * width)
    for row in result["rows"]:
        interval = f"[{row['ci_low_pct']:.2f}, {row['ci_high_pct']:.2f}]"
        prior_values = " ".join(
            f"{row[f'{prior.lower()}_occupancy_pct']:>12.2f}" for prior in prior_order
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


def analyze_prior_group_richness(
    feature_batches,
    prior_labels,
    difficulty_labels,
    kl_batches,
    save_prefix=None,
    prior_order=("Gauss", "Jigsaw", "Perlin"),
    grid_sizes=(20, 25, 30),
    n_bootstrap=500,
    max_samples_per_cell=300,
    random_state=0,
    show=True,
):
    """Analyze explicit prior groups and export the existing MPBFR figure format."""
    features = np.concatenate(feature_batches, axis=0)
    kl_values = np.concatenate(kl_batches, axis=0)
    result = compute_explicit_prior_group_richness(
        features,
        prior_labels,
        difficulty_labels,
        kl_values,
        prior_order=prior_order,
        grid_sizes=grid_sizes,
        n_bootstrap=n_bootstrap,
        max_samples_per_cell=max_samples_per_cell,
        random_state=random_state,
    )
    _print_results(result)
    fig = core._draw_figure(result)
    if save_prefix:
        core._save_outputs(fig, result, save_prefix)
    if show:
        core.plt.show()
    else:
        core.plt.close(fig)
    return result["rows"]
