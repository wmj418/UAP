"""Stage-balanced MPBFR for explicit prior groups under curriculum learning."""

import numpy as np
from sklearn.decomposition import PCA

import comprehensive_feature_coverage as core


DIFFICULTIES = ("easy", "medium", "hard")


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
    stage_labels = np.asarray(stage_labels)
    kl_values = np.asarray(kl_values).reshape(-1)
    prior_order = tuple(prior_order)
    grid_sizes = tuple(sorted(set(int(size) for size in grid_sizes)))
    core._validate_inputs(features, prior_labels, kl_values, prior_order)
    if len(difficulty_labels) != len(features) or len(stage_labels) != len(features):
        raise ValueError("difficulty_labels and stage_labels must match features")
    unknown = sorted(set(difficulty_labels) - set(DIFFICULTIES))
    if unknown:
        raise ValueError(f"Unknown difficulty labels: {unknown}")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")

    stages = tuple(sorted(set(int(stage) for stage in stage_labels)))
    expected_stages = tuple(range(len(stages)))
    if stages != expected_stages:
        raise ValueError(f"Curriculum stages must be consecutive from zero, got {stages}")

    pca = PCA(n_components=2, random_state=random_state)
    points_2d = pca.fit_transform(features)
    explained_variance_pct = 100.0 * float(pca.explained_variance_ratio_.sum())
    difficulty_masks = {
        difficulty: difficulty_labels == difficulty for difficulty in DIFFICULTIES
    }

    stratum_labels = np.array(
        [f"{prior}@S{stage}" for prior, stage in zip(prior_labels, stage_labels)]
    )
    strata_order = tuple(
        f"{prior}@S{stage}" for prior in prior_order for stage in stages
    )
    bootstrap, counts, common_n = core._bootstrap_prior_occupancy(
        points_2d,
        stratum_labels,
        difficulty_masks,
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
        difficulty_mask = difficulty_masks[difficulty]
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
                [
                    bootstrap[(f"{prior}@S{stage}", difficulty)]
                    for stage in stages
                ]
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
        "stage_labels": stage_labels,
        "difficulty_masks": difficulty_masks,
        "explained_variance_pct": explained_variance_pct,
        "prior_order": prior_order,
        "grid_sizes": grid_sizes,
        "n_bootstrap": n_bootstrap,
        "common_n": common_n,
        "curriculum_stages": stages,
        "best_difficulty": best,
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
    """Compute, report and export curriculum-balanced MPBFR."""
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
    fig = core._draw_figure(result)
    if save_prefix:
        core._save_outputs(fig, result, save_prefix)
    if show:
        core.plt.show()
    else:
        core.plt.close(fig)
    return result["rows"]
