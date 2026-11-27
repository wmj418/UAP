"""Statistical balance analysis for per-iteration prior difficulty rankings."""

import csv
import os

import numpy as np
from matplotlib import pyplot as plt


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


PRIORS = ("Gauss", "Jigsaw", "Perlin")
DIFFICULTIES = ("easy", "medium", "hard")
PRIOR_COLORS = {
    "Gauss": "#B64342",
    "Jigsaw": "#3775BA",
    "Perlin": "#D18F2F",
}
DIFFICULTY_COLORS = {
    "easy": "#A8A8A8",
    "medium": "#0F7C7B",
    "hard": "#6F648C",
}


def _normalized_shannon_evenness(counts):
    counts = np.asarray(counts, dtype=float)
    if counts.sum() <= 0:
        return 0.0
    probabilities = counts[counts > 0] / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return float(entropy / np.log(len(counts)))


def _validate_assignments(assignments, prior_order, difficulty_order):
    assignments = np.asarray(assignments, dtype=object)
    if assignments.ndim != 2 or assignments.shape[1] != len(prior_order):
        raise ValueError(
            "assignments must have shape [n_iterations, n_priors], with one "
            "difficulty label for each prior"
        )
    if assignments.shape[0] < 20:
        raise ValueError("at least 20 iterations are required")
    unknown = sorted(set(assignments.ravel()) - set(difficulty_order))
    if unknown:
        raise ValueError(f"Unknown difficulty labels: {unknown}")
    expected = sorted(difficulty_order)
    for index, row in enumerate(assignments):
        if sorted(row.tolist()) != expected:
            raise ValueError(
                f"Iteration {index} must assign each difficulty exactly once; got {row}"
            )
    return assignments


def compute_prior_balance(
    assignments,
    prior_order=PRIORS,
    difficulty_order=DIFFICULTIES,
    n_bootstrap=5000,
    equivalence_margin=0.05,
    random_state=0,
):
    """Compute prior composition and paired-bootstrap evenness comparisons."""
    prior_order = tuple(prior_order)
    difficulty_order = tuple(difficulty_order)
    assignments = _validate_assignments(assignments, prior_order, difficulty_order)
    if n_bootstrap < 500:
        raise ValueError("n_bootstrap must be at least 500")
    if not 0 < equivalence_margin < 1 / len(prior_order):
        raise ValueError("equivalence_margin must be between 0 and 1 / n_priors")

    n_iterations = assignments.shape[0]
    counts = np.zeros((len(difficulty_order), len(prior_order)), dtype=int)
    for difficulty_index, difficulty in enumerate(difficulty_order):
        counts[difficulty_index] = np.sum(assignments == difficulty, axis=0)
    proportions = counts / counts.sum(axis=1, keepdims=True)
    evenness = np.array(
        [_normalized_shannon_evenness(row) for row in counts], dtype=float
    )

    rng = np.random.default_rng(random_state)
    bootstrap_proportions = np.empty(
        (n_bootstrap, len(difficulty_order), len(prior_order)), dtype=float
    )
    bootstrap_evenness = np.empty(
        (n_bootstrap, len(difficulty_order)), dtype=float
    )
    for bootstrap_index in range(n_bootstrap):
        selected = rng.integers(0, n_iterations, size=n_iterations)
        sampled = assignments[selected]
        for difficulty_index, difficulty in enumerate(difficulty_order):
            sampled_counts = np.sum(sampled == difficulty, axis=0)
            bootstrap_proportions[bootstrap_index, difficulty_index] = (
                sampled_counts / sampled_counts.sum()
            )
            bootstrap_evenness[bootstrap_index, difficulty_index] = (
                _normalized_shannon_evenness(sampled_counts)
            )

    proportion_ci = np.percentile(bootstrap_proportions, [2.5, 97.5], axis=0)
    evenness_ci = np.percentile(bootstrap_evenness, [2.5, 97.5], axis=0)
    uniform_share = 1.0 / len(prior_order)
    lower_equivalence = uniform_share - equivalence_margin
    upper_equivalence = uniform_share + equivalence_margin

    rows = []
    for difficulty_index, difficulty in enumerate(difficulty_order):
        row = {
            "difficulty": difficulty,
            "n_iterations": int(counts[difficulty_index].sum()),
            "evenness": float(evenness[difficulty_index]),
            "evenness_ci_low": float(evenness_ci[0, difficulty_index]),
            "evenness_ci_high": float(evenness_ci[1, difficulty_index]),
            "max_deviation_pp": 100.0
            * float(np.max(np.abs(proportions[difficulty_index] - uniform_share))),
        }
        equivalent = True
        for prior_index, prior in enumerate(prior_order):
            key = prior.lower()
            row[f"{key}_count"] = int(counts[difficulty_index, prior_index])
            row[f"{key}_share"] = float(proportions[difficulty_index, prior_index])
            row[f"{key}_ci_low"] = float(proportion_ci[0, difficulty_index, prior_index])
            row[f"{key}_ci_high"] = float(proportion_ci[1, difficulty_index, prior_index])
            equivalent &= (
                row[f"{key}_ci_low"] >= lower_equivalence
                and row[f"{key}_ci_high"] <= upper_equivalence
            )
        row["within_equivalence_margin"] = bool(equivalent)
        rows.append(row)

    difficulty_index = {name: index for index, name in enumerate(difficulty_order)}
    comparisons = {}
    for alternative in ("easy", "hard"):
        difference = (
            bootstrap_evenness[:, difficulty_index["medium"]]
            - bootstrap_evenness[:, difficulty_index[alternative]]
        )
        comparisons[f"medium_minus_{alternative}"] = {
            "difference": float(
                evenness[difficulty_index["medium"]]
                - evenness[difficulty_index[alternative]]
            ),
            "ci_low": float(np.percentile(difference, 2.5)),
            "ci_high": float(np.percentile(difference, 97.5)),
            "probability_positive": float(np.mean(difference > 0)),
        }

    best = difficulty_order[int(np.argmax(evenness))]
    medium_balance_supported = best == "medium" and all(
        comparison["ci_low"] > 0
        and comparison["probability_positive"] >= 0.95
        for comparison in comparisons.values()
    )
    return {
        "rows": rows,
        "prior_order": prior_order,
        "difficulty_order": difficulty_order,
        "counts": counts,
        "proportions": proportions,
        "evenness": evenness,
        "evenness_ci": evenness_ci,
        "comparisons": comparisons,
        "best_difficulty": best,
        "medium_balance_supported": medium_balance_supported,
        "n_bootstrap": n_bootstrap,
        "equivalence_margin": equivalence_margin,
    }


def _print_results(result):
    width = 118
    print("\n" + "=" * width)
    print("PRIOR-GROUP BALANCE ACROSS DIFFICULTY RANKS")
    print(
        "Normalized Shannon evenness across Gauss/Jigsaw/Perlin; "
        f"paired bootstrap over iterations (B={result['n_bootstrap']})"
    )
    print("=" * width)
    print(
        f"{'Difficulty':<12} {'Evenness':>10} {'95% CI':>19} "
        f"{'Gauss %':>10} {'Jigsaw %':>10} {'Perlin %':>10} {'Max dev.':>10}"
    )
    print("-" * width)
    for row in result["rows"]:
        interval = f"[{row['evenness_ci_low']:.3f}, {row['evenness_ci_high']:.3f}]"
        print(
            f"{row['difficulty']:<12} {row['evenness']:>10.3f} {interval:>19} "
            f"{100 * row['gauss_share']:>9.2f}% "
            f"{100 * row['jigsaw_share']:>9.2f}% "
            f"{100 * row['perlin_share']:>9.2f}% "
            f"{row['max_deviation_pp']:>9.2f}pp"
        )
    print("-" * width)
    for name, comparison in result["comparisons"].items():
        print(
            f"{name}: {comparison['difference']:+.4f}, "
            f"95% CI [{comparison['ci_low']:+.4f}, {comparison['ci_high']:+.4f}], "
            f"bootstrap P(diff > 0)={comparison['probability_positive']:.3f}"
        )
    print(f"Highest observed prior balance: {result['best_difficulty'].upper()}")
    if result["medium_balance_supported"]:
        print(
            "Inference: SUPPORTED - medium is more balanced than both easy and "
            "hard under the paired-bootstrap criterion."
        )
    elif result["best_difficulty"] == "medium":
        print(
            "Inference: TREND ONLY - medium is highest, but at least one paired "
            "95% CI includes zero."
        )
    else:
        print("Inference: NOT SUPPORTED - medium is not the highest observed group.")
    print("=" * width)


def _draw_figure(result):
    rows = result["rows"]
    proportions = result["proportions"]
    evenness = result["evenness"]
    evenness_ci = result["evenness_ci"]
    best = result["best_difficulty"]
    difficulty_order = result["difficulty_order"]
    prior_order = result["prior_order"]

    fig, (composition_ax, balance_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    x_positions = np.arange(len(difficulty_order))
    bottom = np.zeros(len(difficulty_order))
    for prior_index, prior in enumerate(prior_order):
        values = proportions[:, prior_index]
        bars = composition_ax.bar(
            x_positions,
            values,
            bottom=bottom,
            color=PRIOR_COLORS[prior],
            label=prior,
            width=0.68,
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, value, base in zip(bars, values, bottom):
            if value >= 0.08:
                composition_ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + value / 2,
                    f"{100 * value:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if prior != "Jigsaw" else "#272727",
                    fontsize=6.5,
                )
        bottom += values
    composition_ax.axhline(1 / 3, color="#272727", linestyle="--", linewidth=0.7)
    composition_ax.axhline(2 / 3, color="#272727", linestyle="--", linewidth=0.7)
    composition_ax.set_xticks(x_positions, [name.capitalize() for name in difficulty_order])
    composition_ax.set_ylim(0, 1)
    composition_ax.set_ylabel("Prior composition")
    composition_ax.set_title("Composition of each difficulty rank", fontsize=8)
    composition_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    composition_ax.text(-0.12, 1.03, "a", transform=composition_ax.transAxes, fontweight="bold", fontsize=9)

    # Percentile intervals can differ from the point estimate by machine epsilon.
    lower_error = np.maximum(evenness - evenness_ci[0], 0.0)
    upper_error = np.maximum(evenness_ci[1] - evenness, 0.0)
    bars = balance_ax.bar(
        x_positions,
        evenness,
        yerr=np.vstack([lower_error, upper_error]),
        capsize=3,
        color=[DIFFICULTY_COLORS[name] for name in difficulty_order],
        edgecolor=["#272727" if name == best else "white" for name in difficulty_order],
        linewidth=[1.1 if name == best else 0.6 for name in difficulty_order],
    )
    balance_ax.axhline(1.0, color="#272727", linestyle="--", linewidth=0.8)
    for index, (bar, value) in enumerate(zip(bars, evenness)):
        balance_ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(1.035, value + upper_error[index] + 0.012),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )
    balance_ax.set_xticks(x_positions, [name.capitalize() for name in difficulty_order])
    balance_ax.set_ylim(0, 1.08)
    balance_ax.set_ylabel("Normalized Shannon evenness")
    balance_ax.set_title("Balance across three priors", fontsize=8)
    balance_ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.7)
    balance_ax.set_axisbelow(True)
    balance_ax.text(-0.13, 1.03, "b", transform=balance_ax.transAxes, fontweight="bold", fontsize=9)

    if result["medium_balance_supported"]:
        title = "Medium difficulty is more balanced across the three priors"
    else:
        title = f"{best.capitalize()} difficulty has the highest observed prior balance"
    fig.suptitle(title, fontsize=9, fontweight="bold", y=1.01)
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

    comparisons_path = f"{save_prefix}_paired_comparisons.csv"
    with open(comparisons_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "comparison",
                "difference",
                "ci_low",
                "ci_high",
                "probability_positive",
            ],
        )
        writer.writeheader()
        for name, comparison in result["comparisons"].items():
            writer.writerow({"comparison": name, **comparison})
    print(f"Saved to {comparisons_path}")


def analyze_prior_assignment_balance(
    assignments,
    save_prefix=None,
    n_bootstrap=5000,
    equivalence_margin=0.05,
    random_state=0,
    show=True,
):
    """Compute, report, plot and export prior assignment balance."""
    result = compute_prior_balance(
        assignments,
        n_bootstrap=n_bootstrap,
        equivalence_margin=equivalence_margin,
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
    return result
