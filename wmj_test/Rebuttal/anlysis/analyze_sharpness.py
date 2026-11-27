"""Analyze sharpness_log.csv: per-model flatness metrics + convergence curves."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

CSV = os.path.join(os.path.dirname(__file__), "sharpness_log.csv")
df = pd.read_csv(CSV)

# Remove duplicate rows (first two rows are same iter 0)
df = df.drop_duplicates(subset=["iter", "model"], keep="first")
print(f"Total rows after dedup: {len(df)}")

MODELS = df["model"].unique()
COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E76F51", "#6D597A"]

# ============================================================
# 1. PER-MODEL SUMMARY (exclude warmup: first 200 iters)
# ============================================================
warmup = 200
df_stable = df[df["iter"] >= warmup].copy()

print(f"\n{'='*90}")
print(f"Per-Model Flatness Summary (post-warmup, iter >= {warmup})")
print(f"{'='*90}")
print(f"{'Model':<14} {'flat_std_med':>14} {'flat_std_iqr':>14} {'flat_mean_med':>14} {'|loss|_med':>14} {'|loss|_final':>14} {'diff_signed':>14} {'|L|-|Ln|':>14} {'||L|-|Ln||':>14}")
print("-" * 130)

for m in MODELS:
    dm = df_stable[df_stable["model"] == m]
    fs_med = dm["flatness_std"].median()
    fs_iqr = dm["flatness_std"].quantile(0.75) - dm["flatness_std"].quantile(0.25)
    fm_med = dm["flatness_mean"].median()
    loss_med = dm["loss"].abs().median()
    loss_final = dm[dm["iter"] == dm["iter"].max()]["loss"].abs().mean()
    # Raw loss difference: loss_near_mean - loss (+ = hill, - = still descending)
    loss_diff = dm["loss_near_mean"] - dm["loss"]
    loss_diff_mean = loss_diff.mean()
    loss_diff_abs_mean = loss_diff.abs().mean()
    # |loss| - |loss_near|: positive = current delta has stronger attack than neighborhood
    abs_diff = dm["loss"].abs() - dm["loss_near_mean"].abs()
    abs_diff_mean = abs_diff.mean()
    abs_diff_abs = abs_diff.abs().mean()
    print(f"{m:<14} {fs_med:>14.1f} {fs_iqr:>14.1f} {fm_med:>14.1f} {loss_med:>14.2f} {loss_final:>14.2f} {loss_diff_mean:>14.4f} {abs_diff_mean:>14.4f} {abs_diff_abs:>14.4f}")

# ============================================================
# 2. CONVERGENCE: Early vs Late flatness
# ============================================================
print(f"\n{'='*90}")
print(f"Flatness Convergence (early=200-500, late=last 500 iters)")
print(f"{'='*90}")
print(f"{'Model':<14} {'Early Med':>12} {'Late Med':>12} {'Reduction%':>12} {'|Loss| Early':>12} {'|Loss| Late':>12} {'|Loss| Chg%':>10}")
print("-" * 90)

for m in MODELS:
    dm = df[df["model"] == m]
    max_iter = dm["iter"].max()
    early = dm[(dm["iter"] >= 200) & (dm["iter"] <= 500)]
    late = dm[dm["iter"] >= max_iter - 500]
    fs_early = early["flatness_std"].median()
    fs_late = late["flatness_std"].median()
    reduction = (fs_early - fs_late) / fs_early * 100
    loss_early = early["loss"].abs().median()
    loss_late = late["loss"].abs().median()
    loss_chg = (loss_late - loss_early) / loss_early * 100
    print(f"{m:<14} {fs_early:>12.1f} {fs_late:>12.1f} {reduction:>11.1f}% {loss_early:>12.1f} {loss_late:>12.1f} {loss_chg:>9.1f}%")

# ============================================================
# 2b. LOSS DIFFERENCE: loss_near_mean - loss
# ============================================================
print(f"\n{'='*100}")
print(f"Loss Difference Analysis: |loss| - |loss_near_mean|")
print(f"  (Note: raw loss NOT comparable across models — only within-model trends matter)")
print(f"  + = at local minimum (neighborhood has higher loss)")
print(f"  - = still descending (neighborhood has lower loss)")
print(f"{'='*100}")
print(f"{'Model':<14} {'|L|-|Ln|':>12} {'Std':>12} {'Early':>12} {'Late':>12} {'||L|-|Ln||':>14}")
print("-" * 80)

for m in MODELS:
    dm = df[df["model"] == m]
    max_iter = dm["iter"].max()
    abs_diff = dm["loss"].abs() - dm["loss_near_mean"].abs()
    ad_mean = abs_diff.mean()
    ad_std = abs_diff.std()
    ad_early = abs_diff[(dm["iter"] >= 200) & (dm["iter"] <= 500)].mean()
    ad_late = abs_diff[dm["iter"] >= max_iter - 500].mean()
    ad_abs = abs_diff.abs().mean()
    print(f"{m:<14} {ad_mean:>12.4f} {ad_std:>12.4f} {ad_early:>12.4f} {ad_late:>12.4f} {ad_abs:>14.4f}")

# ============================================================
# 3. NORMALIZED TRENDS (per-model normalization for cross-model comparison)
# ============================================================
print(f"\n{'='*90}")
print(f"Normalized Trends (each model divided by its own initial value)")
print(f"  Shows RELATIVE change, making cross-model comparison meaningful")
print(f"{'='*90}")
print(f"{'Model':<14} {'|L|_chg%':>10} {'flat_chg%':>10} {'|L|_early->late':>18} {'flat_early->late':>20}")
print("-" * 75)

for m in MODELS:
    dm = df[df["model"] == m].sort_values("iter")
    max_iter = dm["iter"].max()

    # Normalize |loss| by its own value at iter=0 (or earliest)
    l0 = dm["loss"].abs().iloc[0]
    l_norm = dm["loss"].abs() / l0  # starts at 1.0
    l_chg = (l_norm.iloc[-1] - 1.0) * 100  # % change from start

    # Normalize flatness_std by its own value at iter=200 (skip noisy start)
    f0_early = dm[(dm["iter"] >= 200) & (dm["iter"] <= 500)]["flatness_std"].median()
    f_late = dm[dm["iter"] >= max_iter - 500]["flatness_std"].median()
    f_chg = (f_late - f0_early) / f0_early * 100 if f0_early > 0 else 0

    # Binned trend
    early_l_norm = l_norm[(dm["iter"] >= 200) & (dm["iter"] <= 500)].median()
    late_l_norm = l_norm[dm["iter"] >= max_iter - 500].median()

    print(f"{m:<14} {l_chg:>+9.1f}% {f_chg:>+9.1f}%  "
          f"{early_l_norm:.3f} -> {late_l_norm:.3f}     "
          f"{f0_early:.1f} -> {f_late:.1f}")

# ============================================================
# 4. STABILITY: Rolling std of flatness_std (window=100)
# ============================================================
print(f"\n{'='*90}")
print(f"Training Stability (rolling std of flatness_std, window=100)")
print(f"{'='*90}")

for m in MODELS:
    dm = df[df["model"] == m].sort_values("iter")
    rolling = dm["flatness_std"].rolling(window=100, min_periods=50).std()
    print(f"  {m:<14}: mean_rolling_std={rolling.mean():.1f}, final_rolling_std={rolling.iloc[-1]:.1f}")

# ============================================================
# 4. FIGURES
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.flatten()

# (a) flatness_std time series per model
ax = axes[0]
for i, m in enumerate(MODELS):
    dm = df[df["model"] == m].sort_values("iter")
    # rolling median for smoothing
    smoothed = dm["flatness_std"].rolling(window=100, min_periods=30).median()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.set_title("flatness_std (rolling median, window=100)")
ax.set_xlabel("Iteration")
ax.set_ylabel("flatness_std")
ax.legend(fontsize=8)
ax.set_yscale("log")
ax.grid(alpha=0.3)

# (b) Normalized |loss| per model (each divided by its own iter=0 value)
ax = axes[1]
for i, m in enumerate(MODELS):
    dm = df[df["model"] == m].sort_values("iter")
    l0 = dm["loss"].abs().iloc[0]
    l_norm = dm["loss"].abs() / max(l0, 1e-9)
    smoothed = l_norm.rolling(window=100, min_periods=30).median()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_title("Normalized |loss| (each model / own initial)")
ax.set_xlabel("Iteration")
ax.set_ylabel("|loss| / |loss_0|")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (c) flatness_std boxplot per model
ax = axes[2]
box_data = [df_stable[df_stable["model"] == m]["flatness_std"].values for m in MODELS]
bp = ax.boxplot(box_data, labels=[m.upper() for m in MODELS], patch_artist=True)
for patch, c in zip(bp["boxes"], COLORS):
    patch.set_facecolor(c)
    patch.set_alpha(0.4)
ax.set_title(f"flatness_std Distribution (post warmup={warmup})")
ax.set_ylabel("flatness_std")
ax.set_yscale("log")
ax.grid(alpha=0.3, axis="y")

# (d) |loss| - |loss_near_mean| trend
ax = axes[3]
for i, m in enumerate(MODELS):
    dm = df[df["model"] == m].sort_values("iter")
    abs_diff = dm["loss"].abs() - dm["loss_near_mean"].abs()
    smoothed = abs_diff.rolling(window=100, min_periods=30).mean()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
ax.set_title("|loss| - |loss_near_mean| (rolling mean, w=100)")
ax.set_xlabel("Iteration")
ax.set_ylabel("|loss| - |loss_near|")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (e) Normalized flatness_std per model (each / own early median)
ax = axes[4]
for i, m in enumerate(MODELS):
    dm = df[df["model"] == m].sort_values("iter")
    f0 = dm[(dm["iter"] >= 200) & (dm["iter"] <= 500)]["flatness_std"].median()
    f_norm = dm["flatness_std"] / max(f0, 1e-9)
    smoothed = f_norm.rolling(window=100, min_periods=30).median()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_title("Normalized flatness_std (each / own early median)")
ax.set_xlabel("Iteration")
ax.set_ylabel("flatness_std / flatness_std_early")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# (f) |loss| - |loss_near| boxplot
ax = axes[5]
abs_box = [df_stable[df_stable["model"] == m]["loss"].abs().values - df_stable[df_stable["model"] == m]["loss_near_mean"].abs().values for m in MODELS]
bp2 = ax.boxplot(abs_box, tick_labels=[m.upper() for m in MODELS], patch_artist=True)
for patch, c in zip(bp2["boxes"], COLORS):
    patch.set_facecolor(c)
    patch.set_alpha(0.4)
ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
ax.set_title(f"|loss| - |loss_near_mean| Distribution (post warmup={warmup})")
ax.set_ylabel("|loss| - |loss_near|")
ax.grid(alpha=0.3, axis="y")

fig.suptitle("PSP-HPSR Loss Landscape Flatness Analysis", fontsize=14, fontweight="bold")
fig.tight_layout()

for fmt in ("png", "svg", "pdf"):
    fig.savefig(os.path.join(os.path.dirname(__file__), f"sharpness_analysis.{fmt}"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved figures to sharpness_analysis.*")

print(f"""\n{'='*90}
METRIC INTERPRETATION:
{'='*90}
  flatness_std         = std of (loss_near - loss) / eps across eps values
                          HIGH = loss changes drastically with step size (sharp)
                          LOW  = loss changes smoothly (flat, stable)
  flatness_mean        = mean of (loss_near - loss) / eps
                          + = loss increases nearby (at minimum)
                          - = loss decreases nearby (still descending)
  |loss|-|loss_near|   = local optimality (within-model only, NOT cross-model comparable)
                          + = at local minimum (neighborhood loss is higher)
                          - = still descending (neighborhood loss is lower)
  Reduction%           = (early - late) / early * 100%
                          > 30%  = landscape flattened (HPSR working)
                          < 0    = landscape got sharper (bad)""")
