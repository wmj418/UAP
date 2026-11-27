"""Analyze sharpness_log.csv (new format: sharpness_rel, sensitivity, prior_evenness)."""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os

CSV = os.path.join(os.path.dirname(__file__), "sharpness_log.csv")
df = pd.read_csv(CSV)
df = df.drop_duplicates(subset=["iter", "model"], keep="first")
print(f"Rows after dedup: {len(df)}")

MODELS = sorted(df["model"].unique())
COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E76F51", "#6D597A"]
MVER = int(matplotlib.__version__.split(".")[0])

# ============================================================
# 0. OUTLIER REMOVAL (IQR * 3, per model)
# ============================================================
print(f"\n{'='*80}")
print("Outlier removal (IQR * 3, per model)")
print(f"{'='*80}")

df_clean_list = []
for m in MODELS:
    dm = df[df["model"] == m].copy()
    for col in ["sharpness_rel", "sensitivity"]:
        q1, q3 = dm[col].quantile(0.25), dm[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        mask = (dm[col] >= lo) & (dm[col] <= hi)
        n_out = (~mask).sum()
        print(f"  {m:<14} {col:<18}: {n_out:>5} removed ({n_out/len(dm)*100:>5.1f}%)")
        dm = dm[mask]
    df_clean_list.append(dm)

df_clean = pd.concat(df_clean_list)
print(f"\n  Clean rows: {len(df_clean)} / {len(df)} ({len(df_clean)/len(df)*100:.1f}%)")

# ============================================================
# 1. PER-MODEL SUMMARY (post-warmup)
# ============================================================
warmup = 200
df_stable = df_clean[df_clean["iter"] >= warmup]

print(f"\n{'='*90}")
print(f"Per-Model Sharpness Summary (post-warmup, outliers removed)")
print(f"{'='*90}")
print(f"{'Model':<14} {'S_rel_mean':>12} {'S_rel_Q90':>12} {'S_rel>0%':>10} {'Sens_med':>12} {'Evenness':>10}")
print("-" * 72)

for m in MODELS:
    dm = df_stable[df_stable["model"] == m]
    if len(dm) == 0:
        continue
    sr_mean = dm["sharpness_rel"].mean()
    sr_q90 = dm["sharpness_rel"].quantile(0.90)
    sr_pos = (dm["sharpness_rel"] > 0).mean() * 100
    sens_med = dm["sensitivity"].median()
    even = dm["prior_evenness"].mean()
    print(f"{m:<14} {sr_mean:>12.4f} {sr_q90:>12.4f} {sr_pos:>9.1f}% {sens_med:>12.2f} {even:>10.4f}")

# ============================================================
# 2. CONVERGENCE: Early vs Late (sharpness + sensitivity)
# ============================================================
print(f"\n{'='*90}")
print(f"Sharpness Convergence (early=200-500, late=last 500)")
print(f"{'='*90}")
print(f"{'Model':<14} {'S_rel Early':>12} {'S_rel Late':>12} {'Chg%':>10} {'Sens Early':>12} {'Sens Late':>12} {'Sens Chg%':>10}")
print("-" * 80)

for m in MODELS:
    dm = df_clean[df_clean["model"] == m]
    max_iter = dm["iter"].max()
    early = dm[(dm["iter"] >= 200) & (dm["iter"] <= 500)]
    late = dm[dm["iter"] >= max_iter - 500]
    if len(early) == 0 or len(late) == 0:
        continue
    sr_e, sr_l = early["sharpness_rel"].mean(), late["sharpness_rel"].mean()
    se_e, se_l = early["sensitivity"].mean(), late["sensitivity"].mean()
    sr_chg = (sr_l - sr_e) / (abs(sr_e) + 1e-9) * 100
    se_chg = (se_l - se_e) / (abs(se_e) + 1e-9) * 100
    print(f"{m:<14} {sr_e:>12.4f} {sr_l:>12.4f} {sr_chg:>+9.1f}% {se_e:>12.2f} {se_l:>12.2f} {se_chg:>+9.1f}%")

# ============================================================
# 3. FIGURES
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.flatten()

# (a) sharpness_rel time series
ax = axes[0]
for i, m in enumerate(MODELS):
    dm = df_clean[df_clean["model"] == m].sort_values("iter")
    smoothed = dm["sharpness_rel"].rolling(window=100, min_periods=30).mean()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.set_title("sharpness_rel (PGD-based, rolling mean w=100)")
ax.set_xlabel("Iteration"); ax.set_ylabel("sharpness_rel")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (b) sensitivity time series
ax = axes[1]
for i, m in enumerate(MODELS):
    dm = df_clean[df_clean["model"] == m].sort_values("iter")
    smoothed = dm["sensitivity"].rolling(window=100, min_periods=30).median()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.set_title("directional sensitivity (rolling median w=100)")
ax.set_xlabel("Iteration"); ax.set_ylabel("sensitivity")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (c) sharpness_rel boxplot
ax = axes[2]
box_data = [df_stable[df_stable["model"] == m]["sharpness_rel"].values for m in MODELS]
if MVER >= 9:
    bp = ax.boxplot(box_data, tick_labels=[m.upper() for m in MODELS], patch_artist=True, showfliers=False)
else:
    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False)
    ax.set_xticklabels([m.upper() for m in MODELS])
for patch, c in zip(bp["boxes"], COLORS):
    patch.set_facecolor(c); patch.set_alpha(0.4)
ax.set_title(f"sharpness_rel (post warmup={warmup}, no fliers)")
ax.set_ylabel("sharpness_rel"); ax.grid(alpha=0.3, axis="y")

# (d) prior_evenness time series
ax = axes[3]
for i, m in enumerate(MODELS):
    dm = df_clean[df_clean["model"] == m].sort_values("iter")
    smoothed = dm["prior_evenness"].rolling(window=100, min_periods=30).mean()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
ax.set_title("prior_evenness (Shannon, 1.0 = balanced)")
ax.set_xlabel("Iteration"); ax.set_ylabel("evenness")
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0, 1.05)

# (e) P(sharpness > 0) over time
ax = axes[4]
for i, m in enumerate(MODELS):
    dm = df_clean[df_clean["model"] == m].sort_values("iter")
    bin_pos = (dm["sharpness_rel"] > 0).astype(float)
    smoothed = bin_pos.rolling(window=200, min_periods=50).mean()
    ax.plot(dm["iter"], smoothed, color=COLORS[i], alpha=0.8, linewidth=1.2, label=m)
ax.set_title("P(sharpness > 0) rolling w=200")
ax.set_xlabel("Iteration"); ax.set_ylabel("Probability")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (f) sharpness vs prior_evenness scatter
ax = axes[5]
for i, m in enumerate(MODELS):
    dm = df_stable[df_stable["model"] == m].sample(min(500, len(df_stable[df_stable["model"] == m])))
    ax.scatter(dm["prior_evenness"], dm["sharpness_rel"], color=COLORS[i], alpha=0.3, s=5, label=m)
ax.set_title("sharpness_rel vs prior_evenness")
ax.set_xlabel("prior_evenness"); ax.set_ylabel("sharpness_rel")
ax.legend(fontsize=8, markerscale=3); ax.grid(alpha=0.3)

fig.suptitle("PSP-HPSR Sharpness Analysis (PGD-based, outliers removed)", fontsize=14, fontweight="bold")
fig.tight_layout()

for fmt in ("png", "svg", "pdf"):
    fig.savefig(os.path.join(os.path.dirname(__file__), f"sharpness_analysis.{fmt}"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved figures to sharpness_analysis.*")

print(f"""
{'='*90}
METRIC INTERPRETATION (outliers removed via IQR*3 per model)
{'='*90}
  sharpness_rel   = max(0, L_PGD - L_current) / |L_current|
                    0 = PGD cannot increase loss -> landscape is FLAT locally
                    >0 = PGD found higher loss -> landscape is SHARP
  sensitivity     = |L(d+rho*sign(g)) - L(d)| / (rho * |L(d)|)
                    directional loss change per unit perturbation, normalized
  prior_evenness  = Shannon evenness, 1.0 = all 3 priors equally weighted
                    low = one prior dominates
""")
