"""Compare gradient similarity: HP-UAP vs HPSR-UAP across 5 models."""
import os, glob
import numpy as np
import matplotlib.pyplot as plt

HP_DIR = os.path.join(os.path.dirname(__file__), "HP-UAP")
HPSR_DIR = os.path.join(os.path.dirname(__file__), "HPSR-UAP")
MODELS = ["alexnet", "vgg16", "vgg19", "resnet152", "googlenet"]
OUTPUT = os.path.join(os.path.dirname(__file__), "grad_similarity_comparison")

def load_csv(path):
    data = {"iter": [], "sim": []}
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            it, sim = line.split(",")
            data["iter"].append(int(it))
            data["sim"].append(float(sim))
    return np.array(data["iter"]), np.array(data["sim"])

print(f"{'='*80}")
print(f"Gradient Cosine Similarity: HP-UAP vs HPSR-UAP")
print(f"{'='*80}")
print(f"{'Model':<14} {'HP Mean':>10} {'HPSR Mean':>10} {'Delta':>10}  {'95% CI':>22} {'P(HPSR>HP)':>12} {'Verdict':>8}")
print("-" * 105)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, model in enumerate(MODELS):
    hp_path = os.path.join(HP_DIR, f"grad_similarity_{model}_hybrid.csv")
    hpsr_path = os.path.join(HPSR_DIR, f"grad_similarity_{model}_hybrid.csv")

    hp_iter, hp_sim = load_csv(hp_path)
    hpsr_iter, hpsr_sim = load_csv(hpsr_path)

    # Exclude warmup (first 100 iters)
    warmup = 100
    hp_stable = hp_sim[warmup:]
    hpsr_stable = hpsr_sim[warmup:]

    hp_mean, hp_std = np.mean(hp_stable), np.std(hp_stable)
    hpsr_mean, hpsr_std = np.mean(hpsr_stable), np.std(hpsr_stable)
    delta = hpsr_mean - hp_mean

    # Bootstrap CI for significance
    np.random.seed(42)
    n_boot = 5000
    hp_boot = np.array([np.mean(np.random.choice(hp_stable, len(hp_stable), replace=True)) for _ in range(n_boot)])
    hpsr_boot = np.array([np.mean(np.random.choice(hpsr_stable, len(hpsr_stable), replace=True)) for _ in range(n_boot)])
    delta_boot = hpsr_boot - hp_boot
    ci_lo, ci_hi = np.percentile(delta_boot, [2.5, 97.5])
    p_positive = np.mean(delta_boot > 0)

    more_stable = "YES" if delta > 0 and ci_lo > 0 else ("NO" if delta < 0 and ci_hi < 0 else "~SAME")
    print(f"{model:<14} {hp_mean:>10.4f} {hpsr_mean:>10.4f} {delta:>+10.4f}  "
          f"95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}] P(HPSR>HP)={p_positive:.3f}  {more_stable:>6}")

    # Plot
    common = min(len(hp_sim), len(hpsr_sim))
    ax = axes[i]
    ax.plot(hp_sim[:common], alpha=0.6, label=f"HP (mean={hp_mean:.3f})", linewidth=0.5, color='#E63946')
    ax.plot(hpsr_sim[:common], alpha=0.6, label=f"HPSR (mean={hpsr_mean:.3f})", linewidth=0.5, color='#457B9D')
    ax.axhline(y=hp_mean, color='#E63946', linestyle='--', linewidth=1.5)
    ax.axhline(y=hpsr_mean, color='#457B9D', linestyle='--', linewidth=1.5)
    ax.set_title(f"{model.upper()} (Δ={delta:+.3f})", fontsize=12)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Cosine Similarity")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)

# Hide extra subplot
axes[-1].set_visible(False)
fig.tight_layout()

for fmt in ("png", "svg", "pdf"):
    fig.savefig(f"{OUTPUT}.{fmt}", dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved to {OUTPUT}.*")

# Bar chart summary
fig2, ax2 = plt.subplots(figsize=(10, 6))
x = np.arange(len(MODELS))
warmup = 100
hp_means = [np.mean(load_csv(os.path.join(HP_DIR, f"grad_similarity_{m}_hybrid.csv"))[1][warmup:]) for m in MODELS]
hpsr_means = [np.mean(load_csv(os.path.join(HPSR_DIR, f"grad_similarity_{m}_hybrid.csv"))[1][warmup:]) for m in MODELS]
w = 0.35
bars1 = ax2.bar(x - w/2, hp_means, w, label='HP-UAP', color='#E63946', edgecolor='black', linewidth=0.5)
bars2 = ax2.bar(x + w/2, hpsr_means, w, label='HPSR-UAP', color='#457B9D', edgecolor='black', linewidth=0.5)
for bar, val in zip(bars1, hp_means):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{val:.3f}', ha='center', fontsize=9)
for bar, val in zip(bars2, hpsr_means):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{val:.3f}', ha='center', fontsize=9)
ax2.set_xticks(x); ax2.set_xticklabels([m.upper() for m in MODELS])
ax2.set_ylabel("Mean Gradient Cosine Similarity"); ax2.legend()
ax2.set_title("HP-UAP vs HPSR-UAP: Gradient Stability (higher = more stable)")
fig2.tight_layout()
for fmt in ("png", "svg", "pdf"):
    fig2.savefig(f"{OUTPUT}_bar.{fmt}", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved bar chart to {OUTPUT}_bar.*")
