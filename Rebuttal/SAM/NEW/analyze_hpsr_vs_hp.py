"""
HP vs HPSR sharpness analysis — paired comparison on common iter points.
Computes R_HPSR and D metrics controlling for natural convergence.
Requires HP (alpha=0) and HPSR (alpha>0) logs in LOG_DIR.
"""
import csv, numpy as np, os, glob
from collections import defaultdict

LOG_DIR = "/home/ubuntu/tanzhi/PSP_UAP/Rebuttal/rebuttal_results/PSP_HPSR/sharpness_log"
MODELS = ['alexnet', 'vgg16', 'vgg19', 'resnet152', 'googlenet']
HP_ALPHA = '0.0'
HPSR_ALPHAS = {'alexnet': '1.0', 'vgg16': '0.5', 'vgg19': '0.5',
               'resnet152': '1.0', 'googlenet': '0.5'}

# ============== Load & pair ==============
# data[model][alpha][seed] = {iter: row}
data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

for f in sorted(glob.glob(os.path.join(LOG_DIR, "*_sharpness.csv"))):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            m = row['model']
            a = row['alpha']
            s = int(row['seed'])
            it = int(row['iter'])
            if it == 0:
                continue  # exclude iter=0 (init-noise curvature)
            data[m][a][s][it] = row

lines = []
lines.append("=" * 130)
lines.append("HP (alpha=0) vs HPSR (alpha>0) — Paired Sharpness Comparison (excluding iter=0)")
lines.append("=" * 130)
lines.append("")

# ============== Per-(model, seed) paired stats ==============
per_model_seed = defaultdict(list)  # (model, seed) -> list of (H_norm_hp, H_norm_hpsr, |cv|_hp, |cv|_hpsr, ...)

for m in MODELS:
    hpsr_a = HPSR_ALPHAS[m]
    lines.append(f"--- {m.upper()} ---")
    lines.append("")

    for seed in sorted(data[m][HP_ALPHA].keys()):
        if hpsr_a not in data[m] or seed not in data[m][hpsr_a]:
            lines.append(f"  Seed {seed}: HP or HPSR log missing, skip")
            continue

        hp_iters = data[m][HP_ALPHA][seed]
        hpsr_iters = data[m][hpsr_a][seed]
        common = sorted(set(hp_iters.keys()) & set(hpsr_iters.keys()))
        if len(common) < 5:
            lines.append(f"  Seed {seed}: only {len(common)} common iters, skip")
            continue

        # Full aggregate
        hp_hn = np.mean([float(hp_iters[it]['H_spectral_norm']) for it in common])
        hpsr_hn = np.mean([float(hpsr_iters[it]['H_spectral_norm']) for it in common])
        hp_cv = np.mean([abs(float(hp_iters[it]['curvature_Cv'])) for it in common])
        hpsr_cv = np.mean([abs(float(hpsr_iters[it]['curvature_Cv'])) for it in common])

        # Phase breakdown: Early (first 20%), Mid (20-80%), Late (last 20%)
        n = len(common)
        early = common[:max(1, n // 5)]
        mid = common[n // 5:4 * n // 5]
        late = common[4 * n // 5:]

        hp_hn_e = np.mean([float(hp_iters[it]['H_spectral_norm']) for it in early])
        hp_hn_m = np.mean([float(hp_iters[it]['H_spectral_norm']) for it in mid])
        hp_hn_l = np.mean([float(hp_iters[it]['H_spectral_norm']) for it in late])
        hpsr_hn_e = np.mean([float(hpsr_iters[it]['H_spectral_norm']) for it in early])
        hpsr_hn_m = np.mean([float(hpsr_iters[it]['H_spectral_norm']) for it in mid])
        hpsr_hn_l = np.mean([float(hpsr_iters[it]['H_spectral_norm']) for it in late])

        hp_cv_e = np.mean([abs(float(hp_iters[it]['curvature_Cv'])) for it in early])
        hp_cv_m = np.mean([abs(float(hp_iters[it]['curvature_Cv'])) for it in mid])
        hp_cv_l = np.mean([abs(float(hp_iters[it]['curvature_Cv'])) for it in late])
        hpsr_cv_e = np.mean([abs(float(hpsr_iters[it]['curvature_Cv'])) for it in early])
        hpsr_cv_m = np.mean([abs(float(hpsr_iters[it]['curvature_Cv'])) for it in mid])
        hpsr_cv_l = np.mean([abs(float(hpsr_iters[it]['curvature_Cv'])) for it in late])

        # R_HPSR: relative late-phase flatness gain
        R_HPSR = 1.0 - hpsr_hn_l / hp_hn_l if hp_hn_l > 0 else 0

        # D: differential convergence — how much EXTRA flattening HPSR provides beyond natural training
        hp_converge = 1.0 - hp_hn_l / hp_hn_e if hp_hn_e > 0 else 0
        hpsr_converge = 1.0 - hpsr_hn_l / hpsr_hn_e if hpsr_hn_e > 0 else 0
        D = hpsr_converge - hp_converge

        lines.append(f"  Seed {seed}: {n} common iters")
        lines.append(f"    H_norm:  HP early={hp_hn_e:.4f} mid={hp_hn_m:.4f} late={hp_hn_l:.4f}")
        lines.append(f"    H_norm:  HPSR early={hpsr_hn_e:.4f} mid={hpsr_hn_m:.4f} late={hpsr_hn_l:.4f}")
        lines.append(f"    |Cv|:    HP early={hp_cv_e:.4f} mid={hp_cv_m:.4f} late={hp_cv_l:.4f}")
        lines.append(f"    |Cv|:    HPSR early={hpsr_cv_e:.4f} mid={hpsr_cv_m:.4f} late={hpsr_cv_l:.4f}")
        lines.append(f"    R_HPSR = 1 - H_HPSR,late / H_HP,late = {R_HPSR:+.4f}  {'(FLATTER)' if R_HPSR > 0 else '(SHARPER)'}")
        lines.append(f"    D = hpsr_converge - hp_converge = {D:+.4f}  {'(HPSR adds extra flattening)' if D > 0 else '(HPSR no extra benefit)'}")
        lines.append("")

        per_model_seed[(m, seed)] = {
            'hp_hn_l': hp_hn_l, 'hpsr_hn_l': hpsr_hn_l,
            'hp_hn_e': hp_hn_e, 'hpsr_hn_e': hpsr_hn_e,
            'R_HPSR': R_HPSR, 'D': D, 'n_iters': n,
            'hp_cv_l': hp_cv_l, 'hpsr_cv_l': hpsr_cv_l,
        }

lines.append("")
lines.append("=" * 130)
lines.append("CROSS-MODEL / CROSS-SEED SUMMARY")
lines.append("=" * 130)
lines.append("")

# Aggregate per model
for m in MODELS:
    entries = [(s, v) for (mm, s), v in per_model_seed.items() if mm == m]
    if not entries:
        lines.append(f"  {m}: no paired data")
        continue
    R_vals = [v['R_HPSR'] for _, v in entries]
    D_vals = [v['D'] for _, v in entries]
    R_mean, R_std = np.mean(R_vals), np.std(R_vals, ddof=1)
    D_mean, D_std = np.mean(D_vals), np.std(D_vals, ddof=1)
    lines.append(f"  {m:<14}  R_HPSR={R_mean:+.4f} +- {R_std:.4f}  |  D={D_mean:+.4f} +- {D_std:.4f}  |  seeds={[s for s,_ in entries]}")
    for s, v in entries:
        lines.append(f"    seed {s}: H_late HP={v['hp_hn_l']:.4f} HPSR={v['hpsr_hn_l']:.4f}  R={v['R_HPSR']:+.4f}  D={v['D']:+.4f}")

lines.append("")
lines.append("=" * 130)
lines.append("INTERPRETATION GUIDE")
lines.append("=" * 130)
lines.append("  R_HPSR > 0  =>  HPSR late-phase Hessian norm is LOWER than HP (flatter minima)")
lines.append("  D > 0       =>  HPSR provides EXTRA flattening beyond the natural convergence of HP training")
lines.append("  Both R_HPSR > 0 and D > 0  =>  Strong evidence that SR regularization works")
lines.append("  R_HPSR > 0 but D <= 0       =>  HPSR is flatter but only due to natural training dynamics,")
lines.append("                                  not specifically from the SR term")
lines.append("")
lines.append("  NOTE: Also check fooling rate (FR) separately — a flat loss landscape with lower FR")
lines.append("        would be a negative result (flatter but worse attack).")
lines.append("        FR logs are in: rebuttal_results/PSP_HPSR/Midstate/*/time_log.txt")

# Write
report = "\n".join(lines)
out_path = os.path.join(LOG_DIR, "hpsr_vs_hp_report.txt")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    f.write(report)
print(f"Report saved to {out_path}")
print()
print(report)
