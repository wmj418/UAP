import csv, numpy as np
from collections import defaultdict

# Load all data
data = defaultdict(list)  # key=(model,alpha) -> list of rows
with open('sharpness_log_v2.csv') as f:
    for row in csv.DictReader(f):
        key = (row['model'], row['alpha'])
        data[key].append(row)

models_order = ['alexnet', 'vgg16', 'vgg19', 'resnet152', 'googlenet']
lines = []

lines.append("=" * 130)
lines.append("PSP_UAP Sharpness Log — Per-Iteration Baseline vs HPSR Comparison")
lines.append("=" * 130)
lines.append("")

# ============== Section 1: Per-model iteration-aligned comparison ==============
for m in models_order:
    a0_key = (m, '0.0')
    aplus_keys = [(m, a) for a in ['0.5', '1.0'] if (m, a) in data]

    if not aplus_keys:
        continue

    # Get iteration points
    a0_iters = {int(r['iter']): r for r in data[a0_key]}

    lines.append("=" * 130)
    lines.append(f"  MODEL: {m.upper()}")
    lines.append("=" * 130)
    lines.append("")

    for aplus_key in aplus_keys:
        alpha = aplus_key[1]
        aplus_iters = {int(r['iter']): r for r in data[aplus_key]}

        lines.append(f"  --- alpha=0 vs alpha={alpha} ---")
        lines.append("")
        hdr = f"{'Iter':>6}  {'Cv_a=0':>10}  {'Cv_a>0':>10}  {'|C|_a=0':>10}  {'|C|_a>0':>10}  {'H_a=0':>10}  {'H_a>0':>10}  {'N.C_a=0':>10}  {'N.C_a>0':>10}  {'Loss_a=0':>12}  {'Loss_a>0':>12}"
        lines.append(hdr)
        lines.append("-" * 130)

        common_iters = sorted(set(a0_iters.keys()) & set(aplus_iters.keys()))
        for it in common_iters:
            r0 = a0_iters[it]
            rp = aplus_iters[it]
            cv0, cvp = float(r0['curvature_Cv']), float(rp['curvature_Cv'])
            h0, hp = float(r0['H_spectral_norm']), float(rp['H_spectral_norm'])
            nc0, ncp = float(r0['neg_lambda_min_activation']), float(rp['neg_lambda_min_activation'])
            l0, lp = float(r0['loss']), float(rp['loss'])
            lines.append(f"{it:>6}  {cv0:>10.4f}  {cvp:>10.4f}  {abs(cv0):>10.4f}  {abs(cvp):>10.4f}  {h0:>10.4f}  {hp:>10.4f}  {nc0:>10.4f}  {ncp:>10.4f}  {l0:>12.4f}  {lp:>12.4f}")
        lines.append("")

        # Phase stats
        total = len(common_iters)
        if total > 0:
            lines.append(f"  Coverage: {total} common iteration points")
            # Early phase (first 20%)
            early_cut = common_iters[int(total * 0.2)] if total >= 5 else common_iters[-1]
            mid_cut = common_iters[int(total * 0.6)] if total >= 5 else common_iters[-1]

            def avg_metric(iters, key):
                vals = []
                for it in iters:
                    if key == '|cv|':
                        vals.append(abs(float(a0_iters[it]['curvature_Cv'])))
                    elif key == '|cv|_p':
                        vals.append(abs(float(aplus_iters[it]['curvature_Cv'])))
                    elif key == 'h':
                        vals.append(float(a0_iters[it]['H_spectral_norm']))
                    elif key == 'h_p':
                        vals.append(float(aplus_iters[it]['H_spectral_norm']))
                    elif key == 'nc':
                        vals.append(float(a0_iters[it]['neg_lambda_min_activation']))
                    elif key == 'nc_p':
                        vals.append(float(aplus_iters[it]['neg_lambda_min_activation']))
                return np.mean(vals) if vals else 0

            early = [it for it in common_iters if it <= early_cut]
            mid = [it for it in common_iters if early_cut < it <= mid_cut]
            late = [it for it in common_iters if it > mid_cut]

            lines.append("")
            lines.append(f"  PHASE BREAKDOWN:")
            lines.append(f"  {'Phase':<12} {'Iters':>5}  {'|Cv|_a=0':>10}  {'|Cv|_a>0':>10}  {'H_a=0':>10}  {'H_a>0':>10}  {'N.C_a=0':>10}  {'N.C_a>0':>10}")
            lines.append(f"  {'-'*90}")
            for phase_name, phase_iters in [('Early', early), ('Mid', mid), ('Late', late)]:
                if phase_iters:
                    lines.append(f"  {phase_name:<12} {len(phase_iters):>5}  {avg_metric(phase_iters,'|cv|'):>10.4f}  {avg_metric(phase_iters,'|cv|_p'):>10.4f}  {avg_metric(phase_iters,'h'):>10.4f}  {avg_metric(phase_iters,'h_p'):>10.4f}  {avg_metric(phase_iters,'nc'):>10.4f}  {avg_metric(phase_iters,'nc_p'):>10.4f}")
        lines.append("")

# ============== Section 2: Cross-model temporal trends ==============
lines.append("=" * 130)
lines.append("CROSS-MODEL: H_norm Evolution Over Training Phases (Early / Mid / Late)")
lines.append("=" * 130)
lines.append("")

hdr = f"{'Model':<14} {'Alpha':<6} {'Early_H':>10} {'Mid_H':>10} {'Late_H':>10} {'H_Trend':>12} {'Early_|C|':>10} {'Mid_|C|':>10} {'Late_|C|':>10} {'|C|_Trend':>12}"
lines.append(hdr)
lines.append("-" * 120)

for m in models_order:
    for a in ['0.0', '0.5', '1.0']:
        if (m, a) not in data:
            continue
        rows = sorted(data[(m, a)], key=lambda r: int(r['iter']))
        total = len(rows)
        if total < 3:
            continue
        early_rows = rows[:max(1, total // 5)]
        mid_rows = rows[total // 5 : 3 * total // 5]
        late_rows = rows[3 * total // 5:]

        def avg_cv(arr):
            vals = [abs(float(r['curvature_Cv'])) for r in arr]
            return np.mean(vals) if vals else 0
        def avg_h(arr):
            vals = [float(r['H_spectral_norm']) for r in arr]
            return np.mean(vals) if vals else 0

        eh = avg_h(early_rows)
        mh = avg_h(mid_rows)
        lh = avg_h(late_rows)
        ec = avg_cv(early_rows)
        mc = avg_cv(mid_rows)
        lc = avg_cv(late_rows)

        h_trend = "RISING" if lh > eh * 1.05 else ("FALLING" if lh < eh * 0.95 else "STABLE")
        c_trend = "RISING" if lc > ec * 1.05 else ("FALLING" if lc < ec * 0.95 else "STABLE")
        label = "BASELINE" if a == '0.0' else f"HPSR a={a}"
        lines.append(f"{m:<14} {label:<6} {eh:>10.4f} {mh:>10.4f} {lh:>10.4f} {h_trend:>12} {ec:>10.4f} {mc:>10.4f} {lc:>10.4f} {c_trend:>12}")

# ============== Section 3: Gradient norm ratio (loss - loss_near) over time ==============
lines.append("")
lines.append("=" * 130)
lines.append("SR LOSS MAGNITUDE: ||loss - loss_near|| Over Iterations (sharpness signal strength)")
lines.append("=" * 130)
lines.append("")

for m in models_order:
    for a in ['0.5', '1.0']:
        if (m, a) not in data:
            continue
        rows = sorted(data[(m, a)], key=lambda r: int(r['iter']))
        diffs = [abs(float(r['loss']) - float(r['loss_near'])) for r in rows]
        total = len(diffs)
        if total < 3:
            continue
        e_diff = np.mean(diffs[:max(1, total // 5)])
        m_diff = np.mean(diffs[total // 5 : 3 * total // 5])
        l_diff = np.mean(diffs[3 * total // 5:])
        lines.append(f"  {m:<14} alpha={a:<4}  Early |L-Ln|={e_diff:.4f}  Mid={m_diff:.4f}  Late={l_diff:.4f}")

# Write output
output = '\n'.join(lines)
with open('sharpness_analysis_report.txt', 'w') as f:
    f.write(output)
print(output)
