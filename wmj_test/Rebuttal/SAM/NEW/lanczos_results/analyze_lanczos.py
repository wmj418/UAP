"""
Analyze Lanczos paired results: HP vs HPSR on J_base.
New CSV format: hp_lmin_{s}, hp_lmax_{s}, hp_spec_{s}, hpsr_lmin_{s}, hpsr_lmax_{s}, hpsr_spec_{s}
"""
import numpy as np
import pandas as pd
import glob
import os

RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
NSETS = 10

for fpath in sorted(glob.glob(os.path.join(RESULTS_DIR, "lanczos_paired_*.csv"))):
    model = os.path.basename(fpath).replace("lanczos_paired_", "").replace(".csv", "")
    df = pd.read_csv(fpath)
    if len(df) < 2:
        continue
    # Skip old-format files (eq_hp_*, ad_hp_* etc.)
    if "eq_hp_0" in df.columns:
        print(f"  [SKIP] {fpath} — old CSV format (eq_hp_*/ad_hp_*), not analyzed")
        continue

    rows = []
    for i in range(1, len(df)):
        it = int(df.iloc[i]["iter"])
        # Per-prior paired deltas
        delta_lmax = []
        delta_spec = []
        hp_lx = []
        hpsr_lx = []
        hp_sp = []
        hpsr_sp = []
        for s in range(NSETS):
            hp_lmin_s  = df.iloc[i][f"hp_lmin_{s}"]
            hp_lmax_s  = df.iloc[i][f"hp_lmax_{s}"]
            hp_spec_s  = df.iloc[i][f"hp_spec_{s}"]
            hpsr_lmin_s = df.iloc[i][f"hpsr_lmin_{s}"]
            hpsr_lmax_s = df.iloc[i][f"hpsr_lmax_{s}"]
            hpsr_spec_s = df.iloc[i][f"hpsr_spec_{s}"]
            hp_lx.append(hp_lmax_s)
            hpsr_lx.append(hpsr_lmax_s)
            hp_sp.append(hp_spec_s)
            hpsr_sp.append(hpsr_spec_s)
            delta_lmax.append(hpsr_lmax_s - hp_lmax_s)
            delta_spec.append(hpsr_spec_s - hp_spec_s)

        rows.append({
            "iter": it,
            "hp_lmax_med": np.median(hp_lx),
            "hpsr_lmax_med": np.median(hpsr_lx),
            "hp_spec_med": np.median(hp_sp),
            "hpsr_spec_med": np.median(hpsr_sp),
            "delta_lmax": np.median(delta_lmax),  # paired per-prior, then median
            "delta_spec": np.median(delta_spec),
        })

    n = len(rows)
    groups = {
        "Early": slice(0, n // 3),
        "Mid": slice(n // 3, 2 * n // 3),
        "Late": slice(2 * n // 3, n),
    }

    print(f"\n{'='*105}")
    print(f"Model: {model}  |  {n} paired checkpoints  |  J_base = (1/3)(J_gauss+J_jigsaw+J_perlin)")
    print(f"{'='*105}")
    header = (f"{'Stage':<10} {'HP λ_max':>12} {'HPSR λ_max':>12} "
              f"{'Δλ_max(med)':>14} {'Δ||H||_2(med)':>14} {'HPSR<HP(λ)':>12} {'HPSR<HP(spec)':>14}")
    print(header)
    print("-" * len(header))

    for name, sl in groups.items():
        rs = rows[sl]
        hp_lx  = float(np.median([r["hp_lmax_med"]   for r in rs]))
        hs_lx  = float(np.median([r["hpsr_lmax_med"] for r in rs]))
        dlx    = float(np.median([r["delta_lmax"]    for r in rs]))
        dsp    = float(np.median([r["delta_spec"]    for r in rs]))
        n_lx   = sum(1 for r in rs if r["delta_lmax"] < 0)
        n_sp   = sum(1 for r in rs if r["delta_spec"] < 0)
        t      = len(rs)
        print(f"{name:<10} {hp_lx:>12.4f} {hs_lx:>12.4f} {dlx:>+14.4f} {dsp:>+14.4f} {n_lx:>5}/{t:<5}   {n_sp:>5}/{t:<5}")

    all_r = rows
    hp_lx  = float(np.median([r["hp_lmax_med"]   for r in all_r]))
    hs_lx  = float(np.median([r["hpsr_lmax_med"] for r in all_r]))
    dlx    = float(np.median([r["delta_lmax"]    for r in all_r]))
    dsp    = float(np.median([r["delta_spec"]    for r in all_r]))
    n_lx   = sum(1 for r in all_r if r["delta_lmax"] < 0)
    n_sp   = sum(1 for r in all_r if r["delta_spec"] < 0)
    print("-" * len(header))
    print(f"{'Overall':<10} {hp_lx:>12.4f} {hs_lx:>12.4f} {dlx:>+14.4f} {dsp:>+14.4f} {n_lx:>5}/{n:<5}   {n_sp:>5}/{n:<5}")

    # HPSR-only trend
    e_lx = float(np.median([r["hpsr_lmax_med"] for r in rows[groups["Early"]]]))
    l_lx = float(np.median([r["hpsr_lmax_med"] for r in rows[groups["Late"]]]))
    e_sp = float(np.median([r["hpsr_spec_med"] for r in rows[groups["Early"]]]))
    l_sp = float(np.median([r["hpsr_spec_med"] for r in rows[groups["Late"]]]))
    print(f"  HPSR λ_max: {e_lx:.4f} -> {l_lx:.4f}  |  HPSR ||H||_2: {e_sp:.4f} -> {l_sp:.4f}")
    # Per-stage win counts
    good = 0
    for name, sl in groups.items():
        w = sum(1 for r in rows[sl] if r["delta_spec"] < 0)
        t = sl.stop - sl.start
        ok = w > t // 2
        if ok: good += 1
        print(f"  {name:<8}: HPSR ||H||_2 < HP in {w:>3}/{t:<3} {'[OK]' if ok else ''}")
    print(f"  => HPSR lower curvature in {good}/3 stages")

    print(f"\n  Interpretation:")
    print(f"    Δλ_max < 0 → HPSR has lower dominant positive curvature on J_base")
    print(f"    Δ||H||_2 < 0 → HPSR has lower overall spectral norm")
    print(f"    Only when BOTH decrease consistently → 'HPSR finds solutions with lower local curvature'")
