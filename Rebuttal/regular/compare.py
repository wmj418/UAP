"""
HP vs HPSR UAP regularity comparison:
  1. Block self-similarity (Cosine + LPIPS) — 2x4 and 3x3 grids
  2. 2D autocorrelation — non-central peak strength
  3. FFT spectral entropy — frequency concentration
Higher Cosine + Lower LPIPS + Stronger autocorr peaks + Lower FFT entropy
  → more regular/repetitive spatial texture.
"""
import torch
import torch.nn.functional as F
import numpy as np
import lpips
import os, glob, re
from itertools import combinations

RESULT_DIR = "/mnt/experiment_data/tanzhi/PSP_UAP/Rebuttal/regular/result"
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison_results.txt")

device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn = lpips.LPIPS(net='vgg').to(device).eval()


def load_uap(path):
    uap = np.load(path).astype(np.float32)
    if uap.ndim == 4:
        uap = uap[0] if uap.shape[0] == 1 else uap
    if uap.ndim == 3 and uap.shape[0] != 3:
        uap = uap.transpose(2, 0, 1)
    mx = np.max(np.abs(uap))
    if mx > 1.0:
        uap = uap / 255.0
    return torch.from_numpy(uap).float().unsqueeze(0)


# ============================================================
# 1. Block self-similarity
# ============================================================

def cosine_similarity(b1, b2):
    v1 = b1.reshape(-1); v2 = b2.reshape(-1)
    v1 = v1 - v1.mean(); v2 = v2 - v2.mean()
    return F.cosine_similarity(v1, v2, dim=0).item()


def normalize_for_lpips(uap):
    scale = uap.abs().amax(dim=(1,2,3), keepdim=True).clamp_min(1e-8)
    return (uap / scale).clamp(-1, 1)


def split_into_blocks(uap, rows, cols):
    _, _, H, W = uap.shape
    bh, bw = H // rows, W // cols
    return [uap[:, :, i*bh:(i+1)*bh, j*bw:(j+1)*bw] for i in range(rows) for j in range(cols)]


def fft_cosine(b1, b2):
    """Cosine similarity of per-channel FFT magnitude between two blocks."""
    b1_np = b1.squeeze(0).cpu().numpy().astype(np.float64)
    b2_np = b2.squeeze(0).cpu().numpy().astype(np.float64)
    vals = []
    for c in range(3):
        f1 = np.abs(np.fft.fftshift(np.fft.fft2(b1_np[c]))).flatten()
        f2 = np.abs(np.fft.fftshift(np.fft.fft2(b2_np[c]))).flatten()
        f1 -= f1.mean(); f2 -= f2.mean()
        vals.append(float(np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-12)))
    return float(np.mean(vals))


def block_regularity(uap, rows, cols):
    raw = split_into_blocks(uap, rows, cols)
    lpips_blk = split_into_blocks(normalize_for_lpips(uap), rows, cols)
    cos_vals, fft_cos_vals, lp_vals = [], [], []
    for i, j in combinations(range(len(raw)), 2):
        cos_vals.append(cosine_similarity(raw[i], raw[j]))
        fft_cos_vals.append(fft_cosine(raw[i], raw[j]))
        with torch.no_grad():
            lp_vals.append(lpips_fn(lpips_blk[i].to(device), lpips_blk[j].to(device)).item())
    return float(np.mean(cos_vals)), float(np.mean(fft_cos_vals)), float(np.mean(lp_vals))


# ============================================================
# 2. 2D normalized autocorrelation
# ============================================================

def autocorr_peaks(uap, exclude_r=5, top_k=5):
    """Compute 2D normalized autocorrelation of mean-centered UAP (summed over channels).
       Return: max non-central peak, mean of top-K peaks, spacing CV.
       Stronger peaks + stable spacing = more periodic."""
    arr = uap.squeeze(0).cpu().numpy().astype(np.float64)  # [3, H, W]
    arr = arr - arr.mean(axis=(1,2), keepdims=True)
    # Per-channel autocorr, then average
    H, W = arr.shape[1], arr.shape[2]
    ac_all = np.zeros((H, W))
    for c in range(3):
        ch = arr[c]
        # FFT-based autocorrelation: IFFT(|FFT|^2)
        f = np.fft.fft2(ch, s=(2*H, 2*W))
        ac = np.fft.fftshift(np.real(np.fft.ifft2(f * np.conj(f))))
        ac = ac[:H, :W]
        # Normalize by zero-lag
        ac /= (ac[H//2, W//2] + 1e-12)
        ac_all += ac
    ac_all /= 3.0

    cy, cx = H // 2, W // 2
    # Mask out center region (radius exclude_r)
    Y, X = np.ogrid[:H, :W]
    mask = ((Y - cy)**2 + (X - cx)**2) >= exclude_r**2
    ac_masked = ac_all * mask

    # Find peaks (local maxima in masked region)
    from scipy.ndimage import maximum_filter
    local_max = (ac_all == maximum_filter(ac_all, size=7)) & mask
    peak_vals = ac_all[local_max]
    peak_coords = np.argwhere(local_max)

    if len(peak_vals) < 2:
        return {"max_peak": 0.0, "topk_mean": 0.0, "spacing_cv": 0.0, "n_peaks": len(peak_vals)}

    # Sort by value descending
    order = np.argsort(peak_vals)[::-1]
    peak_vals = peak_vals[order][:top_k]
    peak_coords = peak_coords[order][:top_k]

    max_pk = float(peak_vals[0])
    topk_mean = float(np.mean(peak_vals))

    # Peak spacing: distances from center to each peak
    dists = np.sqrt((peak_coords[:, 0] - cy)**2 + (peak_coords[:, 1] - cx)**2)
    spacing_cv = float(np.std(dists) / (np.mean(dists) + 1e-12)) if len(dists) > 1 else 0.0

    return {"max_peak": max_pk, "topk_mean": topk_mean, "spacing_cv": spacing_cv, "n_peaks": len(peak_vals)}


# ============================================================
# 3. FFT spectral entropy
# ============================================================

def fft_entropy(uap):
    """Spectral entropy of normalized 2D power spectrum.
       Lower = more concentrated frequency energy = more periodic."""
    arr = uap.squeeze(0).cpu().numpy().astype(np.float64)
    vals = []
    for c in range(3):
        f = np.abs(np.fft.fftshift(np.fft.fft2(arr[c]))) ** 2
        f = f / (f.sum() + 1e-12)
        f_flat = f.flatten()
        f_flat = f_flat[f_flat > 1e-15]
        ent = -np.sum(f_flat * np.log(f_flat))
        vals.append(ent / np.log(len(f.flatten())))  # normalize by max possible entropy
    return float(np.mean(vals))


def fft_peak_ratio(uap, frac=0.05):
    """Ratio of top-frac peak energy to total. Higher = more concentrated."""
    arr = uap.squeeze(0).cpu().numpy().astype(np.float64)
    vals = []
    for c in range(3):
        f = np.abs(np.fft.fftshift(np.fft.fft2(arr[c]))) ** 2
        total = f.sum()
        flat = np.sort(f.flatten())[::-1]
        n_peaks = max(1, int(len(flat) * frac))
        vals.append(float(flat[:n_peaks].sum() / (total + 1e-12)))
    return float(np.mean(vals))


# ============================================================
# Main
# ============================================================

def parse_model(fname):
    m = re.match(r'PSPUAP_(?:HP|HPSR)_[\d.]+_[\d.]+_\d+_(\w+)_', fname)
    return m.group(1) if m else None


if __name__ == "__main__":
    hp_files = sorted(glob.glob(os.path.join(RESULT_DIR, "PSPUAP_HP_*.npy")))
    hpsr_files = sorted(glob.glob(os.path.join(RESULT_DIR, "PSPUAP_HPSR_*.npy")))

    hp_map = {parse_model(os.path.basename(f)): f for f in hp_files if parse_model(os.path.basename(f))}
    hpsr_map = {parse_model(os.path.basename(f)): f for f in hpsr_files if parse_model(os.path.basename(f))}

    common = sorted(set(hp_map) & set(hpsr_map))
    if not common:
        print("No pairs!"); exit()

    L = []
    def W(s):
        L.append(s); print(s)

    W("=" * 110)
    W("HP vs HPSR: UAP Texture Regularity Analysis")
    W(f"Dir: {RESULT_DIR}")
    W("=" * 110)

    # ---------- Table 1: Block self-similarity ----------
    for rows, cols, label in [(2, 2, "2x2 (4 blocks)"), (2, 4, "2x4 (8 blocks)")]:
        W("")
        W(f"1. BLOCK SELF-SIMILARITY ({label})")
        W("   Higher Cosine/FFT-Cos + Lower LPIPS = more locally repetitive spatial pattern")
        W("-" * 100)
        W(f"{'Model':<14} {'HP Cos':>10} {'HPSR Cos':>10} {'HP FFT':>10} {'HPSR FFT':>10} {'HP LPIPS':>10} {'HPSR LPIPS':>10} {'Winner':>14}")
        W("-" * 90)

        for model in common:
            hp = load_uap(hp_map[model])
            hs = load_uap(hpsr_map[model])
            hp_c, hp_f, hp_l = block_regularity(hp, rows, cols)
            hs_c, hs_f, hs_l = block_regularity(hs, rows, cols)

            if hs_c > hp_c and hs_l < hp_l:
                w = "HPSR"
            elif hp_c > hs_c and hp_l < hs_l:
                w = "HP"
            else:
                w = "mixed"

            W(f"{model:<14} {hp_c:>10.4f} {hs_c:>10.4f} {hp_f:>10.4f} {hs_f:>10.4f} {hp_l:>10.4f} {hs_l:>10.4f} {w:>14}")

        W("-" * 72)

    # ---------- Table 2: Autocorrelation ----------
    W("")
    W("2. 2D AUTOCORRELATION PEAKS")
    W("   Higher non-central peak = stronger spatial periodicity")
    W("   Lower spacing CV = more regular peak intervals")
    W("-" * 90)
    W(f"{'Model':<14} {'HP maxPeak':>12} {'HPSR maxPeak':>12} {'HP top5':>10} {'HPSR top5':>10} {'HP spacCV':>10} {'HPSR spacCV':>10}")
    W("-" * 82)

    for model in common:
        hp = load_uap(hp_map[model])
        hs = load_uap(hpsr_map[model])
        hp_ac = autocorr_peaks(hp)
        hs_ac = autocorr_peaks(hs)
        W(f"{model:<14} {hp_ac['max_peak']:>12.4f} {hs_ac['max_peak']:>12.4f} "
          f"{hp_ac['topk_mean']:>10.4f} {hs_ac['topk_mean']:>10.4f} "
          f"{hp_ac['spacing_cv']:>10.4f} {hs_ac['spacing_cv']:>10.4f}")

    W("-" * 82)

    # ---------- Table 3: FFT spectral concentration ----------
    W("")
    W("3. FFT SPECTRAL CONCENTRATION")
    W("   Lower entropy = more concentrated frequency energy = more periodic")
    W("   Higher peak ratio = stronger dominant frequencies")
    W("-" * 80)
    W(f"{'Model':<14} {'HP Entropy':>12} {'HPSR Entropy':>12} {'HP PeakRatio':>14} {'HPSR PeakRatio':>14}")
    W("-" * 66)

    for model in common:
        hp = load_uap(hp_map[model])
        hs = load_uap(hpsr_map[model])
        hp_ent = fft_entropy(hp)
        hs_ent = fft_entropy(hs)
        hp_pr = fft_peak_ratio(hp, 0.05)
        hs_pr = fft_peak_ratio(hs, 0.05)
        W(f"{model:<14} {hp_ent:>12.4f} {hs_ent:>12.4f} {hp_pr:>14.4f} {hs_pr:>14.4f}")

    W("-" * 66)

    # ---------- Summary ----------
    W("")
    W("=" * 110)
    W("INTERPRETATION")
    W("=" * 110)
    W("  HPSR-UAP is MORE REGULAR if (consistent across all metrics):")
    W("    Block: HPSR Cosine > HP Cosine AND HPSR LPIPS < HP LPIPS")
    W("    Autocorr: HPSR maxPeak > HP maxPeak (stronger periodicity)")
    W("    FFT: HPSR entropy < HP entropy (more concentrated spectrum)")
    W("")
    W("  If only block metrics agree → 'HPSR exhibits stronger local spatial repetitiveness.'")
    W("  If all three agree → 'HPSR-UAP exhibits more regular and periodic texture patterns.'")

    with open(OUTPUT, "w") as f:
        f.write("\n".join(L))
    print(f"\nSaved to {OUTPUT}")
