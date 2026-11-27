import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
import lpips  # LPIPS 感知相似性
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
# download_path = '/home/ubuntu/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)
# =========================
# 0. 加载 UAP
# =========================
def load_uap(path):
    uap = np.load(path)

    if uap.ndim == 3:          # [3,H,W] -> [1,3,H,W]
        uap = np.expand_dims(uap, 0)

    uap = torch.tensor(uap).float()
    return uap

# =========================
# 1. Cosine Similarity
# =========================
def cosine_similarity(uap1, uap2):
    v1 = uap1.view(-1)
    v2 = uap2.view(-1)
    return F.cosine_similarity(v1, v2, dim=0).item()

# =========================
# 2. L2 Distance
# =========================
def l2_distance(uap1, uap2):
    return torch.norm(uap1 - uap2, p=2).item()

# =========================
# 3. SSIM（逐通道平均）
# =========================
def compute_ssim(uap1, uap2):
    u1 = uap1.squeeze().cpu().numpy()
    u2 = uap2.squeeze().cpu().numpy()

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    u1 = normalize(u1)
    u2 = normalize(u2)

    ssim_vals = [ssim(u1[c], u2[c], data_range=1.0) for c in range(u1.shape[0])]
    return float(np.mean(ssim_vals))

# =========================
# 4. 频域相似性（FFT）
# =========================
def fft_similarity(uap1, uap2):
    def fft_mag(x):
        x = x.squeeze().cpu().numpy()
        fft = np.fft.fftshift(np.fft.fft2(x, axes=(-2, -1)))
        mag = np.abs(fft)
        mag = np.log(mag + 1e-8)
        return mag.reshape(-1)

    f1 = torch.tensor(fft_mag(uap1))
    f2 = torch.tensor(fft_mag(uap2))
    return F.cosine_similarity(f1, f2, dim=0).item()

# =========================
# 5. LPIPS 相似性
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn = lpips.LPIPS(net='alex').to(device).eval()

def lpips_similarity(uap1, uap2):
    uap1 = uap1.to(device)
    uap2 = uap2.to(device)

    # LPIPS 要求输入 [-1,1]
    def normalize_for_lpips(x):
        # 先归一化到 [0,1]
        x = x - x.min()
        x = x / (x.max() + 1e-8)
        # 转到 [-1,1]
        return 2 * x - 1

    uap1_norm = normalize_for_lpips(uap1)
    uap2_norm = normalize_for_lpips(uap2)

    with torch.no_grad():
        dist = lpips_fn(uap1_norm, uap2_norm)
    return dist.item()  # 越小越相似

# =========================
# 6. 主函数
# =========================
def evaluate_uap_similarity(uap1, uap2):
    results = {}
    results["cosine"] = cosine_similarity(uap1, uap2)
    results["l2"] = l2_distance(uap1, uap2)
    results["ssim"] = compute_ssim(uap1, uap2)
    results["fft_cosine"] = fft_similarity(uap1, uap2)
    results["lpips"] = lpips_similarity(uap1, uap2)
    return results

# =========================
# 7. 主程序
# =========================
if __name__ == "__main__":
    paths = [
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/GoogleNet/PSPUAP_HPSR_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=hybrid_True.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/GoogleNet/PSP_UAP_HPSR_googlenet_hybrid_checkpoint_delta_iter_400.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/GoogleNet/PSPUAP_ORI_5.0_6_10_googlenet_dataset=imagenet_p_rate=0.55_seed=126_prior=jigsaw_True.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/GoogleNet/PSP_UAP_ORI_googlenet_jigsaw_checkpoint_delta_iter_400.npy"
    ]

    uaps = [load_uap(p) for p in paths]

    res1 = evaluate_uap_similarity(uaps[0], uaps[1])
    res2 = evaluate_uap_similarity(uaps[2], uaps[3])

    print("==== HPSR (iter vs final) ====")
    for k,v in res1.items():
        print(f"{k}: {v:.4f}")

    print("\n==== ORI (iter vs final) ====")
    for k,v in res2.items():
        print(f"{k}: {v:.4f}")