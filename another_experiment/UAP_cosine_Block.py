import torch
import torch.nn.functional as F
import numpy as np
import lpips
from itertools import combinations
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
# download_path = '/home/ubuntu/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)
# =========================
# 0. LPIPS 设置
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn = lpips.LPIPS(net='alex').to(device).eval()

# =========================
# 1. 加载 UAP
# =========================
def load_uap(path):
    uap = np.load(path)
    if uap.ndim == 3:  # [3,H,W] -> [1,3,H,W]
        uap = np.expand_dims(uap, 0)
    uap = torch.tensor(uap).float()
    return uap

# =========================
# 2. Cosine similarity
# =========================
def cosine_similarity(uap1, uap2):
    v1 = uap1.reshape(-1)
    v2 = uap2.reshape(-1)
    return F.cosine_similarity(v1, v2, dim=0).item()

# =========================
# 3. LPIPS similarity
# =========================
def lpips_similarity(uap1, uap2):
    def normalize_for_lpips(x):
        x = x - x.min()
        x = x / (x.max() + 1e-8)
        return 2 * x - 1  # [-1,1]
    uap1 = normalize_for_lpips(uap1).to(device)
    uap2 = normalize_for_lpips(uap2).to(device)
    with torch.no_grad():
        dist = lpips_fn(uap1, uap2)
    return dist.item()  # 越小越相似

# =========================
# 4. 切块函数 (4 块)
# =========================
def split_into_blocks(uap):
    B, C, H, W = uap.shape
    h_half = H // 2
    w_half = W // 2
    blocks = [
        uap[:, :, :h_half, :w_half],  # 左上
        uap[:, :, :h_half, w_half:],  # 右上
        uap[:, :, h_half:, :w_half],  # 左下
        uap[:, :, h_half:, w_half:],  # 右下
    ]
    return blocks

# =========================
# 5. Block-level Cosine/LPIPS
#    (4 块两两组合)
# =========================
def block_level_similarity(uap):
    blocks = split_into_blocks(uap)

    cos_vals = []
    lpips_vals = []

    # 两两组合，共 6 对
    for b1, b2 in combinations(blocks, 2):
        cos_vals.append(cosine_similarity(b1, b2))
        lpips_vals.append(lpips_similarity(b1, b2))

    cos_mean = float(np.mean(cos_vals))
    lpips_mean = float(np.mean(lpips_vals))
    return cos_mean, lpips_mean

# =========================
# 6. 主程序示例
# =========================
if __name__ == "__main__":
    # 替换成你的 Final / Iter UAP 路径
    paths = [
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/AlexNet/PSPUAP_HPSR_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=hybrid_True.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/iter_UAP/AlexNet/PSP_UAP_HPSR_alexnet_hybrid_checkpoint_delta_iter_400.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/Final_UAP/AlexNet/PSPUAP_ORI_1.0_6_10_alexnet_dataset=imagenet_p_rate=1.0_seed=126_prior=gauss_True.npy",
        "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_ORI/iter_UAP/AlexNet/PSP_UAP_ORI_alexnet_gauss_checkpoint_delta_iter_400.npy"
    ]

    # 加载 UAP
    uap_final_hpsr = load_uap(paths[0])
    uap_iter_hpsr  = load_uap(paths[1])
    uap_final_ori  = load_uap(paths[2])
    uap_iter_ori   = load_uap(paths[3])

    # 计算 block-level Cosine / LPIPS
    cos_final_hpsr, lpips_final_hpsr = block_level_similarity(uap_final_hpsr)
    cos_iter_hpsr, lpips_iter_hpsr   = block_level_similarity(uap_iter_hpsr)

    cos_final_ori, lpips_final_ori   = block_level_similarity(uap_final_ori)
    cos_iter_ori, lpips_iter_ori     = block_level_similarity(uap_iter_ori)

    # 输出
    print("==== HPSR Block-level similarity ====")
    print(f"Iter UAP:  Cosine: {cos_iter_hpsr:.4f}, LPIPS: {lpips_iter_hpsr:.4f}")
    print(f"Final UAP: Cosine: {cos_final_hpsr:.4f}, LPIPS: {lpips_final_hpsr:.4f}")

    print("\n==== ORI Block-level similarity ====")
    print(f"Iter UAP:  Cosine: {cos_iter_ori:.4f}, LPIPS: {lpips_iter_ori:.4f}")
    print(f"Final UAP: Cosine: {cos_final_ori:.4f}, LPIPS: {lpips_final_ori:.4f}")