import numpy as np
import torch
import lpips


# =========================
# Load
# =========================

def load_npy(path):
    return np.load(path)


# =========================
# Cosine similarity
# =========================

def cosine_similarity(x, y, eps=1e-12):

    x = x.flatten().astype(np.float64)
    y = y.flatten().astype(np.float64)

    x = x - x.mean()
    y = y - y.mean()

    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + eps)


# =========================
# L2 distance
# =========================

def l2_distance(x, y):
    return np.linalg.norm(x - y)


# =========================
# LPIPS utils
# =========================

def to_tensor(x):

    x = np.array(x)

    # ===== ensure shape (3, H, W)
    if x.ndim == 2:
        x = np.stack([x, x, x], axis=0)

    if x.ndim == 3 and x.shape[0] != 3:
        x = x.transpose(2, 0, 1)

    x = torch.from_numpy(x).float()

    # ===== ensure NO double batch dimension
    if x.ndim == 3:
        x = x.unsqueeze(0)

    # normalize to [-1, 1]
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    x = x * 2 - 1

    return x


def lpips_distance(x, y, loss_fn):

    x = to_tensor(x)
    y = to_tensor(y)

    with torch.no_grad():
        d = loss_fn(x, y)

    return d.item()


# =========================
# Main analysis
# =========================

def compare_metrics(uap_path, grad_path, eps=0.01, K=5):

    loss_fn = lpips.LPIPS(net='vgg')

    uap = load_npy(uap_path)
    grad = load_npy(grad_path)

    # ===== REAL
    cos_uap_grad = cosine_similarity(uap, grad)
    l2_uap_grad = l2_distance(uap, grad)
    lpips_uap_grad = lpips_distance(uap, grad, loss_fn)

    print("\n===== REAL (UAP vs GRAD) =====")
    print(f"Cosine : {cos_uap_grad:.6f}")
    print(f"L2     : {l2_uap_grad:.6f}")
    print(f"LPIPS  : {lpips_uap_grad:.6f}")

    # ===== RANDOM BASELINE
    cos_list = []
    l2_list = []
    lpips_list = []

    for _ in range(K):

        noise = np.random.uniform(-eps, eps, uap.shape)
        r = uap + noise

        cos_list.append(cosine_similarity(r, grad))
        l2_list.append(l2_distance(r, grad))
        lpips_list.append(lpips_distance(r, grad, loss_fn))

    cos_list = np.array(cos_list)
    l2_list = np.array(l2_list)
    lpips_list = np.array(lpips_list)

    print("\n===== RANDOM BASELINE =====")
    print(f"Cosine mean: {cos_list.mean():.6f} ± {cos_list.std():.6f}")
    print(f"L2     mean: {l2_list.mean():.6f} ± {l2_list.std():.6f}")
    print(f"LPIPS  mean: {lpips_list.mean():.6f} ± {lpips_list.std():.6f}")


# =========================
# Entry
# =========================

if __name__ == "__main__":

    # uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_alexnet_uap_iter1000.npy"
    # grad_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_alexnet_uap_near_iter1000.npy"
    # uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_vgg16_uap_iter1000.npy"
    # grad_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_vgg16_uap_near_iter1000.npy"
    uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_vgg19_uap_iter1000.npy"
    grad_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_vgg19_uap_near_iter1000.npy"
    # uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_googlenet_uap_iter1000.npy"
    # grad_path = "/mnt/experiment_data/tanzhi/UAP_DATA/UAP_snapshots/psp_googlenet_uap_near_iter1000.npy"
    compare_metrics(uap_path, grad_path, eps=0.01, K=5)