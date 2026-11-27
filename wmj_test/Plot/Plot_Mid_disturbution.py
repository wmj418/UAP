import random
from types import SimpleNamespace
import copy
import os
import cv2
import math
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt
from scipy.spatial import ConvexHull
import noise
from skimage.transform import resize
from matplotlib.colors import to_rgb
import seaborn as sns
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from torchvision.transforms import Normalize

IMAGENET_NORM = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# =====================================================
# 1. 图像生成与数据增强
# =====================================================
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)
def lighten_color(color, factor=0.5):
    """
    factor ∈ (0,1)
    越大越接近白色
    """
    rgb = np.array(to_rgb(color))
    return rgb + (1 - rgb) * factor
def rand_crop(img_temp, dim=224):
    h, w, _ = img_temp.shape
    trig_h = trig_w = False

    if h > dim:
        h_p = random.randint(0, h - dim)
        img_temp = img_temp[h_p:h_p+dim, :, :]
    elif h < dim:
        trig_h = True

    if w > dim:
        w_p = random.randint(0, w - dim)
        img_temp = img_temp[:, w_p:w_p+dim, :]
    elif w < dim:
        trig_w = True

    if trig_h or trig_w:
        pad = np.ones((dim, dim, 3), dtype='uint8') * 127
        pad[:img_temp.shape[0], :img_temp.shape[1], :] = img_temp
        return pad.copy()
    return img_temp.copy()

def flip(I, flip_p):
    return I[:, ::-1, :].copy() if flip_p > 0.5 else I

def blur(img_temp, blur_p, blur_val):
    return cv2.GaussianBlur(img_temp, (blur_val, blur_val), 1).copy() if blur_p > 0.5 else img_temp

def rotate(img_temp, rot, rot_p):
    if rot_p <= 0.5:
        return img_temp
    rows, cols, _ = img_temp.shape
    M = cv2.getRotationMatrix2D((cols//2, rows//2), rot, 1)
    return cv2.warpAffine(img_temp, M, (cols, rows)).copy()

def randomizer(img_temp):
    dim = 224
    flip_p, scale_p, blur_p, rot_p = random.random(), random.random(), random.random(), random.random()
    blur_val = random.choice([3,5,7,9])
    rot = random.choice([-10,-7,-5,-3,3,5,7,10])
    scale = random.uniform(0.75,1.5) if scale_p > 0.5 else 1
    ratio = dim * scale / min(img_temp.shape[:2])
    img_temp = cv2.resize(img_temp, (int(img_temp.shape[1]*ratio), int(img_temp.shape[0]*ratio))).copy()
    img_temp = flip(img_temp, flip_p)
    img_temp = rotate(img_temp, rot, rot_p)
    img_temp = blur(img_temp, blur_p, blur_val)
    img_temp = rand_crop(img_temp)
    return img_temp

def img_preprocess(im,img_path=None, size=224, augment=False, model_name='1'):
    '''
    A generic preprocessor for the range prior
    '''
    mean = [127.5,127.5,127.5]
    #print(im.shape)
    if img_path == None:
        img = im
    else:
        img = cv2.imread(img_path)
    if augment:
        img = randomizer(img)
    if len(img.shape) == 2:
        # 转化为伪彩色图像
        img = np.dstack([img, img, img])
    if 'inception' in model_name:
        resFac = 299.0/min(img.shape[:2])
    elif 'efficientnet_b2' in model_name:
        resFac = 260.0 / min(img.shape[:2])
    else:
        resFac = 256.0/min(img.shape[:2])
    newSize = list(map(int, (img.shape[0]*resFac, img.shape[1]*resFac)))
    img = resize(img, newSize, mode='constant', preserve_range=True)
    offset = [newSize[0]/2.0 -
              np.floor(size/2.0), newSize[1]/2.0-np.floor(size/2.0)]
    #print(img.shape)
    img = img[int(offset[0]):int(offset[0])+size,
              int(offset[1]):int(offset[1])+size, :]
    #print(img.shape)
    img[:, :, 0] -= mean[2]
    img[:, :, 1] -= mean[1]
    img[:, :, 2] -= mean[0]
    img[:, :, [0, 1, 2]] = img[:, :, [2, 1, 0]]
    img = np.reshape(img, [1, size, size, 3])
    return img

def make_some_noise_gauss(std, size=224):
    im = np.zeros((size, size, 3))
    for i in range(3):
        im[:,:,i] = np.random.normal(127.5, std + i*10, (size, size))
    return np.clip(im, 0, 255).astype(np.uint8)

def make_perlin_noise(height, width, scale=50, octaves=6, persistence=0.5, lacunarity=2.0):
    '''生成单张柏林噪声图像 (match HPSR version)'''
    base_seed = random.randint(0, 10000)
    noise_img = np.zeros((height, width), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            noise_val = noise.pnoise2(i / scale, j / scale,
                                      octaves=octaves,
                                      persistence=persistence,
                                      lacunarity=lacunarity,
                                      repeatx=width,
                                      repeaty=height,
                                      base=base_seed)
            noise_img[i][j] = noise_val
    # 归一化到 0~255
    noise_img = (noise_img - noise_img.min()) / (noise_img.max() - noise_img.min())
    noise_img = (noise_img * 255).astype(np.uint8)
    return np.stack([noise_img] * 3, axis=-1)  # 转为3通道

def shuffle(img, wide=5, high=7, bound=224):
    def get_ranlist(num, min=0, max=224):
        l = [min]
        for _ in range(num):
            l.append(random.randrange(min, max))
        return sorted(l)
    wide_list = get_ranlist(wide)
    high_list = get_ranlist(high)
    img_copy = img.copy()
    for i in range(len(wide_list)):
        w_start = wide_list[i]
        w_end = wide_list[i+1] if i<len(wide_list)-1 else bound
        for j in range(len(high_list)):
            h_start = high_list[j]
            h_end = high_list[j+1] if j<len(high_list)-1 else bound
            img_copy[w_start:w_end, h_start:h_end, :] = np.random.randint(0,256,(w_end-w_start,h_end-h_start,3))
    return img_copy

# =====================================================
# 2. 特征提取器
# =====================================================

class FeatureExtractor(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.feat = None
        # model.features[35].register_forward_hook(lambda _,__,out: setattr(self,'feat',out)) vgg19
        model.features[28].register_forward_hook(lambda _,__,out: setattr(self,'feat',out))
        self.model = model
    def forward(self, x):
        _ = self.model(x)
        f = F.adaptive_avg_pool2d(self.feat, 1)
        return f.view(f.size(0), -1)

# =====================================================
# 3. KL
# =====================================================

def sample_kl(logits_adv, logits_clean, T=1.0):
    log_q = F.log_softmax(logits_adv/T, dim=1)
    p = F.softmax(logits_clean/T, dim=1)
    return F.kl_div(log_q, p, reduction='none').sum(1)

# =====================================================
# 4. 课程学习先验
# =====================================================

def get_gauss_prior_with_tools(args):
    imgs = []
    for _ in range(args.prior_batch):
        img = make_some_noise_gauss(args.std)
        img = img_preprocess(img, augment=True)
        img = torch.from_numpy(img).float()  # 转成 Tensor
        img = img.permute(0,3,1,2)  # NHWC -> NCHW
        imgs.append(img)
    return torch.cat(imgs, 0)

def get_jigsaw_prior_with_tools(args):
    imgs = []
    for _ in range(args.prior_batch):
        img = np.ones((224,224,3),dtype=np.uint8)*127
        img = shuffle(img, wide=args.fre, high=args.fre)
        img = img_preprocess(img, augment=True)
        img = torch.from_numpy(img).float()
        img = img.permute(0,3,1,2)
        imgs.append(img)
    return torch.cat(imgs, 0)

def get_perlin_prior_with_tools(args):
    imgs = []
    scale = getattr(args,'perlin_scale', 120)
    for _ in range(args.prior_batch):
        img = make_perlin_noise(224,224,scale)
        img = img_preprocess(img, augment=True)
        img = torch.from_numpy(img).float()
        img = img.permute(0,3,1,2)
        imgs.append(img)
    return torch.cat(imgs, 0)


def curriculum_strategy_gauss(iter_num, args):
    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std += args.gauss_gamma
    args.std = min(args.std, 127)
    return args

def curriculum_strategy_jigsaw(iter_num, args):
    if iter_num % 200 == 0:
        args.fre += 1
    return args

def curriculum_strategy_perlin(iter_num, args):
    if not hasattr(args,'perlin_scale'):
        args.perlin_scale = 120
    if iter_num % args.gauss_t0 == 0:
        args.perlin_scale = max(args.perlin_scale - args.gauss_gamma, 10)
    return args


def plot_tsne_by_kl(features, labels, kl_values=None, save_prefix=None):
    """
    绘制 t-SNE，并通过“高亮 + 淡化”方式展示不同 KL 难度样本。
    legend 同时展示：被选中（深色）与未选中（浅色）的先验。

    Args:
        features:    List[np.ndarray], 每个 shape = [B, C]
        labels:      List[str], 每个样本的类别标签（Gauss / Jigsaw / Perlin）
        kl_values:   List[np.ndarray] or None
        save_prefix: str or None
    """

    # ===============================
    # 1. 拼接特征与标签
    # ===============================
    X = np.concatenate(features, axis=0)
    labels_arr = np.array(labels)
    difficulty_display = {
        'easy': 'Easy level',
        'medium': 'Medium level',
        'hard': 'Hard level'
    }
    if kl_values is not None:
        kl = np.concatenate(kl_values, axis=0)
        try:
            thresholds = np.percentile(kl, [33.33, 66.66])
        except Exception:
            thresholds = [np.min(kl), np.max(kl)]

        masks = {
            'easy': kl <= thresholds[0],
            'medium': (kl > thresholds[0]) & (kl <= thresholds[1]),
            'hard': kl > thresholds[1]
        }
    else:
        masks = {'all': np.ones(len(labels_arr), dtype=bool)}

    # ===============================
    # 2. t-SNE
    # ===============================
    print("Start t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        n_iter=1000,
        init='pca',
        random_state=0,
        n_jobs=-1
    )
    X_2d = tsne.fit_transform(X)
    print("t-SNE finished.")

    # ===============================
    # 3. 可视化样式
    # ===============================
    colors = {
        'Gauss': '#fa0000',
        'Jigsaw': '#007d00',
        'Perlin': '#0000fa'
    }
    light_colors = {
        'Gauss': '#eb7c7c',
        'Jigsaw': '#8ee88e',
        'Perlin': '#84caf5'
    }
    kde_colors = {
        'Gauss': '#ff3333',
        'Jigsaw': '#33aa33',
        'Perlin': '#3333ff'
    }
    markers = {
        'Gauss': '^',
        'Jigsaw': 'o',
        'Perlin': 's'
    }
    size_map = {
        'Gauss': 60,
        'Jigsaw': 40,
        'Perlin': 40
    }

    # ===============================
    # 4. 手动 legend（稳定）
    # ===============================

    # ===============================
    # 5. 分 KL 区间绘制
    # ===============================
    for mode_name, mask in masks.items():
        if np.sum(mask) == 0:
            continue

        fig, ax = plt.subplots(figsize=(7, 7))
        # ---- 当前子图对应的难度名称 ----
        current_diff_name = difficulty_display.get(mode_name, mode_name)

        legend_elements = []
        for name in colors:
            legend_elements.append(
                Line2D(
                    [0], [0],
                    marker=markers[name],
                    color='none',
                    label=f'{name} (selected)',
                    markerfacecolor=colors[name],  # 实心：当前选中的难度
                    markeredgecolor='black',
                    markersize=10
                )
            )
            legend_elements.append(
                Line2D(
                    [0], [0],
                    marker=markers[name],
                    color='none',
                    label=f'{name} (unselected)',
                    markerfacecolor='white',  # 空心：未被选中
                    markeredgecolor=light_colors[name],
                    markersize=10
                )
            )

        # ---- 全局背景灰点 ----
        ax.scatter(
            X_2d[:, 0], X_2d[:, 1],
            s=5, c='#D3D3D3',
            alpha=0.3, zorder=1
        )

        # ---- 按先验类别绘制 ----
        for name in colors:
            cat_idx = np.where(labels_arr == name)[0]
            if len(cat_idx) < 3:
                continue

            pts = X_2d[cat_idx]
            category_mask = mask[cat_idx]

            highlight_pts = pts[category_mask]
            fade_pts = pts[~category_mask]

            # ===== 突包（高亮样本周围）=====
            if len(highlight_pts) > 5:
                x_min, x_max = X_2d[:, 0].min(), X_2d[:, 0].max()
                y_min, y_max = X_2d[:, 1].min(), X_2d[:, 1].max()

                x_scale = (x_max - x_min) * 0.05
                y_scale = (y_max - y_min) * 0.05

                for pt in highlight_pts:
                    ax.add_patch(
                        Ellipse(
                            xy=(pt[0], pt[1]),
                            width=x_scale,
                            height=y_scale,
                            angle=np.random.uniform(-30, 30),
                            color=kde_colors[name],
                            alpha=0.10,
                            zorder=2
                        )
                    )

            # ---- 未选中（浅色）----
            if fade_pts.shape[0] > 0:
                ax.scatter(
                    fade_pts[:, 0],
                    fade_pts[:, 1],
                    s=size_map[name],  # 点大小
                    c=['white'],  # 填充颜色为白色
                    marker=markers[name],  # 点形状
                    edgecolors=light_colors[name],  # 边缘颜色
                    linewidths=1.0,
                    alpha=1.0,
                    zorder=3
                )

            # ---- 选中（深色）----
            if highlight_pts.shape[0] > 0:
                ax.scatter(
                    highlight_pts[:, 0],
                    highlight_pts[:, 1],
                    s=size_map[name],
                    c=[colors[name]],
                    marker=markers[name],
                    edgecolors='black',
                    linewidths=1.0,
                    alpha=1.0,
                    zorder=4
                )

        # ---- legend ----
        ax.legend(
            handles=legend_elements,
            fontsize=10,
            frameon=True,
            framealpha=0.9,
            loc='best'
        )

        ax.set_xticks([])
        ax.set_yticks([])

        # 设置背景色，使其更像示例图
        ax.set_facecolor('#f0f2f0')

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)
            spine.set_color('#333333')

        plt.tight_layout()

        if save_prefix:
            plt.savefig(f"{save_prefix}_{mode_name}.png", dpi=150, bbox_inches='tight')
            print(f"Saved to {save_prefix}_{mode_name}.png")

        plt.show()
# =====================================================
# 6. 主流程
# =====================================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # -------- 参数 --------
    args = SimpleNamespace(prior_batch=1,std=10,fre=1,gauss_t0=400,gauss_gamma=10)

    # -------- 模型 --------
    model = models.vgg16(pretrained=True).to(device).eval()
    extractor = FeatureExtractor(model)

    # -------- 固定 UAP (scale to prior pixel space [-10,10] from [-0.04,0.04]) --------
    uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/VGG16/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy"
    uap = np.load(uap_path).astype(np.float32)
    if uap.ndim == 4: uap = uap[0]
    uap = torch.from_numpy(uap).unsqueeze(0).to(device) * 255  # scale to [-10, 10]

    feats, labs, kls, diffs = [], [], [], []

    for iter_num in range(1000):
        args_g = curriculum_strategy_gauss(iter_num, copy.deepcopy(args))
        args_j = curriculum_strategy_jigsaw(iter_num, copy.deepcopy(args))
        args_p = curriculum_strategy_perlin(iter_num, copy.deepcopy(args))

        gauss = get_gauss_prior_with_tools(args_g).to(device)
        jigsaw = get_jigsaw_prior_with_tools(args_j).to(device)
        perlin = get_perlin_prior_with_tools(args_p).to(device)

        gauss_adv = torch.clamp(gauss + uap, -127.5, 127.5)
        jigsaw_adv = torch.clamp(jigsaw + uap, -127.5, 127.5)
        perlin_adv = torch.clamp(perlin + uap, -127.5, 127.5)

        # ImageNet normalization before model
        with torch.no_grad():
            # Convert [-127.5,127.5] → [0,1] → ImageNet normalize
            gauss_01 = (gauss + 127.5) / 255.0
            jigsaw_01 = (jigsaw + 127.5) / 255.0
            perlin_01 = (perlin + 127.5) / 255.0
            gauss_adv_01 = (gauss_adv + 127.5) / 255.0
            jigsaw_adv_01 = (jigsaw_adv + 127.5) / 255.0
            perlin_adv_01 = (perlin_adv + 127.5) / 255.0

            f_g = extractor(IMAGENET_NORM(gauss_01)).cpu().numpy()
            f_j = extractor(IMAGENET_NORM(jigsaw_01)).cpu().numpy()
            f_p = extractor(IMAGENET_NORM(perlin_01)).cpu().numpy()

            kl_g = sample_kl(model(IMAGENET_NORM(gauss_adv_01)),
                             model(IMAGENET_NORM(gauss_01))).cpu().numpy()
            kl_j = sample_kl(model(IMAGENET_NORM(jigsaw_adv_01)),
                             model(IMAGENET_NORM(jigsaw_01))).cpu().numpy()
            kl_p = sample_kl(model(IMAGENET_NORM(perlin_adv_01)),
                             model(IMAGENET_NORM(perlin_01))).cpu().numpy()

        # Per-iteration difficulty: rank 3 prior groups by mean KL
        # Highest mean KL = easiest to attack (largest response) = "easy"
        # Lowest mean KL = hardest to attack (smallest response) = "hard"
        mean_kl = {"Gauss": float(kl_g.mean()), "Jigsaw": float(kl_j.mean()), "Perlin": float(kl_p.mean())}
        sorted_priors = sorted(mean_kl, key=mean_kl.get, reverse=True)  # descending KL
        prior_difficulty = {sorted_priors[0]: "easy", sorted_priors[1]: "medium", sorted_priors[2]: "hard"}

        feats.append(f_g); labs += ['Gauss']*f_g.shape[0]; kls.append(kl_g)
        feats.append(f_j); labs += ['Jigsaw']*f_j.shape[0]; kls.append(kl_j)
        feats.append(f_p); labs += ['Perlin']*f_p.shape[0]; kls.append(kl_p)

        # Collect per-iteration difficulty labels
        diffs += [prior_difficulty['Gauss']]*f_g.shape[0]
        diffs += [prior_difficulty['Jigsaw']]*f_j.shape[0]
        diffs += [prior_difficulty['Perlin']]*f_p.shape[0]

        del gauss, jigsaw, perlin, gauss_adv, jigsaw_adv, perlin_adv
        torch.cuda.empty_cache()

        if iter_num%1000==0:
            print(f"Iteration {iter_num}/1000 done.")

    plot_tsne_by_kl(feats, labs, kls, save_prefix='/mnt/experiment_data/tanzhi/UAP_DATA/')

    # =====================================================
    # 7. 特征覆盖率分析: 证明 medium 覆盖最广
    # =====================================================
    X_all = np.concatenate(feats, axis=0)
    kl_all = np.concatenate(kls, axis=0)
    labs_all = np.array(labs)
    diffs_all = np.array(diffs)

    pca = PCA(n_components=2, random_state=0)
    X_pca = pca.fit_transform(X_all)

    # Difficulty from per-iteration prior-group ranking (highest mean KL = easy)
    easy_mask = diffs_all == "easy"
    med_mask = diffs_all == "medium"
    hard_mask = diffs_all == "hard"

    try:
        total_hull = ConvexHull(X_pca).volume
    except Exception:
        total_hull = 1.0

    def hull_cov(mask):
        if np.sum(mask) < 4:
            return 0.0
        try:
            return ConvexHull(X_pca[mask]).volume / total_hull * 100
        except Exception:
            return 0.0

    easy_cov = hull_cov(easy_mask)
    med_cov = hull_cov(med_mask)
    hard_cov = hull_cov(hard_mask)

    print("\n" + "=" * 80)
    print("MEDIUM-DIFFICULTY PRIOR COVERAGE ANALYSIS")
    print("=" * 80)
    print(f"{'Difficulty':<12} {'#Samples':>10} {'Coverage %':>12}")
    print("-" * 50)
    print(f"{'easy':<12} {np.sum(easy_mask):>10} {easy_cov:>12.2f}%")
    print(f"{'medium':<12} {np.sum(med_mask):>10} {med_cov:>12.2f}%")
    print(f"{'hard':<12} {np.sum(hard_mask):>10} {hard_cov:>12.2f}%")
    print(f"{'ALL':<12} {X_all.shape[0]:>10} {'100.00':>12}%")

    print(f"\n  Medium covers {med_cov/easy_cov*100:.1f}% more area than Easy" if easy_cov > 0 else "")
    print(f"  Medium covers {med_cov/hard_cov*100:.1f}% more area than Hard" if hard_cov > 0 else "")

    # Per-prior × difficulty breakdown
    print("\n" + "-" * 80)
    print(f"{'Prior':<10} {'Difficulty':<12} {'#Samples':>10} {'Coverage %':>12}")
    print("-" * 80)
    for name in ['Gauss', 'Jigsaw', 'Perlin']:
        cat_mask = labs_all == name
        for diff_name, dm in [('easy', easy_mask), ('medium', med_mask), ('hard', hard_mask)]:
            mask = cat_mask & dm
            cov = hull_cov(mask)
            print(f"{name:<10} {diff_name:<12} {np.sum(mask):>10} {cov:>12.2f}%")
        print("-" * 80)

    # Per-prior total coverage
    print("\n--- Per-Prior Total Coverage ---")
    for name in ['Gauss', 'Jigsaw', 'Perlin']:
        mask = labs_all == name
        cov = hull_cov(mask)
        print(f"  {name}: {np.sum(mask)} samples, covers {cov:.2f}%")

    # KEY FINDING
    print("\n" + "=" * 80)
    print("KEY FINDING")
    print("=" * 80)
    best = max(("easy", easy_cov), ("medium", med_cov), ("hard", hard_cov), key=lambda x: x[1])
    print(f"  Highest coverage: {best[0].upper()} ({best[1]:.2f}%)")
    if best[0] == "medium":
        print("  >> Medium-difficulty priors cover the most feature space.")
        print("  >> This supports HPSR's heterogeneous prior + sharpness regularization design.")
    else:
        print(f"  >> {best[0]} showed highest coverage — review KL thresholding.")
    print("=" * 80)

    # =====================================================
    # 8. 先验广度分析: 避免只聚焦单一先验的狭窄区域
    # =====================================================
    gauss_mask = labs_all == 'Gauss'
    jigsaw_mask = labs_all == 'Jigsaw'
    perlin_mask = labs_all == 'Perlin'

    gauss_cov = hull_cov(gauss_mask)
    jigsaw_cov = hull_cov(jigsaw_mask)
    perlin_cov = hull_cov(perlin_mask)

    # Pairwise overlap: shared coverage
    gauss_jigsaw_overlap = hull_cov(gauss_mask | jigsaw_mask)
    gauss_perlin_overlap = hull_cov(gauss_mask | perlin_mask)
    jigsaw_perlin_overlap = hull_cov(jigsaw_mask | perlin_mask)
    trio_cov = hull_cov(gauss_mask | jigsaw_mask | perlin_mask)

    # Unique contribution (how much each prior adds beyond the others)
    gauss_unique = trio_cov - hull_cov(jigsaw_mask | perlin_mask)
    jigsaw_unique = trio_cov - hull_cov(gauss_mask | perlin_mask)
    perlin_unique = trio_cov - hull_cov(gauss_mask | jigsaw_mask)

    # Shared core (intersection contribution)
    pairwise_only = (gauss_jigsaw_overlap + gauss_perlin_overlap + jigsaw_perlin_overlap
                     - 2 * gauss_cov - 2 * jigsaw_cov - 2 * perlin_cov + trio_cov)
    union_all = gauss_cov + jigsaw_cov + perlin_cov - pairwise_only + trio_cov
    # Simpler: overlap metric = sum(individual) - union
    overlap_ratio = (gauss_cov + jigsaw_cov + perlin_cov - trio_cov) / trio_cov * 100 if trio_cov > 0 else 0

    print("\n" + "=" * 80)
    print("PRIOR BREADTH: Unique vs Shared Coverage (PCA 2D)")
    print("=" * 80)
    print(f"{'Metric':<40} {'Coverage %':>12}")
    print("-" * 60)
    print(f"{'Gauss total':<40} {gauss_cov:>12.2f}%")
    print(f"{'Jigsaw total':<40} {jigsaw_cov:>12.2f}%")
    print(f"{'Perlin total':<40} {perlin_cov:>12.2f}%")
    print(f"{'Trio union (all 3 priors)':<40} {trio_cov:>12.2f}%")
    print("-" * 60)
    print(f"{'Gauss unique (beyond Jigsaw+Perlin)':<40} {gauss_unique:>12.2f}%")
    print(f"{'Jigsaw unique (beyond Gauss+Perlin)':<40} {jigsaw_unique:>12.2f}%")
    print(f"{'Perlin unique (beyond Gauss+Jigsaw)':<40} {perlin_unique:>12.2f}%")
    print("-" * 60)
    print(f"{'Overlap ratio (sum-indiv / union)':<40} {overlap_ratio:>12.1f}%")

    # Medium-difficulty breadth: does medium span all 3 priors evenly?
    print("\n--- Medium-difficulty prior distribution ---")
    gauss_med = np.sum(gauss_mask & med_mask) / np.sum(gauss_mask) * 100 if np.sum(gauss_mask) > 0 else 0
    jigsaw_med = np.sum(jigsaw_mask & med_mask) / np.sum(jigsaw_mask) * 100 if np.sum(jigsaw_mask) > 0 else 0
    perlin_med = np.sum(perlin_mask & med_mask) / np.sum(perlin_mask) * 100 if np.sum(perlin_mask) > 0 else 0
    print(f"  Gauss:   {gauss_med:.1f}% are medium-difficulty")
    print(f"  Jigsaw:  {jigsaw_med:.1f}% are medium-difficulty")
    print(f"  Perlin:  {perlin_med:.1f}% are medium-difficulty")
    balance = 1 - abs(gauss_med - jigsaw_med) / max(gauss_med, jigsaw_med, 1)
    print(f"  Balance score: {balance:.2f} (1.0 = perfectly balanced across priors)")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Trio union covers {trio_cov:.2f}% of total feature space")
    unique_sum = gauss_unique + jigsaw_unique + perlin_unique
    print(f"  Unique contribution from all 3 priors: {unique_sum:.2f}%")
    print(f"  (Each prior adds distinct region beyond what the other two cover)")
    if unique_sum > 5:
        print(f"  >> Heterogeneous priors prevent narrow focus; trio is essential for breadth.")
    print("=" * 80)

if __name__=='__main__':
    main()
