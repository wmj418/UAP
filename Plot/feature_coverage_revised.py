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

def make_perlin_noise(height, width, scale=50):
    base_seed = random.randint(0, 10000)
    img = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            img[i,j] = noise.pnoise2(i/scale, j/scale, base=base_seed)
    img = ((img - img.min())/(img.max()-img.min())*255).astype(np.uint8)
    return np.stack([img]*3, axis=-1)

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

    # -------- 固定 UAP --------
    uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/VGG16/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_seed=123_lambda=1.0_prior=hybrid.npy"
    uap = np.load(uap_path).astype(np.float32)
    if uap.ndim==4: uap=uap[0]
    uap = torch.from_numpy(uap).unsqueeze(0).to(device)

    feats, labs, kls = [], [], []

    for iter_num in range(1000):
        args_g = curriculum_strategy_gauss(iter_num, copy.deepcopy(args))
        args_j = curriculum_strategy_jigsaw(iter_num, copy.deepcopy(args))
        args_p = curriculum_strategy_perlin(iter_num, copy.deepcopy(args))

        gauss = get_gauss_prior_with_tools(args_g).to(device)
        jigsaw = get_jigsaw_prior_with_tools(args_j).to(device)
        perlin = get_perlin_prior_with_tools(args_p).to(device)

        gauss_adv = torch.clamp(gauss+uap, -127.5, 127.5)
        jigsaw_adv = torch.clamp(jigsaw+uap, -127.5, 127.5)
        perlin_adv = torch.clamp(perlin+uap, -127.5, 127.5)

        with torch.no_grad():
            f_g = extractor(gauss).cpu().numpy()
            f_j = extractor(jigsaw).cpu().numpy()
            f_p = extractor(perlin).cpu().numpy()

            kl_g = sample_kl(model(gauss_adv), model(gauss)).cpu().numpy()
            kl_j = sample_kl(model(jigsaw_adv), model(jigsaw)).cpu().numpy()
            kl_p = sample_kl(model(perlin_adv), model(perlin)).cpu().numpy()

        feats.append(f_g); labs += ['Gauss']*f_g.shape[0]; kls.append(kl_g)
        feats.append(f_j); labs += ['Jigsaw']*f_j.shape[0]; kls.append(kl_j)
        feats.append(f_p); labs += ['Perlin']*f_p.shape[0]; kls.append(kl_p)

        del gauss, jigsaw, perlin, gauss_adv, jigsaw_adv, perlin_adv
        torch.cuda.empty_cache()

        if iter_num%1000==0:
            print(f"Iteration {iter_num}/1000 done.")

    plot_tsne_by_kl(feats, labs, kls, save_prefix='/mnt/experiment_data/tanzhi/UAP_DATA/')

    # =====================================================
    # 7. 特征覆盖率分析 (PCA 2D Convex Hull)
    # =====================================================
    X_all = np.concatenate(feats, axis=0)
    kl_all = np.concatenate(kls, axis=0)
    labs_all = np.array(labs)

    pca = PCA(n_components=2, random_state=0)
    X_pca = pca.fit_transform(X_all)

    thresholds = np.percentile(kl_all, [33.33, 66.66])
    diff_map = {'easy': (None, float(thresholds[0])),
                'medium': (float(thresholds[0]), float(thresholds[1])),
                'hard': (float(thresholds[1]), None)}

    try:
        total_hull = ConvexHull(X_pca).volume
    except Exception:
        total_hull = 1.0

    print("\n" + "=" * 90)
    print("FEATURE COVERAGE (PCA 2D Convex Hull, normalized by total hull area)")
    print("=" * 90)
    print(f"{'Prior':<10} {'Difficulty':<12} {'#Samples':>10} {'Hull Area':>12} {'Coverage %':>12}")
    print("-" * 90)

    for name in ['Gauss', 'Jigsaw', 'Perlin']:
        cat_mask = labs_all == name
        for diff_name, (low, high) in diff_map.items():
            if low is None:
                diff_mask = kl_all <= high
            elif high is None:
                diff_mask = kl_all > low
            else:
                diff_mask = (kl_all > low) & (kl_all <= high)
            mask = cat_mask & diff_mask
            n = np.sum(mask)
            if n >= 4:
                try:
                    area = ConvexHull(X_pca[mask]).volume
                    cov = area / total_hull * 100
                except Exception:
                    area, cov = 0.0, 0.0
            else:
                area, cov = 0.0, 0.0
            print(f"{name:<10} {diff_name:<12} {n:>10} {area:>12.2f} {cov:>11.2f}%")

    # 每个先验总体覆盖率
    print("\n--- Per-Prior Total Coverage ---")
    for name in ['Gauss', 'Jigsaw', 'Perlin']:
        mask = labs_all == name
        n = np.sum(mask)
        try:
            cov = ConvexHull(X_pca[mask]).volume / total_hull * 100
        except Exception:
            cov = 0.0
        print(f"  {name}: {n} samples, covers {cov:.2f}% of total PCA hull")

    # 三先验 ensemble 总覆盖
    for diff_name, (low, high) in diff_map.items():
        if low is None:
            diff_mask = kl_all <= high
        elif high is None:
            diff_mask = kl_all > low
        else:
            diff_mask = (kl_all > low) & (kl_all <= high)
        mask = diff_mask
        n = np.sum(mask)
        try:
            cov = ConvexHull(X_pca[mask]).volume / total_hull * 100
        except Exception:
            cov = 0.0
        print(f"  All-ensemble {diff_name}: {n} samples, covers {cov:.2f}%")
    print("=" * 90)

if __name__=='__main__':
    main()
