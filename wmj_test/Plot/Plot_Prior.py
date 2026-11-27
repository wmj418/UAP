import numpy as np
import matplotlib.pyplot as plt

def voronoi_jigsaw(img_size=224, num_regions=20, show_edges=True):
    # 1. 随机生成中心点
    points = np.random.randint(0, img_size, size=(num_regions, 2))

    # 2. 构建像素坐标网格
    yy, xx = np.meshgrid(np.arange(img_size), np.arange(img_size))
    coords = np.stack([xx, yy], axis=-1)  # (H, W, 2)

    # 3. 计算像素到各中心点的距离
    dists = np.linalg.norm(
        coords[:, :, None, :] - points[None, None, :, :], axis=-1
    )

    # 4. 每个像素归属最近中心点
    labels = np.argmin(dists, axis=-1)

    # 5. 为每个区域分配随机颜色
    colors = np.random.randint(0, 256, size=(num_regions, 3), dtype=np.uint8)
    img = colors[labels]
    return img, points


# ---------------- 可视化 ----------------
img, points = voronoi_jigsaw(img_size=224, num_regions=25)

plt.figure(figsize=(4, 4))
plt.imshow(img)
# plt.scatter(points[:, 0], points[:, 1], c='white', s=10)
plt.title("Voronoi-based Irregular Jigsaw")
plt.axis('off')
plt.show()
