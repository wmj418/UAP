import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# 设置随机种子保证可复现性
np.random.seed(42)

# 1. 构建高分辨率网格
res = 800
x = np.linspace(-3, 3, res)
y = np.linspace(-3, 3, res)
X, Y = np.meshgrid(x, y)

# 2. 生成 Rugged Loss Landscape
# 基底
Z = 0.12 * (X**2 + 0.8 * Y**2)
Z += 0.4 * np.sin(1.2 * X + 0.7 * Y)
Z += 0.3 * np.cos(1.1 * Y - 0.6 * X)

# 目标：右上深红 (X=1.6, Y=1.6), 左下浅红 (X=-1.6, Y=-1.6)
Z -= 0.85 * np.exp(-((X - 1.6)**2 + (Y - 1.6)**2) / 1.0) # 深红坑
Z -= 0.55 * np.exp(-((X + 1.6)**2 + (Y + 1.6)**2) / 1.5) # 浅红坑

# 3. 自定义“多蓝”学术色系
colors = ["#E48070", "#FDE699", "#FEF4AE", "#d2edf2", "#a2d2ff", "#75b5dc", "#1e81b0"]
nodes = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
cmap = LinearSegmentedColormap.from_list("UAP_Landscape", list(zip(nodes, colors)), N=256)

# 4. 模拟采点逻辑
# 基准 UAP 点 delta (选在地形转折处)
delta = np.array([0.4, 0.3])
eps = 0.6 # neighbor_step

# 计算该处的梯度 (用于预搜索方向)
# 寻找 Z 在 delta 坐标附近的索引
idx_x = np.argmin(np.abs(x - delta[0]))
idx_y = np.argmin(np.abs(y - delta[1]))
# 简单模拟梯度方向：朝向蓝色区域 (这里手动指定一个符合地形的 prev_grad 方向)
prev_grad = np.array([1.0, 1.0])

# A. 随机采点 (分布在不稳定区域)
random_points = delta + np.random.uniform(-eps, eps, (15, 2))

# B. 梯度预搜索点 (稳定在蓝色平坦区)
# 公式: delta_near = delta - eps * sign(prev_grad)
delta_near_center = delta - eps * np.sign(prev_grad)
pre_searched_points = delta_near_center + np.random.normal(0, 0.08, (15, 2))

# 5. 绘图
fig, ax = plt.subplots(figsize=(10, 8), dpi=120)

# 背景填充
cf = ax.contourf(X, Y, Z, levels=200, cmap=cmap, antialiased=True)

# 精细等高线
ax.contour(X, Y, Z, levels=12, colors="#2c3e50", linewidths=0.5, alpha=0.2)

# 绘制随机采点 (红色散点)
ax.scatter(random_points[:,0], random_points[:,1], c='#e74c3c', s=30,
           edgecolors='white', linewidth=0.5, label='Random Sampling', alpha=0.8)

# 绘制预搜索点 (绿色散点，位于蓝色稳定区)
ax.scatter(pre_searched_points[:,0], pre_searched_points[:,1], c='#27ae60', s=40,
           edgecolors='white', linewidth=0.8, label='Gradient Pre-search', zorder=5)

# 标注基准点 delta
ax.scatter(delta[0], delta[1], c='black', s=100, marker='*', edgecolors='white',
           zorder=10, label=r'Base UAP $\delta$')

# 绘制搜索矢量箭头
ax.annotate('', xy=delta_near_center, xytext=delta,
            arrowprops=dict(arrowstyle="->", color="black", lw=2, mutation_scale=20))

# 添加 LaTeX 文本说明
ax.text(delta[0]+0.1, delta[1]-0.2, r"$\delta$", fontsize=16, fontweight='bold')
ax.text(delta_near_center[0]-0.8, delta_near_center[1]-0.1, r"$\delta_{near}$",
        fontsize=16, color='black', fontweight='bold')

# 局部区域说明
ax.text(1.5, 2.3, "Unstable Zone\n(High Loss)", color="#b2182b", fontsize=12, ha='center', weight='bold')
ax.text(-1.5, 0.5, "Stable Region\n(Structure Preserved)", color="#1e81b0", fontsize=12, ha='center', weight='bold')

# 图例与修饰
ax.legend(loc='lower right', frameon=True, fontsize=10, facecolor='white', framealpha=0.8)
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.axis('off')

plt.tight_layout()
plt.show()