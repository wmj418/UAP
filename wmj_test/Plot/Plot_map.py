import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

np.random.seed(3)

res = 600
x = np.linspace(-3, 3, res)
y = np.linspace(-3, 3, res)
X, Y = np.meshgrid(x, y)

# 更复杂的地形
Z = 0.12 * (X**2 + 0.9 * Y**2)
Z += 0.6 * np.sin(1.3 * X + 0.7 * Y)
Z += 0.5 * np.cos(1.1 * Y - 0.5 * X)
Z += 0.4 * np.sin(1.0 * X * Y)
Z += 0.35 * np.cos(0.5 * X**2 - 0.4 * Y)
Z += 0.2 * np.sin(2.0 * X - 1.5 * Y)  # 增加高频起伏

# 多个凹陷，形成浅红到深红层次
Z -= 0.8 * np.exp(-((X + 1.1)**2 + (Y - 0.9)**2))  # 深红谷
Z -= 0.6 * np.exp(-((X - 1.4)**2 + (Y + 1.2)**2))  # 浅红谷
Z -= 0.4 * np.exp(-((X - 0.5)**2 + (Y - 1.5)**2))  # 更浅的红谷
Z -= 0.3 * np.exp(-((X + 1.8)**2 + (Y + 0.5)**2))  # 浅红谷
Z -= 0.3 * np.exp(-((X + 1.8)**2 + (Y + 0.5)**2))  # 浅红谷

# 左蓝右红渐变色
colors = ["#1e81b0", "#75b5dc", "#d2edf2", "#FEF4AE", "#FDE699", "#E48070"]
cmap = LinearSegmentedColormap.from_list("terrain_gradient", colors, N=256)

# 归一化 Z 和 X
Z_norm = (Z - Z.min()) / (Z.max() - Z.min())
X_norm = (X - X.min()) / (X.max() - X.min())

# 颜色权重：结合 X 和 Z，低谷更红，高峰更蓝
weight = 0.5 * X_norm + 0.5 * (1 - Z_norm)
color_values = cmap(weight)

fig, ax = plt.subplots(figsize=(8, 8), dpi=120)

# 背景渐变
ax.imshow(color_values, origin='lower', extent=[-3, 3, -3, 3], aspect='auto')

# 等高线
ax.contour(X, Y, Z, levels=15, colors="#2c3e50", linewidths=1.2, linestyles="--", alpha=0.5)

ax.axis('off')
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
plt.show()
