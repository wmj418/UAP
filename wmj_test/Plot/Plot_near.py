import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

np.random.seed(3)

res = 600
x = np.linspace(-3, 3, res)
y = np.linspace(-3, 3, res)
X, Y = np.meshgrid(x, y)

# Rugged loss
Z = 0.15 * (X**2 + 0.8 * Y**2)
Z += 0.55 * np.sin(1.2 * X + 0.7 * Y)
Z += 0.45 * np.cos(1.1 * Y - 0.6 * X)
Z += 0.35 * np.sin(0.9 * X * Y)
Z += 0.25 * np.cos(0.6 * X**2 - 0.4 * Y)

# 红色低谷交换位置（视觉上真正交换）
Z -= 0.8 * np.exp(-((X + 1.1)**2 + (Y - 0.9)**2))  # 左下深红谷
Z -= 0.6 * np.exp(-((X - 1.4)**2 + (Y + 1.2)**2))  # 右上浅红谷

# 渐变
colors = [
    "#E48070", "#FDE699", "#FEF4AE",
    "#d2edf2", "#a2d2ff", "#75b5dc", "#1e81b0",
]
nodes = [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0]
cmap = LinearSegmentedColormap.from_list("more_blue", list(zip(nodes, colors)), N=256)

fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
cf = ax.contourf(X, Y, Z, levels=200, cmap=cmap, antialiased=True)
ax.contour(X, Y, Z, levels=15, colors="#2c3e50", linewidths=2, linestyles="--", alpha=0.25, antialiased=True)

ax.axis('off')
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
plt.show()
