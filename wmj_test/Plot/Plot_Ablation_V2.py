import matplotlib.pyplot as plt
import numpy as np

# ========================
# 数据
# ========================
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']
x = np.arange(len(models))
width = 0.25  # 柱子宽度

# 数据整理，每个 surrogate 四种方法
surrogates = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']
data = {
    'AlexNet': [
        [92.42, 75.89, 72.98, 48.89, 64.93],  # PSP-UAP
        [93.99, 76.46, 73.34, 51.18, 67.43],  # HP-PSP
        [93.21, 79.08, 76.11, 51.77, 67.35],  # SR-PSP
        [93.76, 79.85, 75.73, 52.31, 67.70],  # HPSR-PSP
    ],
    'VGG16': [
        [47.65, 95.58, 91.51, 64.16, 54.93],
        [49.76, 96.33, 92.47, 70.71, 62.90],
        [50.43, 95.34, 91.23, 63.37, 55.10],
        [51.27, 96.51, 92.67, 72.16, 65.18],
    ],
    'VGG19': [
        [45.94, 94.28, 94.52, 64.47, 55.43],
        [48.27, 93.34, 94.13, 60.90, 60.75],
        [47.01, 93.95, 94.41, 64.40, 57.40],
        [49.32, 93.41, 94.45, 61.28, 61.54],
    ],
    'ResNet152': [
        [55.78, 84.70, 85.65, 82.46, 71.77],
        [58.18, 87.03, 84.95, 82.94, 70.65],
        [57.86, 87.31, 87.22, 86.38, 74.04],
        [59.14, 87.79, 85.76, 85.84, 72.83],
    ],
    'GoogleNet': [
        [63.25, 79.72, 80.43, 58.57, 83.69],
        [65.25, 80.12, 80.24, 58.83, 83.98],
        [63.89, 79.80, 80.73, 59.30, 84.55],
        [64.99, 80.47, 81.05, 59.67, 84.78],
    ],
}

methods = ['PSP-UAP', 'HP-PSP', 'SR-PSP', 'HPSR-PSP']
colors = ['#7fb2d3', '#8dd3c9', '#ffb55f', '#fc7f71']
hatches = ['/', '\\', 'x', 'o']

# ========================
# 绘图
# ========================
fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=True)

for ax, surrogate in zip(axes, surrogates):
    surrogate_data = data[surrogate]
    for i, method_data in enumerate(surrogate_data):
        ax.bar(x - 2*width + i*width, method_data, width=width,
               color=colors[i], hatch=hatches[i], edgecolor='white', linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, fontsize=10)
    ax.set_title(surrogate, fontsize=14)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_ylim(30, 100)
    if ax == axes[0]:
        ax.set_ylabel('Fooling Rate (%)', fontsize=12)

# 统一图例放在上方
handles = [plt.Rectangle((0,0),1,1, color=colors[i], hatch=hatches[i], edgecolor='white') for i in range(4)]
fig.legend(handles, methods, loc='upper center', ncol=4, fontsize=14)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.show()
