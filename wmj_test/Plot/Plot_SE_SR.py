import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# 模型与策略
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogLeNet', 'Average']
strategies = ['GD', 'TRM', 'PSP']

# -------------------------
# 数据（已整理）
fooling_rates = {
    'AlexNet': {
        'SE-GD': np.array([90.02, 56.93, 54.18, 24.32, 32.54, 51.60]),
        'SE-TRM': np.array([92.15, 69.20, 66.57, 41.91, 55.48, 65.06]),
        'SE-PSP': np.array([91.50, 74.83, 72.25, 48.79, 64.85, 70.44]),
        'SR-GD': np.array([92.45, 61.89, 61.01, 36.25, 55.83, 61.49]),
        'SR-TRM': np.array([92.42, 70.57, 67.88, 43.60, 57.14, 66.32]),
        'SR-PSP': np.array([93.21, 79.08, 76.11, 51.77, 67.35, 73.50])
    },
    'VGG16': {
        'SE-GD': np.array([43.59, 92.87, 87.44, 48.85, 41.32, 62.81]),
        'SE-TRM': np.array([45.80, 94.45, 89.46, 54.65, 46.11, 66.09]),
        'SE-PSP': np.array([46.98, 95.33, 91.36, 63.34, 55.24, 70.45]),
        'SR-GD': np.array([44.83, 93.11, 87.69, 49.16, 42.12, 63.38]),
        'SR-TRM': np.array([47.63, 94.84, 90.52, 59.19, 50.61, 68.56]),
        'SR-PSP': np.array([50.43, 95.34, 91.23, 63.37, 55.10, 71.09])
    },
    'VGG19': {
        'SE-GD': np.array([46.62, 88.40, 90.23, 44.35, 43.24, 62.57]),
        'SE-TRM': np.array([47.04, 90.67, 92.26, 50.82, 48.19, 65.80]),
        'SE-PSP': np.array([45.03, 94.25, 94.56, 64.09, 55.52, 70.69]),
        'SR-GD': np.array([45.97, 88.58, 90.17, 45.56, 43.77, 62.81]),
        'SR-TRM': np.array([46.83, 90.73, 92.22, 51.13, 49.30, 66.04]),
        'SR-PSP': np.array([47.01, 93.95, 94.41, 64.40, 57.40, 71.44])
    },
    'ResNet152': {
        'SE-GD': np.array([43.44, 36.78, 35.70, 26.34, 25.96, 33.64]),
        'SE-TRM': np.array([42.31, 71.80, 68.27, 56.62, 49.55, 57.71]),
        'SE-PSP': np.array([55.72, 86.81, 85.96, 83.86, 71.84, 76.84]),
        'SR-GD': np.array([44.45, 40.61, 39.58, 34.85, 29.56, 37.81]),
        'SR-TRM': np.array([45.00, 74.65, 70.76, 62.90, 53.60, 61.38]),
        'SR-PSP': np.array([57.86, 87.31, 87.22, 86.38, 74.04, 78.56])
    },
    'GoogleNet': {
        'SE-GD': np.array([57.70, 67.14, 66.77, 43.93, 71.53, 61.42]),
        'SE-TRM': np.array([57.01, 75.35, 74.57, 53.74, 76.67, 67.47]),
        'SE-PSP': np.array([64.09, 79.48, 80.28, 57.49, 83.26, 72.92]),
        'SR-GD': np.array([60.34, 68.61, 68.40, 45.08, 71.50, 62.79]),
        'SR-TRM': np.array([57.49, 74.25, 74.12, 53.33, 77.12, 67.26]),
        'SR-PSP': np.array([63.89, 79.80, 80.73, 59.30, 84.55, 73.65])
    }
}

# -------------------------
# 颜色、线型、标记
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # GD/TRM/PSP 分别用不同颜色
linestyles = ['-', '--', ':']
markers = ['o', 's', '^']

# -------------------------
# 循环每个攻击模型绘图
for attack in fooling_rates.keys():
    plt.figure(figsize=(10, 6))

    for i, strategy in enumerate(strategies):
        # 计算 SR - SE 差值
        diff = fooling_rates[attack][f'SR-{strategy}'] - fooling_rates[attack][f'SE-{strategy}']
        plt.plot(
            models, diff, color=colors[i], marker=markers[i], linestyle=linestyles[i],
            linewidth=2, markersize=7, label=f'{strategy}: SR - SE'
        )

    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel('Target Models', fontsize=18)
    plt.xticks(models, fontsize=18)
    plt.yticks(fontsize=12)
    plt.ylabel('Fooling Rate Difference (%)', fontsize=18)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(loc='upper center',
               bbox_to_anchor=(0.5, 0.98),
               ncol=3,
               fontsize=14,
               frameon=False)
    plt.ylim(top=plt.ylim()[1] * 1.15)
    plt.tight_layout()
    plt.show()
