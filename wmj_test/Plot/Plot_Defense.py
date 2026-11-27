import matplotlib.pyplot as plt
import numpy as np

# 防御方法
defenses = ['ComDefend', 'FD', 'HGD', 'JPEG', 'NIPS-r3']
x = np.arange(len(defenses))

# 方法顺序
methods = ['GD-UAP', 'TRM-UAP', 'PSP-UAP', 'HPSR-UAP (w/GD)', 'HPSR-UAP (w/TRM)', 'HPSR-PSP (w/PSP)']

# 数据
data = {
    'AlexNet': {
        'GD-UAP':    [47.20, 40.40, 14.20, 41.50, 21.90],
        'TRM-UAP':   [48.90, 43.50, 19.10, 43.80, 24.80],
        'PSP-UAP':   [59.60, 55.00, 28.50, 56.00, 36.50],
        'HPSR-UAP (w/GD)':   [58.20, 50.70, 23.30, 51.40, 32.00],
        'HPSR-UAP (w/TRM)':  [57.20, 50.70, 21.90, 51.60, 29.10],
        'HPSR-PSP (w/PSP)':  [62.90, 55.50, 32.30, 57.00, 36.50],
    },
    'VGG16': {
        'GD-UAP':    [38.00, 25.80, 16.50, 25.10, 17.20],
        'TRM-UAP':   [44.70, 27.40, 18.80, 27.80, 21.10],
        'PSP-UAP':   [50.10, 33.20, 29.00, 29.60, 26.70],
        'HPSR-UAP (w/GD)':   [50.40, 33.40, 24.10, 31.40, 24.50],
        'HPSR-UAP (w/TRM)':  [49.50, 31.40, 22.80, 31.10, 24.00],
        'HPSR-PSP (w/PSP)':  [56.40, 36.60, 36.30, 33.70, 30.10],
    },
    'VGG19': {
        'GD-UAP':    [41.20, 25.20, 19.20, 25.60, 19.00],
        'TRM-UAP':   [47.90, 27.40, 23.30, 27.20, 24.80],
        'PSP-UAP':   [53.70, 33.50, 32.90, 28.10, 29.60],
        'HPSR-UAP (w/GD)':   [45.30, 29.30, 18.50, 30.30, 19.30],
        'HPSR-UAP (w/TRM)':  [48.10, 28.70, 19.90, 31.50, 21.50],
        'HPSR-PSP (w/PSP)':  [54.30, 33.90, 27.90, 32.20, 25.40],
    },
    'ResNet152': {
        'GD-UAP':    [32.20, 32.50, 9.00, 31.80, 13.10],
        'TRM-UAP':   [45.80, 36.10, 12.10, 28.60, 20.30],
        'PSP-UAP':   [71.10, 54.40, 32.70, 51.10, 38.60],
        'HPSR-UAP (w/GD)':   [32.80, 30.00, 11.20, 31.20, 29.60],
        'HPSR-UAP (w/TRM)':  [56.50, 41.70, 19.00, 36.60, 26.60],
        'HPSR-PSP (w/PSP)':  [73.80, 56.10, 33.30, 51.80, 38.40],
    },
    'GoogleNet': {
        'GD-UAP':    [52.80, 44.90, 26.00, 47.20, 33.80],
        'TRM-UAP':   [63.30, 51.80, 30.70, 51.40, 38.70],
        'PSP-UAP':   [66.00, 57.90, 35.60, 57.90, 43.70],
        'HPSR-UAP (w/GD)':   [55.30, 47.50, 27.30, 47.70, 35.30],
        'HPSR-UAP (w/TRM)':  [66.60, 55.00, 32.40, 53.40, 42.70],
        'HPSR-PSP (w/PSP)':  [68.00, 60.60, 36.00, 60.50, 44.70],
    }
}

# 颜色 & marker（方法级）
colors = [
    '#2f5aa8',  # 深蓝
    '#5aa9e6',  # 天蓝
    '#9bd4f5',  # 浅蓝
    '#f4c542',  # 金黄
    '#f28e2b',  # 橙色
    '#d62728',  # 红色
]
markers = ['o', 's', '^', 'D', 'v', 'P']

# ===============================
# 逐模型绘图
# ===============================
for model, model_data in data.items():
    plt.figure(figsize=(7, 5))

    for i, method in enumerate(methods):
        plt.plot(
            x,
            model_data[method],
            label=method,
            color=colors[i],
            marker=markers[i],
            linewidth=2,
            markersize=7
        )

    plt.xticks(x, defenses, fontsize=11)
    plt.yticks(fontsize=11)
    plt.xlabel('Defense Methods', fontsize=13)
    plt.ylabel('Fooling Rate (%)', fontsize=13)
    plt.title(model, fontsize=14)

    plt.ylim(0, 80)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    plt.legend(fontsize=10, ncol=2)
    plt.tight_layout()
    plt.show()
