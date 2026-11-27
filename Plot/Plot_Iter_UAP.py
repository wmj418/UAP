import matplotlib.pyplot as plt
import numpy as np
# 数据: 行=模型, 列=迭代次数
# GD-UAP
# 迭代轮次


# GD-UAP 数据
gd_uap = {
    "AlexNet": {
        400: {"AlexNet": 88.96, "ResNet152": 56.62, "VGG16": 54.75, "VGG19": 28.13, "GoogleNet": 41.68},
        800: {"AlexNet": 89.78, "ResNet152": 57.61, "VGG16": 55.32, "VGG19": 29.38, "GoogleNet": 43.98},
        1600: {"AlexNet": 90.07, "ResNet152": 57.22, "VGG16": 55.20, "VGG19": 29.54, "GoogleNet": 44.73}
    },
    "ResNet152": {
        400: {"AlexNet": 44.57, "ResNet152": 39.45, "VGG16": 38.35, "VGG19": 32.44, "GoogleNet": 29.60},
        800: {"AlexNet": 44.23, "ResNet152": 39.43, "VGG16": 39.11, "VGG19": 36.84, "GoogleNet": 30.82},
        1600: {"AlexNet": 43.49, "ResNet152": 38.94, "VGG16": 38.48, "VGG19": 36.00, "GoogleNet": 29.26}
    },
    "VGG16": {
        400: {"AlexNet": 45.61, "ResNet152": 90.80, "VGG16": 84.36, "VGG19": 43.47, "GoogleNet": 38.11},
        800: {"AlexNet": 45.21, "ResNet152": 92.47, "VGG16": 86.91, "VGG19": 47.50, "GoogleNet": 41.02},
        1600: {"AlexNet": 44.40, "ResNet152": 92.60, "VGG16": 86.78, "VGG19": 56.84, "GoogleNet": 40.56}
    },
    "VGG19": {
        400: {"AlexNet": 46.84, "ResNet152": 86.55, "VGG16": 87.51, "VGG19": 43.08, "GoogleNet": 42.05},
        800: {"AlexNet": 46.62, "ResNet152": 87.84, "VGG16": 89.46, "VGG19": 45.20, "GoogleNet": 44.85},
        1600: {"AlexNet": 45.31, "ResNet152": 87.78, "VGG16": 89.46, "VGG19": 43.96, "GoogleNet": 42.83}
    },
    "GoogleNet": {
        400: {"AlexNet": 57.31, "ResNet152": 64.69, "VGG16": 64.12, "VGG19": 41.85, "GoogleNet": 67.47},
        800: {"AlexNet": 56.77, "ResNet152": 66.59, "VGG16": 66.00, "VGG19": 42.99, "GoogleNet": 70.09},
        1600: {"AlexNet": 57.41, "ResNet152": 67.35, "VGG16": 66.51, "VGG19": 43.52, "GoogleNet": 70.24}
    }
}

# HPSR-GD 数据
hpsr_gd = {
    "AlexNet": {
        400: {"AlexNet": 92.20, "ResNet152": 54.89, "VGG16": 54.29, "VGG19": 29.78, "GoogleNet": 45.57},
        800: {"AlexNet": 94.29, "ResNet152": 62.74, "VGG16": 62.01, "VGG19": 38.36, "GoogleNet": 57.85},
        1600: {"AlexNet": 95.14, "ResNet152": 65.28, "VGG16": 64.53, "VGG19": 41.39, "GoogleNet": 60.77}
    },
    "ResNet152": {
        400: {"AlexNet": 41.80, "ResNet152": 37.05, "VGG16": 36.63, "VGG19": 35.11, "GoogleNet": 28.49},
        800: {"AlexNet": 41.61, "ResNet152": 37.72, "VGG16": 37.59, "VGG19": 36.52, "GoogleNet": 28.91},
        1600: {"AlexNet": 43.28, "ResNet152": 37.84, "VGG16": 37.26, "VGG19": 35.74, "GoogleNet": 27.90}
    },
    "VGG16": {
        400: {"AlexNet": 46.89, "ResNet152": 94.07, "VGG16": 89.42, "VGG19": 62.91, "GoogleNet": 55.50},
        800: {"AlexNet": 46.88, "ResNet152": 94.24, "VGG16": 89.65, "VGG19": 63.44, "GoogleNet": 55.13},
        1600: {"AlexNet": 46.67, "ResNet152": 95.03, "VGG16": 90.98, "VGG19": 65.94, "GoogleNet": 56.32}
    },
    "VGG19": {
        400: {"AlexNet": 49.11, "ResNet152": 88.49, "VGG16": 88.37, "VGG19": 46.33, "GoogleNet": 49.35},
        800: {"AlexNet": 49.30, "ResNet152": 88.82, "VGG16": 88.74, "VGG19": 46.77, "GoogleNet": 49.68},
        1600: {"AlexNet": 49.62, "ResNet152": 89.41, "VGG16": 89.34, "VGG19": 48.26, "GoogleNet": 51.79}
    },
    "GoogleNet": {
        400: {"AlexNet": 57.36, "ResNet152": 70.96, "VGG16": 70.75, "VGG19": 48.75, "GoogleNet": 77.40},
        800: {"AlexNet": 57.91, "ResNet152": 71.25, "VGG16": 71.18, "VGG19": 49.52, "GoogleNet": 78.21},
        1600: {"AlexNet": 58.31, "ResNet152": 71.86, "VGG16": 71.97, "VGG19": 50.37, "GoogleNet": 79.03}
    }
}
# TRM_UAP = {
#     "AlexNet": {
#         400: {"AlexNet": 88.76, "ResNet152": 28.83, "VGG16": 58.61, "VGG19": 54.50, "GoogleNet": 42.09},
#         800: {"AlexNet": 90.05, "ResNet152": 31.46, "VGG16": 63.08, "VGG19": 59.35, "GoogleNet": 45.81},
#         1600: {"AlexNet": 90.69, "ResNet152": 35.47, "VGG16": 66.87, "VGG19": 63.57, "GoogleNet": 50.07},
#     },
#     "ResNet152": {
#         400: {"AlexNet": 46.50, "ResNet152": 56.91, "VGG16": 63.00, "VGG19": 60.13, "GoogleNet": 45.97},
#         800: {"AlexNet": 47.12, "ResNet152": 59.20, "VGG16": 65.31, "VGG19": 62.65, "GoogleNet": 47.38},
#         1600: {"AlexNet": 49.82, "ResNet152": 60.98, "VGG16": 71.17, "VGG19": 68.33, "GoogleNet": 50.43},
#     },
#     "VGG16": {
#         400: {"AlexNet": 47.89, "ResNet152": 55.76, "VGG16": 93.37, "VGG19": 88.54, "GoogleNet": 48.47},
#         800: {"AlexNet": 47.67, "ResNet152": 57.51, "VGG16": 94.14, "VGG19": 89.48, "GoogleNet": 49.61},
#         1600: {"AlexNet": 47.37, "ResNet152": 56.17, "VGG16": 94.08, "VGG19": 89.19, "GoogleNet": 47.39},
#     },
#     "VGG19": {
#         400: {"AlexNet": 51.24, "ResNet152": 52.12, "VGG16": 88.78, "VGG19": 90.10, "GoogleNet": 54.41},
#         800: {"AlexNet": 49.90, "ResNet152": 51.79, "VGG16": 89.76, "VGG19": 91.05, "GoogleNet": 52.73},
#         1600: {"AlexNet": 47.26, "ResNet152": 48.34, "VGG16": 89.41, "VGG19": 90.79, "GoogleNet": 47.13},
#     },
#     "GoogleNet": {
#         400: {"AlexNet": 46.69, "ResNet152": 27.13, "VGG16": 42.22, "VGG19": 40.59, "GoogleNet": 43.95},
#         800: {"AlexNet": 46.82, "ResNet152": 28.64, "VGG16": 42.91, "VGG19": 41.52, "GoogleNet": 43.80},
#         1600: {"AlexNet": 45.35, "ResNet152": 26.11, "VGG16": 39.17, "VGG19": 38.01, "GoogleNet": 38.97},
#     },
# }
# HPSR_TRM = {
#     "AlexNet": {
#         400: {"AlexNet": 87.18, "ResNet152": 23.29, "VGG16": 45.59, "VGG19": 43.53, "GoogleNet": 33.40},
#         800: {"AlexNet": 90.42, "ResNet152": 26.67, "VGG16": 51.71, "VGG19": 49.28, "GoogleNet": 39.16},
#         1600: {"AlexNet": 93.06, "ResNet152": 37.48, "VGG16": 64.06, "VGG19": 62.95, "GoogleNet": 55.05},
#     },
#     "ResNet152": {
#         400: {"AlexNet": 45.23, "ResNet152": 58.05, "VGG16": 61.34, "VGG19": 57.81, "GoogleNet": 45.69},
#         800: {"AlexNet": 48.63, "ResNet152": 59.79, "VGG16": 66.22, "VGG19": 62.32, "GoogleNet": 47.99},
#         1600: {"AlexNet": 51.52, "ResNet152": 64.45, "VGG16": 71.59, "VGG19": 67.94, "GoogleNet": 53.25},
#     },
#     "VGG16": {
#         400: {"AlexNet": 47.51, "ResNet152": 59.36, "VGG16": 93.07, "VGG19": 88.31, "GoogleNet": 53.23},
#         800: {"AlexNet": 47.92, "ResNet152": 62.14, "VGG16": 93.70, "VGG19": 89.37, "GoogleNet": 54.30},
#         1600: {"AlexNet": 48.17, "ResNet152": 63.66, "VGG16": 94.26, "VGG19": 90.08, "GoogleNet": 54.96},
#     },
#     "VGG19": {
#         400: {"AlexNet": 50.05, "ResNet152": 50.82, "VGG16": 88.64, "VGG19": 90.40, "GoogleNet": 54.31},
#         800: {"AlexNet": 50.18, "ResNet152": 51.33, "VGG16": 89.18, "VGG19": 90.96, "GoogleNet": 54.98},
#         1600: {"AlexNet": 50.04, "ResNet152": 51.82, "VGG16": 89.48, "VGG19": 91.31, "GoogleNet": 54.90},
#     },
#     "GoogleNet": {
#         400: {"AlexNet": 52.75, "ResNet152": 41.10, "VGG16": 62.70, "VGG19": 62.06, "GoogleNet": 69.61},
#         800: {"AlexNet": 51.51, "ResNet152": 37.78, "VGG16": 58.76, "VGG19": 58.24, "GoogleNet": 66.24},
#         1600: {"AlexNet": 52.73, "ResNet152": 41.09, "VGG16": 62.67, "VGG19": 62.02, "GoogleNet": 69.59},
#     },
# }

# PSP_UAP = {
#     "AlexNet": {
#         400: {"AlexNet": 90.41, "ResNet152": 38.98, "VGG16": 70.65, "VGG19": 66.53, "GoogleNet": 54.52},
#         800: {"AlexNet": 91.11, "ResNet152": 44.33, "VGG16": 74.62, "VGG19": 70.56, "GoogleNet": 61.31},
#         1600: {"AlexNet": 92.43, "ResNet152": 48.02, "VGG16": 76.13, "VGG19": 72.47, "GoogleNet": 64.40},
#     },
#     "ResNet152": {
#         400: {"AlexNet": 50.06, "ResNet152": 67.70, "VGG16": 72.30, "VGG19": 72.51, "GoogleNet": 61.34},
#         800: {"AlexNet": 52.66, "ResNet152": 76.36, "VGG16": 79.12, "VGG19": 79.05, "GoogleNet": 66.59},
#         1600: {"AlexNet": 55.01, "ResNet152": 80.89, "VGG16": 82.90, "VGG19": 83.57, "GoogleNet": 70.53},
#     },
#     "VGG16": {
#         400: {"AlexNet": 49.38, "ResNet152": 64.04, "VGG16": 95.37, "VGG19": 90.67, "GoogleNet": 58.11},
#         800: {"AlexNet": 49.00, "ResNet152": 65.00, "VGG16": 95.53, "VGG19": 91.13, "GoogleNet": 57.66},
#         1600: {"AlexNet": 48.09, "ResNet152": 64.60, "VGG16": 95.65, "VGG19": 91.35, "GoogleNet": 55.85},
#     },
#     "VGG19": {
#         400: {"AlexNet": 50.31, "ResNet152": 58.81, "VGG16": 91.61, "VGG19": 93.14, "GoogleNet": 57.98},
#         800: {"AlexNet": 49.44, "ResNet152": 60.30, "VGG16": 92.09, "VGG19": 93.37, "GoogleNet": 57.27},
#         1600: {"AlexNet": 47.16, "ResNet152": 63.52, "VGG16": 93.48, "VGG19": 93.98, "GoogleNet": 57.24},
#     },
#     "GoogleNet": {
#         400: {"AlexNet": 62.16, "ResNet152": 54.65, "VGG16": 76.94, "VGG19": 77.79, "GoogleNet": 81.57},
#         800: {"AlexNet": 62.02, "ResNet152": 54.89, "VGG16": 77.06, "VGG19": 77.74, "GoogleNet": 81.56},
#         1600: {"AlexNet": 62.71, "ResNet152": 56.44, "VGG16": 78.30, "VGG19": 79.02, "GoogleNet": 82.88},
#     },
# }
# HPSR_PSP = {
#     "AlexNet": {
#         400: {"AlexNet": 91.04, "ResNet152": 39.11, "VGG16": 72.59, "VGG19": 68.24, "GoogleNet": 53.30},
#         800: {"AlexNet": 92.61, "ResNet152": 48.00, "VGG16": 77.47, "VGG19": 73.25, "GoogleNet": 63.70},
#         1600: {"AlexNet": 93.45, "ResNet152": 51.14, "VGG16": 79.66, "VGG19": 75.29, "GoogleNet": 66.93},
#     },
#     "ResNet152": {
#         400: {"AlexNet": 54.72, "ResNet152": 78.45, "VGG16": 81.70, "VGG19": 80.33, "GoogleNet": 68.04},
#         800: {"AlexNet": 56.25, "ResNet152": 81.43, "VGG16": 83.89, "VGG19": 82.53, "GoogleNet": 70.05},
#         1600: {"AlexNet": 57.59, "ResNet152": 82.91, "VGG16": 84.71, "VGG19": 83.52, "GoogleNet": 70.79},
#     },
#     "VGG16": {
#         400: {"AlexNet": 50.95, "ResNet152": 68.58, "VGG16": 96.03, "VGG19": 91.90, "GoogleNet": 64.17},
#         800: {"AlexNet": 51.02, "ResNet152": 70.28, "VGG16": 96.36, "VGG19": 92.54, "GoogleNet": 65.35},
#         1600: {"AlexNet": 50.64, "ResNet152": 70.24, "VGG16": 96.43, "VGG19": 92.79, "GoogleNet": 64.53},
#     },
#     "VGG19": {
#         400: {"AlexNet": 50.17, "ResNet152": 59.43, "VGG16": 91.94, "VGG19": 93.29, "GoogleNet": 60.53},
#         800: {"AlexNet": 49.74, "ResNet152": 60.65, "VGG16": 92.70, "VGG19": 93.94, "GoogleNet": 61.48},
#         1600: {"AlexNet": 49.81, "ResNet152": 61.76, "VGG16": 93.18, "VGG19": 94.24, "GoogleNet": 62.00},
#     },
#     "GoogleNet": {
#         400: {"AlexNet": 63.84, "ResNet152": 56.93, "VGG16": 78.18, "VGG19": 78.82, "GoogleNet": 83.63},
#         800: {"AlexNet": 63.89, "ResNet152": 57.99, "VGG16": 79.07, "VGG19": 79.56, "GoogleNet": 84.56},
#         1600: {"AlexNet": 64.55, "ResNet152": 58.48, "VGG16": 79.60, "VGG19": 80.03, "GoogleNet": 85.01},
#     },
# }
#
models = ["AlexNet", "VGG16", "VGG19", "ResNet152", "GoogleNet"]
iters = [400, 800, 1600]
#
# # 颜色
colors = ['#26A7E1', '#13AF68', '#E95412']  # 对应迭代轮次
colors_light = ['#9AD3F3', '#84D9A2', '#F7A78C']
markers = ['o', 's', '^']

for src_model in models:
    plt.figure(figsize=(9, 6))

    # 自动计算 Y 轴范围
    all_vals = []
    for it in iters:
        all_vals += [gd_uap[src_model][it][tgt_model] for tgt_model in models]
        all_vals += [hpsr_gd[src_model][it][tgt_model] for tgt_model in models]
    y_min, y_max = min(all_vals), max(all_vals)
    y_pad = (y_max - y_min) * 0.05

    for i, it in enumerate(iters):
        # GD-UAP
        y_gd = [gd_uap[src_model][it][tgt_model] for tgt_model in models]
        plt.plot(models, y_gd, linestyle='--', color=colors_light[i], marker=markers[i],
                 markersize=8, linewidth=2, label=f"{it} iters GD-UAP")

        # HPSR-GD
        y_hpsr = [hpsr_gd[src_model][it][tgt_model] for tgt_model in models]
        plt.plot(models, y_hpsr, linestyle='-', color=colors[i], marker=markers[i],
                 markersize=8, linewidth=2, label=f"{it} iters HPSR-UAP(w/GD)")

    plt.xlabel("Target Model", fontsize=14)
    plt.ylabel("Fooling Rate (%)", fontsize=14)
    # plt.title(f"Fooling Rates on {src_model} (GD-UAP vs HPSR-GD)", fontsize=16)
    plt.ylim(y_min - y_pad, y_max + y_pad)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 图例放顶部中央，两行三列
    plt.legend(title="Iterations / Method", fontsize=10, title_fontsize=12,
               loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, framealpha=0.9,columnspacing=4,frameon=False)

    plt.tight_layout()
    plt.show()