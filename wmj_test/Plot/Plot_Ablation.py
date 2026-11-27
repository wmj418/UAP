import matplotlib.pyplot as plt
import numpy as np

# 数据
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']

# AlexNet as surrogate
# Columns: AlexNet, VGG16, VGG19, ResNet152, GoogleNet
# PSP_UAP = [92.42, 75.89, 72.98, 48.89, 64.93]
# HP_PSP  = [93.99, 76.46, 73.34, 51.18, 67.43]
# SR_PSP  = [93.21, 79.08, 76.11, 51.77, 67.35]
# HPSR_PSP = [93.76, 79.85, 75.73, 52.31, 67.70]

# # # VGG16 as surrogate
# PSP_UAP = [47.65, 95.58, 91.51, 64.16, 54.93]
# HP_PSP  = [49.76, 96.33, 92.47, 70.71, 62.90]
# SR_PSP = [50.43, 95.34, 91.23, 63.37, 55.10]
# HPSR_PSP = [51.27, 96.51, 92.67, 72.16, 65.18]
#
# # VGG19 as surrogate
# PSP_UAP = [45.94, 94.28, 94.52, 64.47, 55.43]
# HP_PSP = [48.27, 93.34, 94.13, 60.90, 60.75]
# SR_PSP  = [47.01, 93.95, 94.41, 64.40, 57.40]
# HPSR_PSP = [49.32, 93.41, 94.45, 61.28, 61.54]
# #
# # # ResNet152 as surrogate
# PSP_UAP = [55.78, 84.70, 85.65, 82.46, 71.77]
# HP_PSP  = [58.18, 87.03, 84.95, 82.94, 70.65]
# SR_PSP  = [57.86, 87.31, 87.22, 86.38, 74.04]
# HPSR_PSP = [59.14, 87.79, 85.76, 85.84, 72.83]
# #
# # # GoogleNet as surrogate
# PSP_UAP = [63.25, 79.72, 80.43, 58.57, 83.69]
# HP_PSP  = [65.25, 80.12, 80.24, 58.83, 83.98]
# SR_PSP  = [63.89, 79.80, 80.73, 59.30, 84.55]
# HPSR_PSP = [64.99, 80.47, 81.05, 59.67, 84.78]

# ========================
# AlexNet as surrogate
# Columns: AlexNet, VGG16, VGG19, ResNet152, GoogleNet
GD_UAP_AlexNet     = [91.29, 60.06, 58.14, 32.95, 50.74]
TRM_UAP_AlexNet    = [91.41, 67.64, 64.95, 39.36, 52.84]
PSP_UAP_AlexNet    = [92.42, 75.89, 72.98, 48.89, 64.93]
HP_GD_AlexNet      = [95.50, 64.32, 63.35, 41.09, 60.13]
HP_TRM_AlexNet     = [94.10, 65.62, 64.41, 41.23, 59.29]
HP_PSP_AlexNet     = [93.99, 76.46, 73.34, 51.18, 67.43]
SR_GD_AlexNet      = [92.45, 61.89, 61.01, 36.25, 55.83]
SR_TRM_AlexNet     = [92.42, 70.57, 67.88, 43.60, 57.14]
SR_PSP_AlexNet     = [93.21, 79.08, 76.11, 51.77, 67.35]
HPSR_GD_AlexNet    = [95.39, 65.46, 64.88, 41.88, 61.26]
HPSR_TRM_AlexNet   = [93.36, 68.66, 66.71, 42.28, 59.47]
HPSR_PSP_AlexNet   = [93.76, 79.85, 75.73, 52.31, 67.70]

# ========================
# VGG16 as surrogate
GD_UAP_VGG16     = [44.52, 93.10, 87.77, 48.63, 41.10]
TRM_UAP_VGG16    = [47.10, 95.03, 90.58, 59.86, 49.86]
PSP_UAP_VGG16    = [47.65, 95.58, 91.51, 64.16, 54.93]
HP_GD_VGG16      = [48.27, 94.85, 90.70, 65.41, 55.81]
HP_TRM_VGG16     = [48.12, 94.12, 89.83, 63.95, 53.88]
HP_PSP_VGG16     = [49.76, 96.33, 92.47, 70.71, 62.90]
SR_GD_VGG16      = [44.83, 93.11, 87.69, 49.16, 42.12]
SR_TRM_VGG16     = [47.63, 94.84, 90.52, 59.19, 50.61]
SR_PSP_VGG16     = [50.43, 95.34, 91.23, 63.37, 55.10]
HPSR_GD_VGG16    = [47.33, 94.98, 91.00, 66.77, 56.75]
HPSR_TRM_VGG16   = [48.65, 94.03, 89.90, 64.29, 54.50]
HPSR_PSP_VGG16   = [51.27, 96.51, 92.67, 72.16, 65.18]

# ========================
# VGG19 as surrogate
GD_UAP_VGG19     = [45.79, 88.43, 90.15, 44.18, 42.53]
TRM_UAP_VGG19    = [46.60, 90.83, 91.99, 49.91, 47.30]
PSP_UAP_VGG19    = [45.94, 94.28, 94.52, 64.47, 55.43]
HP_GD_VGG19      = [49.29, 89.56, 89.94, 49.15, 52.07]
HP_TRM_VGG19     = [49.43, 89.51, 91.22, 51.96, 54.43]
HP_PSP_VGG19     = [48.27, 93.34, 94.13, 60.90, 60.75]
SR_GD_VGG19      = [45.97, 88.58, 90.17, 45.56, 43.77]
SR_TRM_VGG19     = [46.83, 90.73, 92.22, 51.13, 49.30]
SR_PSP_VGG19     = [47.01, 93.95, 94.41, 64.40, 57.40]
HPSR_GD_VGG19    = [49.25, 89.64, 89.69, 48.44, 51.78]
HPSR_TRM_VGG19   = [50.07, 89.61, 91.19, 52.32, 54.74]
HPSR_PSP_VGG19   = [49.32, 93.41, 94.45, 61.28, 61.54]

# ========================
# ResNet152 as surrogate
GD_UAP_ResNet152     = [44.14, 39.85, 38.63, 33.45, 28.13]
TRM_UAP_ResNet152    = [43.96, 72.55, 68.67, 61.26, 51.65]
PSP_UAP_ResNet152    = [55.78, 84.70, 85.65, 82.46, 71.77]
HP_GD_ResNet152      = [41.89, 40.72, 39.34, 35.87, 28.25]
HP_TRM_ResNet152     = [53.02, 78.81, 76.28, 70.46, 56.83]
HP_PSP_ResNet152     = [58.18, 87.03, 84.95, 82.94, 70.65]
SR_GD_ResNet152      = [44.45, 40.61, 39.58, 34.85, 29.56]
SR_TRM_ResNet152     = [45.00, 74.65, 70.76, 62.90, 53.60]
SR_PSP_ResNet152     = [57.86, 87.31, 87.22, 86.38, 74.04]
HPSR_GD_ResNet152    = [43.10, 39.45, 39.54, 41.15, 31.11]
HPSR_TRM_ResNet152   = [55.67, 78.60, 76.58, 70.04, 58.52]
HPSR_PSP_ResNet152   = [59.14, 87.79, 85.76, 85.84, 72.83]

# ========================
# GoogleNet as surrogate
GD_UAP_GoogleNet     = [58.02, 67.70, 66.85, 44.10, 70.95]
TRM_UAP_GoogleNet    = [57.88, 74.29, 73.68, 52.73, 76.48]
PSP_UAP_GoogleNet    = [63.25, 79.72, 80.43, 58.57, 83.69]
HP_GD_GoogleNet      = [59.25, 71.52, 71.24, 49.64, 79.38]
HP_TRM_GoogleNet     = [58.90, 72.00, 72.73, 50.84, 78.37]
HP_PSP_GoogleNet     = [65.25, 80.12, 80.24, 58.83, 83.98]
SR_GD_GoogleNet      = [60.34, 68.61, 68.40, 45.08, 71.50]
SR_TRM_GoogleNet     = [57.49, 74.25, 74.12, 53.33, 77.12]
SR_PSP_GoogleNet     = [63.89, 79.80, 80.73, 59.30, 84.55]
HPSR_GD_GoogleNet    = [58.76, 70.82, 70.77, 48.87, 78.53]
HPSR_TRM_GoogleNet   = [59.77, 76.19, 77.38, 55.78, 82.44]
HPSR_PSP_GoogleNet   = [64.99, 80.47, 81.05, 59.67, 84.78]


x = np.arange(len(models))
width = 0.2

# 花纹列表
hatches = ['o', '/', '\\', 'x']  # 每个方法一个纹理
# colors = ['#7fb2d3', '#8dd3c9', '#ffb55f', '#fc7f71']
# colors = ['#355C7D', '#6C5B7B', '#C06C84', '#F67280']
colors = ['#521262', '#6639A6', '#3490DE', '#6FE7DD']
plt.figure(figsize=(10, 6))

# 画柱子，设置 edgecolor='white' 让花纹是白色
# bars1 = plt.bar(x - 1.5*width,TRM_UAP_AlexNet, width, label='PSP-UAP', color=colors[0],
#                 hatch=hatches[0], edgecolor='white', linewidth=1.5)
# bars2 = plt.bar(x - 0.5*width, HP_TRM_AlexNet, width, label='HP-PSP', color=colors[1],
#                 hatch=hatches[1], edgecolor='white', linewidth=1.5)
# bars3 = plt.bar(x + 0.5*width, SR_TRM_AlexNet, width, label='SR-PSP', color=colors[2],
#                 hatch=hatches[2], edgecolor='white', linewidth=1.5)
# bars4 = plt.bar(x + 1.5*width, HPSR_TRM_AlexNet, width, label='HPSR-PSP', color=colors[3],
#                 hatch=hatches[3], edgecolor='white', linewidth=1.5)
bars1 = plt.bar(x - 1.5*width,GD_UAP_GoogleNet, width, label='PSP-UAP', color=colors[0],
                hatch=hatches[0], edgecolor='white', linewidth=1.5)
# bars2 = plt.bar(x - 0.5*width, HP_PSP_VGG16, width, label='HP-PSP', color=colors[1],
#                 hatch=hatches[1], edgecolor='white', linewidth=1.5)
bars2 = plt.bar(x - 0.5*width, HP_GD_GoogleNet, width, label='HP-UAP (w/GD)', color=colors[1],
                hatch=hatches[1], edgecolor='white', linewidth=1.5)
bars3 = plt.bar(x + 0.5*width, SR_GD_GoogleNet, width, label='SR-UAP (w/GD)', color=colors[2],
                hatch=hatches[2], edgecolor='white', linewidth=1.5)
bars4 = plt.bar(x + 1.5*width, HPSR_GD_GoogleNet, width, label='HPSR-UAP (w/GD)', color=colors[3],
                hatch=hatches[3], edgecolor='white', linewidth=1.5)

# 横向网格线
plt.grid(axis='y', linestyle='--', linewidth=0.8, alpha=0.7)

# 坐标轴和标题
plt.xticks(x, models, fontsize=18)
plt.yticks(fontsize=12)
plt.xlabel('Target Models', fontsize=18)
plt.ylabel('Fooling Rate', fontsize=18)
plt.ylim(40, 100)

# 图例
plt.legend(fontsize=16)

plt.tight_layout()
plt.show()
