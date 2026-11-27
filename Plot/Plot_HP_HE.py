import matplotlib.pyplot as plt
import numpy as np

# 数据
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']
# AlexNet as surrogate
# Columns: AlexNet, VGG16, VGG19, ResNet152, GoogleNet
PSP_UAP_AlexNet = [92.42, 75.89, 72.98, 48.89, 64.93]
TRM_UAP_AlexNet = [91.41, 67.64, 64.41, 39.36, 52.84]
GD_UAP_AlexNet = [91.29, 60.06, 58.14, 32.95, 50.74]
HE_GD_AlexNet  = [94.84, 63.20, 62.62, 40.38, 58.85]
HE_TRM_AlexNet = [95.60, 66.15, 65.84, 41.30, 59.80]
HE_PSP_AlexNet = [93.78, 78.41, 74.61, 51.73, 67.92]

HP_GD_AlexNet  = [95.50, 64.32, 63.35, 41.09, 60.13]
HP_TRM_AlexNet = [95.80, 66.62, 66.41, 42.23, 60.90]
HP_PSP_AlexNet = [93.99, 76.46, 73.34, 51.18, 67.43]


# # VGG16 as surrogate
PSP_UAP_VGG16 = [47.65, 95.58, 91.51, 64.16, 54.93]
GD_UAP_VGG16  = [44.52, 93.10, 87.77, 48.63, 41.10]
TRM_UAP_VGG16 = [47.10, 95.03, 90.58, 59.86, 49.86]
HE_GD_VGG16  = [47.90, 93.49, 89.10, 61.54, 52.74]
HE_TRM_VGG16 = [47.35, 94.63, 90.88, 62.19, 52.66]
HE_PSP_VGG16 = [49.45, 96.15, 91.58, 66.52, 57.60]

HP_GD_VGG16  = [48.27, 94.85, 90.70, 65.41, 55.81]
HP_TRM_VGG16 = [48.12, 95.72, 90.93, 63.95, 53.88]
HP_PSP_VGG16 = [49.76, 96.33, 92.47, 70.71, 62.90]

# VGG19 as surrogate
PSP_UAP_VGG19 = [45.94, 94.28, 94.52, 64.47, 55.43]
GD_UAP_VGG19  = [45.79, 88.43, 90.15, 44.18, 42.53]
TRM_UAP_VGG19 = [46.60, 90.83, 91.99, 49.91, 47.30]
HE_GD_VGG19  = [47.86, 87.80, 88.14, 48.87, 51.59]
HE_TRM_VGG19 = [49.66, 90.94, 92.71, 53.88, 55.12]
HE_PSP_VGG19 = [47.41, 92.40, 93.95, 59.06, 57.13]

HP_GD_VGG19  = [49.29, 89.56, 89.94, 49.15, 52.07]
HP_TRM_VGG19 = [49.93, 90.98, 92.82, 54.96, 56.43]
HP_PSP_VGG19 = [48.27, 93.34, 94.13, 60.90, 60.75]

# # ResNet152 as surrogate
PSP_UAP_ResNet152 = [55.78, 84.70, 85.65, 82.46, 71.77]
GD_UAP_ResNet152  = [44.14, 39.85, 38.63, 33.45, 28.13]
TRM_UAP_ResNet152 = [43.96, 72.55, 68.67, 61.26, 51.65]
HE_GD_ResNet152  = [40.58, 37.77, 36.32, 33.30, 27.04]
HE_TRM_ResNet152 = [52.43, 78.93, 75.52, 70.28, 56.15]
HE_PSP_ResNet152 = [58.05, 86.74, 83.50, 82.20, 69.11]

HP_GD_ResNet152  = [41.89, 40.72, 39.34, 35.87, 28.25]
HP_TRM_ResNet152 = [53.02, 79.81, 76.28, 71.46, 57.83]
HP_PSP_ResNet152 = [58.18, 87.03, 84.95, 82.94, 70.65]

#
# # GoogleNet as surrogate
PSP_UAP_GoogleNet = [63.25, 79.72, 80.43, 58.57, 83.69]
GD_UAP_GoogleNet  = [58.02, 67.70, 66.85, 44.10, 70.95]
TRM_UAP_GoogleNet = [57.88, 74.29, 73.68, 52.73, 76.48]
HE_GD_GoogleNet  = [58.13, 71.28, 71.16, 49.70, 78.83]
HE_TRM_GoogleNet = [58.56, 73.10, 72.87, 49.97, 78.05]
HE_PSP_GoogleNet = [64.73, 79.93, 79.65, 57.94, 83.86]

HP_GD_GoogleNet  = [59.85, 72.52, 72.24, 51.64, 79.98]
HP_TRM_GoogleNet = [59.90, 74.00, 73.73, 52.84, 79.37]
HP_PSP_GoogleNet = [65.25, 80.12, 80.24, 58.83, 83.98]


x = np.arange(len(models))
width = 0.25

# 花纹 & 颜色
# hatches = ['o', '/', '\\']
# colors  = ['#299D8F', '#E9C46A', '#D87659']
#
# plt.figure(figsize=(10, 6))
#
# plt.bar(x - width, GD_UAP_AlexNet, width,
#         label='GD_UAP',
#         color=colors[0], hatch=hatches[0],
#         edgecolor='white', linewidth=1.5)
#
# plt.bar(x, HE_GD_AlexNet, width,
#         label='HE-GD',
#         color=colors[1], hatch=hatches[1],
#         edgecolor='white', linewidth=1.5)
#
# plt.bar(x + width, HP_GD_AlexNet, width,
#         label='HP-GD',
#         color=colors[2], hatch=hatches[2],
#         edgecolor='white', linewidth=1.5)
hatches = ['o', '/', '\\']
# colors  = ['#7fb2d3', '#8dd3c9', '#ffb55f']
# colors = ['#b395bd', '#7eafe0', '#e88279']
colors = ['#299e90', '#e6c26e', '#d97759']

plt.figure(figsize=(10, 6))

plt.bar(x - width, GD_UAP_AlexNet, width,
        label='GD-UAP',
        color=colors[0], hatch=hatches[0],
        edgecolor='white', linewidth=1.5)

plt.bar(x, HE_GD_AlexNet, width,
        label='HE-UAP(w/GD)',
        color=colors[1], hatch=hatches[1],
        edgecolor='white', linewidth=1.5)

plt.bar(x + width, HP_GD_AlexNet, width,
        label='HP-UAP(w/GD)',
        color=colors[2], hatch=hatches[2],
        edgecolor='white', linewidth=1.5)
# 横向网格线
plt.grid(axis='y', linestyle='--', linewidth=0.8, alpha=0.7)

# 坐标轴
plt.xticks(x, models, fontsize=18)
plt.yticks(fontsize=12)
plt.xlabel('Target Models', fontsize=18)
plt.ylabel('Fooling Rate', fontsize=18)
plt.ylim(20, 100)

# 图例
plt.legend(fontsize=16)

plt.tight_layout()
plt.show()
