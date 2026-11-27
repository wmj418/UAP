import matplotlib.pyplot as plt
import numpy as np

# 数据
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']

# ===== GD-UAP =====
GD_UAP_AlexNet_Gauss   = [91.29, 60.06, 58.14, 32.95, 50.74]
GD_UAP_AlexNet_Jigsaw  = [85.08, 39.81, 36.85, 19.94, 26.13]
GD_UAP_AlexNet_Perlin  = [94.84, 61.74, 60.67, 38.11, 56.17]

# ===== TRM-UAP =====
TRM_UAP_AlexNet_Gauss  = [91.41, 67.64, 64.95, 39.36, 52.84]
TRM_UAP_AlexNet_Jigsaw = [83.25, 58.72, 55.61, 30.30, 43.95]
TRM_UAP_AlexNet_Perlin = [94.12, 63.92, 62.08, 38.37, 56.51]

# ===== PSP-UAP =====
PSP_UAP_AlexNet_Gauss  = [92.42, 75.89, 72.98, 48.89, 64.93]
PSP_UAP_AlexNet_Jigsaw = [92.50, 69.80, 67.87, 42.97, 62.19]
PSP_UAP_AlexNet_Perlin = [96.12, 69.26, 66.91, 43.82, 63.27]

# ===== HPSR =====
HPSR_GD_AlexNet        = [95.39, 65.46, 64.88, 41.88, 61.26]
HPSR_TRM_AlexNet       = [93.36, 68.66, 66.71, 42.28, 59.47]
HPSR_PSP_AlexNet       = [93.76, 79.85, 75.73, 52.31, 67.70]

# ===== GD-UAP =====
GD_UAP_VGG16_Gauss   = [44.52, 93.10, 87.77, 48.63, 41.10]
GD_UAP_VGG16_Jigsaw  = [48.36, 93.86, 89.15, 64.48, 56.67]
GD_UAP_VGG16_Perlin  = [46.13, 94.98, 91.39, 64.56, 54.23]

# ===== TRM-UAP =====
TRM_UAP_VGG16_Gauss  = [47.10, 95.03, 90.58, 59.86, 49.86]
TRM_UAP_VGG16_Jigsaw = [48.90, 93.78, 89.44, 64.94, 55.35]
TRM_UAP_VGG16_Perlin = [46.99, 94.33, 90.02, 61.83, 53.47]

# ===== PSP-UAP =====
PSP_UAP_VGG16_Gauss  = [47.65, 95.58, 91.51, 64.16, 54.93]
PSP_UAP_VGG16_Jigsaw = [52.02, 95.70, 91.74, 74.74, 67.71]
PSP_UAP_VGG16_Perlin = [52.07, 95.73, 90.46, 61.29, 56.67]

# ===== HPSR =====
HPSR_GD_VGG16        = [47.33, 94.98, 91.00, 66.77, 56.75]
HPSR_TRM_VGG16       = [48.65, 94.03, 89.90, 64.29, 54.50]
HPSR_PSP_VGG16       = [51.27, 96.51, 92.67, 72.16, 65.18]

# ===== GD-UAP =====
GD_UAP_VGG19_Gauss   = [45.79, 88.43, 90.15, 44.18, 42.53]
GD_UAP_VGG19_Jigsaw  = [50.88, 87.18, 86.70, 48.80, 53.45]
GD_UAP_VGG19_Perlin  = [48.14, 89.22, 88.97, 44.68, 48.71]

# ===== TRM-UAP =====
TRM_UAP_VGG19_Gauss  = [46.60, 90.83, 91.99, 49.91, 47.30]
TRM_UAP_VGG19_Jigsaw = [50.18, 86.57, 88.25, 50.44, 54.17]
TRM_UAP_VGG19_Perlin = [48.34, 90.43, 91.49, 51.20, 53.17]

# ===== PSP-UAP =====
PSP_UAP_VGG19_Gauss  = [45.94, 94.28, 94.52, 64.47, 55.43]
PSP_UAP_VGG19_Jigsaw = [47.36, 88.12, 91.13, 52.22, 53.94]
PSP_UAP_VGG19_Perlin = [53.63, 91.03, 94.00, 49.06, 54.58]

# ===== HPSR =====
HPSR_GD_VGG19        = [49.25, 89.64, 89.69, 48.44, 51.78]
HPSR_TRM_VGG19       = [50.07, 89.61, 91.19, 52.32, 54.74]
HPSR_PSP_VGG19       = [49.32, 93.41, 94.45, 61.28, 61.54]

# ===== GD-UAP =====
GD_UAP_ResNet152_Gauss   = [44.14, 39.85, 38.63, 33.45, 28.13]
GD_UAP_ResNet152_Jigsaw  = [44.28, 37.76, 35.83, 25.69, 25.17]
GD_UAP_ResNet152_Perlin  = [43.23, 37.77, 36.38, 29.39, 26.99]

# ===== TRM-UAP =====
TRM_UAP_ResNet152_Gauss  = [52.03, 74.00, 75.70, 60.55, 56.20]
TRM_UAP_ResNet152_Jigsaw = [43.96, 72.55, 68.67, 61.26, 51.65]
TRM_UAP_ResNet152_Perlin = [50.91, 76.14, 72.76, 71.88, 55.48]

# ===== PSP-UAP =====
PSP_UAP_ResNet152_Gauss  = [59.52, 81.51, 81.16, 73.56, 70.79]
PSP_UAP_ResNet152_Jigsaw = [55.78, 84.70, 85.65, 82.46, 71.77]
PSP_UAP_ResNet152_Perlin = [58.31, 87.13, 84.94, 84.95, 68.70]

# ===== HPSR =====
HPSR_GD_ResNet152        = [43.10, 39.45, 39.54, 41.15, 31.11]
HPSR_TRM_ResNet152       = [55.67, 78.60, 76.58, 70.04, 58.52]
HPSR_PSP_ResNet152       = [59.14, 87.79, 85.76, 85.84, 72.83]

# ===== GD-UAP =====
GD_UAP_GoogleNet_Gauss   = [58.02, 67.70, 66.85, 44.10, 70.95]
GD_UAP_GoogleNet_Jigsaw  = [56.09, 70.16, 70.19, 48.08, 77.36]
GD_UAP_GoogleNet_Perlin  = [57.92, 69.90, 69.52, 47.94, 78.46]

# ===== TRM-UAP =====
TRM_UAP_GoogleNet_Gauss  = [45.89, 41.33, 39.83, 27.53, 40.66]
TRM_UAP_GoogleNet_Jigsaw = [57.88, 74.29, 73.68, 52.73, 76.48]
TRM_UAP_GoogleNet_Perlin = [58.08, 72.30, 71.65, 49.27, 78.99]

# ===== PSP-UAP =====
PSP_UAP_GoogleNet_Gauss  = [67.09, 79.30, 79.94, 57.85, 81.70]
PSP_UAP_GoogleNet_Jigsaw = [63.25, 79.72, 80.43, 58.57, 83.69]
PSP_UAP_GoogleNet_Perlin = [65.97, 80.87, 80.50, 59.33, 84.40]

# ===== HPSR =====
HPSR_GD_GoogleNet        = [58.76, 70.82, 70.77, 48.87, 78.53]
HPSR_TRM_GoogleNet       = [59.77, 76.19, 77.38, 55.78, 82.44]
HPSR_PSP_GoogleNet       = [64.99, 80.47, 81.05, 59.67, 84.78]


x = np.arange(len(models))
width = 0.2

# 花纹列表
hatches = ['o', '/', '\\', 'x']  # 每个方法一个纹理
colors = ['#C39EBB', '#C3D9B1', '#98BEE7', '#FF958C']
# colors = ['#3083DB', '#F090BA', '#81BBF3', '#FFBFCD']
# colors = ['#eb9257', '#faca52', '#49b4cc', '#9b99cc']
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
bars1 = plt.bar(x - 1.5*width,GD_UAP_AlexNet_Gauss, width, label='GD-UAP (gauss)', color=colors[0],
                hatch=hatches[0], edgecolor='white', linewidth=1.5)
bars2 = plt.bar(x - 0.5*width,GD_UAP_AlexNet_Jigsaw, width, label='GD-UAP (jigsaw)', color=colors[1],
                hatch=hatches[1], edgecolor='white', linewidth=1.5)
bars3 = plt.bar(x + 0.5*width,GD_UAP_AlexNet_Perlin, width, label='GD-UAP (perlin)', color=colors[2],
                hatch=hatches[2], edgecolor='white', linewidth=1.5)
bars4 = plt.bar(x + 1.5*width,HPSR_GD_AlexNet,width, label='HPSR-UAP (w/GD)', color=colors[3],
                hatch=hatches[3], edgecolor='white', linewidth=1.5)

# 横向网格线
plt.grid(axis='y', linestyle='--', linewidth=0.8, alpha=0.7)

# 坐标轴和标题
plt.xticks(x, models, fontsize=18)
plt.yticks(fontsize=12)
plt.xlabel('Target Models', fontsize=18)
plt.ylabel('Fooling Rate', fontsize=18)
plt.ylim(0, 100)

# 图例
plt.legend(fontsize=16)

plt.tight_layout()
plt.show()
