import matplotlib.pyplot as plt
import numpy as np

# 数据
models = ['AlexNet', 'VGG16', 'VGG19', 'ResNet152', 'GoogleNet']

# AlexNet as surrogate
# Columns: AlexNet, VGG16, VGG19, ResNet152, GoogleNet
PSP_UAP = [92.42, 75.89, 72.98, 48.89, 64.93]
HP_PSP  = [93.99, 76.46, 73.34, 51.18, 67.43]
SR_PSP  = [93.21, 79.08, 76.11, 51.77, 67.35]
HPSR_PSP = [93.76, 79.85, 75.73, 52.31, 67.70]

# # VGG16 as surrogate
# PSP_UAP = [47.65, 95.58, 91.51, 64.16, 54.93]
# HP_PSP  = [49.76, 96.33, 92.47, 70.71, 62.90]
# SR_PSP = [50.43, 95.34, 91.23, 63.37, 55.10]
# HPSR_PSP = [51.27, 96.51, 92.67, 72.16, 65.18]
#
# VGG19 as surrogate
PSP_UAP = [45.94, 94.28, 94.52, 64.47, 55.43]
HP_PSP = [48.27, 93.34, 94.13, 60.90, 60.75]
SR_PSP  = [47.01, 93.95, 94.41, 64.40, 57.40]
HPSR_PSP = [49.32, 93.41, 94.45, 61.28, 61.54]
#
# # ResNet152 as surrogate
PSP_UAP = [55.78, 84.70, 85.65, 82.46, 71.77]
HP_PSP  = [58.18, 87.03, 84.95, 82.94, 70.65]
SR_PSP  = [57.86, 87.31, 87.22, 86.38, 74.04]
HPSR_PSP = [59.14, 87.79, 85.76, 85.84, 72.83]
#
# # GoogleNet as surrogate
PSP_UAP = [63.25, 79.72, 80.43, 58.57, 83.69]
HP_PSP  = [65.25, 80.12, 80.24, 58.83, 83.98]
SR_PSP  = [63.89, 79.80, 80.73, 59.30, 84.55]
HPSR_PSP = [64.99, 80.47, 81.05, 59.67, 84.78]


x = np.arange(len(models))
width = 0.2

# 花纹列表
hatches = ['o', '/', '\\', 'x']  # 每个方法一个纹理
colors = ['#7fb2d3', '#8dd3c9', '#ffb55f', '#fc7f71']

plt.figure(figsize=(10, 6))

# 画柱子，设置 edgecolor='white' 让花纹是白色
bars1 = plt.bar(x - 1.5*width, PSP_UAP, width, label='PSP-UAP', color=colors[0],
                hatch=hatches[0], edgecolor='white', linewidth=1.5)
bars2 = plt.bar(x - 0.5*width, HP_PSP, width, label='HP-PSP', color=colors[1],
                hatch=hatches[1], edgecolor='white', linewidth=1.5)
bars3 = plt.bar(x + 0.5*width, SR_PSP, width, label='SR-PSP', color=colors[2],
                hatch=hatches[2], edgecolor='white', linewidth=1.5)
bars4 = plt.bar(x + 1.5*width, HPSR_PSP, width, label='HPSR-PSP', color=colors[3],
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
