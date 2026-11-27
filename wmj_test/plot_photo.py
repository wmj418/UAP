import matplotlib.pyplot as plt
import numpy as np

# 模型名称
models = ["AlexNet", "VGG16", "VGG19", "ResNet152", "GoogleNet"]

# 各攻击方法的数据
data = {
    "GD-UAP":      [91.96, 92.92, 90.23, 24.7, 71.26],
    "TRM-UAP":     [92.33, 94.48, 91.51, 63.19, 69.52],
    "PSP-UAP":     [91.81, 95.72, 94.90, 81.23, 83.73],
    "HPSR-GD":     [95.21, 95.03, 89.88, 36.08, 78.64],
    "HPSR-TRM":    [92.99, 94.37, 91.07, 70.48, 78.36],
    "HPSR-PSP":    [93.80, 96.61, 94.52, 85.18, 85.23],
}

plt.figure(figsize=(8, 5))

# 画每一条折线
for attack, values in data.items():
    plt.plot(models, values, marker='o', linewidth=2, label=attack)

# 图像美化
plt.title("Attack Performance on Different Models", fontsize=16)
plt.xlabel("Target Model", fontsize=14)
plt.ylabel("Fooling Rate (%)", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.show()
targets = ["AlexNet", "VGG16", "VGG19", "ResNet152", "GoogleNet"]

# 代理模型 = AlexNet
alexnet_data = {
    "GD-UAP":    [91.96, 58.51, 57.31, 32.29, 51.19],
    "TRM-UAP":   [92.33, 69.86, 67.37, 43.48, 56.98],
    "PSP-UAP":   [91.81, 75.35, 72.05, 48.56, 63.92],
    "HPSR-GD":   [95.21, 64.61, 63.85, 41.30, 60.72],
    "HPSR-TRM":  [92.99, 68.95, 67.59, 41.84, 59.49],
    "HPSR-PSP":  [93.80, 80.74, 76.77, 53.01, 69.22],
}

# 代理模型 = VGG16
vgg16_data = {
    "GD-UAP":    [44.34, 92.92, 87.21, 47.62, 40.37],
    "TRM-UAP":   [46.99, 94.48, 89.99, 57.66, 48.84],
    "PSP-UAP":   [48.03, 95.53, 91.64, 63.06, 54.14],
    "HPSR-GD":   [47.28, 95.03, 91.17, 65.79, 56.02],
    "HPSR-TRM":  [48.44, 94.13, 90.21, 63.57, 55.27],
    "HPSR-PSP":  [51.36, 96.61, 92.83, 72.79, 64.39],
}

# 代理模型 = ResNet152
resnet152_data = {
    "GD-UAP":    [42.00, 36.54, 35.60, 24.70, 25.36],
    "TRM-UAP":   [44.25, 74.34, 70.86, 63.19, 53.99],
    "PSP-UAP":   [55.39, 84.15, 85.44, 81.23, 70.06],
    "HPSR-GD":   [43.67, 38.33, 38.51, 36.08, 29.34],
    "HPSR-TRM":  [53.98, 79.04, 76.47, 70.48, 57.33],
    "HPSR-PSP":  [60.61, 88.93, 86.48, 85.18, 72.34],
}

#--------------------------------------
# 绘图函数
#--------------------------------------
def plot_attack_results(data_dict, title):
    plt.figure(figsize=(8, 5))
    for attack_name, values in data_dict.items():
        plt.plot(targets, values, marker='o', linewidth=2, label=attack_name)

    plt.title(title, fontsize=16)
    plt.ylabel("Fooling Rate (%)", fontsize=14)
    plt.xlabel("Target Model", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.5)

    # 关键：把 legend 固定到右侧
    plt.legend(fontsize=10, bbox_to_anchor=(1.05, 0.5), loc="center left", borderaxespad=0)

    plt.tight_layout()
    plt.show()


#--------------------------------------
# 分别画三张图
#--------------------------------------
plot_attack_results(alexnet_data, "Attack Transferability (Proxy = AlexNet)")
plot_attack_results(vgg16_data, "Attack Transferability (Proxy = VGG16)")
plot_attack_results(resnet152_data, "Attack Transferability (Proxy = ResNet152)")