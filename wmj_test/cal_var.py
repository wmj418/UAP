import numpy as np

# 原始数据
data = np.array([

    [0.50050, 0.93230, 0.94514, 0.62782, 0.62138],
    [0.49856, 0.93440, 0.94372, 0.62464, 0.62374],
    [0.49622, 0.93742, 0.94488, 0.62024, 0.60240],
    [0.49514, 0.93384, 0.94456, 0.62124, 0.60630],
    [0.49944, 0.93400, 0.94536, 0.61740, 0.61272]


])

models = ["alexnet", "vgg16", "vgg19", "resnet152", "googlenet"]

# 转成百分比
data = data * 100

# =========================
# 1. 每个模型 mean ± std
# =========================
mean_per_model = data.mean(axis=0)
std_per_model = data.std(axis=0)

print("=== Per-model Mean ± Std (%) ===")
for m, mean, std in zip(models, mean_per_model, std_per_model):
    print(f"{m}: {mean:.2f} ± {std:.2f}")

# =========================
# 2. Overall mean ± std
# =========================
overall_mean = data.mean()
overall_std = data.std()

print(f"\nOverall: {overall_mean:.2f} ± {overall_std:.2f}")

# =========================
# 3. Black-box mean ± std
# =========================
blackbox_data = data[:, 1:]

bb_mean = blackbox_data.mean()
bb_std = blackbox_data.std()

print(f"Black-box: {bb_mean:.2f} ± {bb_std:.2f}")

# =========================
# 4. Black-box per-model
# =========================
bb_mean_per_model = blackbox_data.mean(axis=0)
bb_std_per_model = blackbox_data.std(axis=0)

print("\n=== Black-box Per-model Mean ± Std (%) ===")
for m, mean, std in zip(models[1:], bb_mean_per_model, bb_std_per_model):
    print(f"{m}: {mean:.2f} ± {std:.2f}")