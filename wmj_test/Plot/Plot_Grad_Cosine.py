import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =========================
# 配置参数
# =========================
window_size = 20  # 滑动窗口大小

# =========================
# 读取 CSV 数据
# =========================
# PSP-UAP
# df_psp_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_alexnet_gauss.csv")
# df_psp_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_alexnet_hybrid.csv")
#
# # TRM-UAP
# df_trm_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_alexnet_gauss.csv")
# df_trm_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_alexnet_hybrid.csv")
#
# # GD-UAP
# df_gd_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_alexnet_gauss.csv")
# df_gd_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_alexnet_hybrid.csv")

# df_psp_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
# df_psp_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")
#
# # TRM-UAP
# df_trm_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
# df_trm_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")
#
# # GD-UAP
# df_gd_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
# df_gd_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")
# =========================
# 添加滑动窗口平滑列
# =========================
df_psp_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_vgg19_gauss.csv")
df_psp_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_vgg19_hybrid.csv")

# TRM-UAP
df_trm_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_vgg19_gauss.csv")
df_trm_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_vgg19_hybrid.csv")

# GD-UAP
df_gd_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_vgg19_gauss.csv")
df_gd_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_vgg19_hybrid.csv")
# df_psp_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_resnet152_jigsaw.csv")
# df_psp_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_resnet152_hybrid.csv")
#
# # TRM-UAP
# df_trm_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_resnet152_jigsaw.csv")
# df_trm_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_resnet152_hybrid.csv")
#
# # GD-UAP
# df_gd_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_resnet152_gauss.csv")
# df_gd_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_resnet152_hybrid.csv")
# df_psp_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_googlenet_jigsaw.csv")
# df_psp_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_googlenet_hybrid.csv")
#
# # TRM-UAP
# df_trm_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_googlenet_jigsaw.csv")
# df_trm_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_googlenet_hybrid.csv")
#
# # GD-UAP
# df_gd_ori = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_googlenet_gauss.csv")
# df_gd_hpsr = pd.read_csv(
#     "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_googlenet_hybrid.csv")
def add_rolling(df, window=20):
    df = df.copy()
    df["cosine_similarity_smooth"] = df["cosine_similarity"].rolling(window, min_periods=1).mean()
    return df


df_psp_ori = add_rolling(df_psp_ori, window_size)
df_psp_hpsr = add_rolling(df_psp_hpsr, window_size)
df_trm_ori = add_rolling(df_trm_ori, window_size)
df_trm_hpsr = add_rolling(df_trm_hpsr, window_size)
df_gd_ori = add_rolling(df_gd_ori, window_size)
df_gd_hpsr = add_rolling(df_gd_hpsr, window_size)

# =========================
# 绘图
# =========================
plt.figure(figsize=(8, 6))

# 设置每条曲线信息 (label, color, marker, df)
marker_iters = [200, 400, 600, 800, 1000, 1200, 1400]

styles = [
    ("PSP-UAP", "#4FC3F7", "o", df_psp_ori),             # 浅蓝 圆形
    ("HPSR-UAP (w/ PSP)", "#1565C0", "D", df_psp_hpsr),  # 深蓝 菱形
    ("TRM-UAP", "#FFF59D", "o", df_trm_ori),             # 浅黄 圆形
    ("HPSR-UAP (w/ TRM)", "#F9A825", "D", df_trm_hpsr),  # 深黄 菱形
    ("GD-UAP", "#EF9A9A", "o", df_gd_ori),               # 浅红 圆形
    ("HPSR-UAP (w/ GD)", "#C62828", "D", df_gd_hpsr),    # 深红 菱形
]

for label, color, marker, df_plot in styles:
    x = df_plot["iteration"]
    y = df_plot["cosine_similarity_smooth"]
    # 平滑曲线
    plt.plot(x, y, label=label, color=color, linewidth=1.8)
    # 只在特定迭代标 marker
    mask = x.isin(marker_iters)
    plt.plot(x[mask], y[mask], marker=marker, color=color, linestyle='none',
             markersize=9, markerfacecolor=color, markeredgecolor='black',
             markeredgewidth=0.8)

# =========================
# 图形美化
# =========================
plt.xlabel("Number of Iteration", fontsize=16)
plt.ylabel("Gradient Cosine Similarity", fontsize=16)
plt.ylim(0, 1)
plt.xlim(0, 1600)
plt.grid(alpha=0.3)
plt.legend(fontsize=10)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.tight_layout()

# =========================
# 保存和显示
# =========================
plt.savefig("grad_cosine_smooth_window20_marker.png", dpi=300)
plt.show()
