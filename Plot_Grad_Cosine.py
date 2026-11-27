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

df_psp_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
df_psp_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/PSP_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")

# TRM-UAP
df_trm_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
df_trm_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/TRM_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")

# GD-UAP
df_gd_ori = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_ORI_Analysis/grad_similarity_vgg16_gauss.csv")
df_gd_hpsr = pd.read_csv(
    "/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis/GD_UAP_HPSR_Analysis/grad_similarity_vgg16_hybrid.csv")
# =========================
# 添加滑动窗口平滑列
# =========================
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

# 设置每条曲线信息
styles = [
    ("PSP-UAP", "tab:blue", "-", df_psp_ori),
    ("HPSR-UAP w/ PSP ", "tab:orange", "-", df_psp_hpsr),
    ("TRM-UAP", "tab:purple", "-", df_trm_ori),
    ("HPSR-UAP w/ TRM", "tab:brown", "-", df_trm_hpsr),
    ("GD-UAP", "tab:green", "-", df_gd_ori),
    ("HPSR-UAP w/ GD", "tab:red", "-", df_gd_hpsr)
]

for label, color, ls, df_plot in styles:
    # 只画平滑曲线
    plt.plot(df_plot["iteration"], df_plot["cosine_similarity_smooth"],
             label=label, color=color, linestyle=ls, linewidth=1.8)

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
plt.savefig("grad_cosine_smooth_window20_no_marker.png", dpi=300)
plt.show()
