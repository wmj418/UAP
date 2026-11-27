from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


# =========================
# 配置参数
# =========================
WINDOW_SIZE = 20
MARKER_ITERS = list(range(100, 1600, 100))  # 每 100 轮一个点
DATA_ROOT = Path("/mnt/experiment_data/tanzhi/UAP_DATA/Grad_analysis")
OUTPUT_DIR = Path(".")

# 仅用于显示的轻微纵向错位，避免低值曲线和 marker 重叠；设为 0 即关闭。
DISPLAY_OFFSETS = {
    "TRM-UAP": 0.018,
    "HPSR-UAP (w/ TRM)": 0.012,
    "GD-UAP": -0.018,
    "HPSR-UAP (w/ GD)": -0.012,
}

# 按此列表顺序依次读取并保存 PDF。
# ResNet152/GoogLeNet 的原始 GD 文件沿用现有命名中的 gauss 后缀。
MODELS = [
    {"name": "alexnet", "ori_suffix": "gauss", "gd_ori_suffix": "gauss"},
    {"name": "vgg16", "ori_suffix": "gauss", "gd_ori_suffix": "gauss"},
    {"name": "vgg19", "ori_suffix": "gauss", "gd_ori_suffix": "gauss"},
    {"name": "resnet152", "ori_suffix": "jigsaw", "gd_ori_suffix": "gauss"},
    {"name": "googlenet", "ori_suffix": "jigsaw", "gd_ori_suffix": "gauss"},
]

METHOD_STYLES = [
    # PSP：浅蓝 / 深蓝
    ("PSP-UAP", "#6BAED6", "o", "--", "PSP_UAP_ORI_Analysis", "ori"),
    ("HPSR-UAP (w/ PSP)", "#2171B5", "D", "-", "PSP_UAP_HPSR_Analysis", "hpsr"),

    # TRM：杏橙 / 焦橙
    ("TRM-UAP", "#F0A35E", "o", "--", "TRM_UAP_ORI_Analysis", "ori"),
    ("HPSR-UAP (w/ TRM)", "#C65D17", "D", "-", "TRM_UAP_HPSR_Analysis", "hpsr"),

    # GD：灰紫 / 深紫
    ("GD-UAP", "#A995C9", "o", "--", "GD_UAP_ORI_Analysis", "gd_ori"),
    ("HPSR-UAP (w/ GD)", "#7053A1", "D", "-", "GD_UAP_HPSR_Analysis", "hpsr"),
]


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.linewidth": 0.8,
        "legend.frameon": True,
    }
)


def add_rolling(df: pd.DataFrame, window: int) -> pd.DataFrame:
    required = {"iteration", "cosine_similarity"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少列: {sorted(missing)}")
    result = df.copy()
    result["cosine_similarity_smooth"] = (
        result["cosine_similarity"].rolling(window, min_periods=1).mean()
    )
    return result


def csv_path(model: dict, analysis_dir: str, suffix_kind: str) -> Path:
    suffix = model["ori_suffix"]
    if suffix_kind == "gd_ori":
        suffix = model["gd_ori_suffix"]
    elif suffix_kind == "hpsr":
        suffix = "hybrid"
    return DATA_ROOT / analysis_dir / f"grad_similarity_{model['name']}_{suffix}.csv"


def plot_model(model: dict) -> Path:
    data = []
    for label, color, marker, linestyle, analysis_dir, suffix_kind in METHOD_STYLES:
        path = csv_path(model, analysis_dir, suffix_kind)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {model['name']} 的数据文件: {path}")
        df = add_rolling(pd.read_csv(path), WINDOW_SIZE)
        data.append((label, color, marker, linestyle, df))

    fig, ax = plt.subplots(figsize=(12, 6))
    for label, color, marker, linestyle, df_plot in data:
        x = df_plot["iteration"]
        y = (
            df_plot["cosine_similarity_smooth"]
            + DISPLAY_OFFSETS.get(label, 0.0)
        ).clip(0, 1)
        ax.plot(x, y, color=color, linewidth=1.8, linestyle=linestyle)
        mask = x.isin(MARKER_ITERS)
        ax.plot(
            x[mask],
            y[mask],
            marker=marker,
            color=color,
            linestyle="none",
            markersize=7,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.9,
            alpha=0.9,
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            lw=2.0,
            linestyle=linestyle,
            marker=marker,
            markersize=5.5,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            alpha=0.9,
            label=label,
        )
        for label, color, marker, linestyle, *_ in METHOD_STYLES
    ]

    ax.set_xlabel("Number of Iteration", fontsize=16)
    ax.set_ylabel("Gradient Cosine Similarity", fontsize=16)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1600)
    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        ncol=1,
        fontsize=10,
        handlelength=2.6,
        handletextpad=0.7,
        columnspacing=1.8,
        borderaxespad=0,
        facecolor="white",
        edgecolor="gray",
    )
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"grad_cosine_{model['name']}_smooth_window{WINDOW_SIZE}_marker.pdf"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    for model in MODELS:
        output = plot_model(model)
        print(f"已保存: {output}")
