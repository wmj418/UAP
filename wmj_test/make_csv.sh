import os
import re
import pandas as pd

# ================= 配置 =================
LOG_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/Hyper_search"
OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA/PSPUAP/PSPUAP_HPSR/Final_UAP/Hyper_search/csv_tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_MODELS = ["alexnet", "vgg16", "vgg19", "resnet152", "googlenet"]
SOURCE_MODELS = TARGET_MODELS.copy()

# ================= 正则 =================
hpsr_pattern = re.compile(
    r"PSPUAP_HPSR_([\d.]+)_([\d.]+)_\d+_([a-zA-Z0-9]+)_dataset"
)

prior_pattern = re.compile(
    r"prior=hybrid_([\d.]+)_([\d.]+)_True"
)

fr_pattern = re.compile(
    r"the FR of UAP \((.*?)\) on \((.*?)\) is ([\d.]+)"
)

records = []

# ================= 解析日志 =================
for fname in os.listdir(LOG_DIR):

    if not fname.endswith(".txt"):
        continue
    if "PSPUAP_HPSR" not in fname:
        continue

    hpsr_m = hpsr_pattern.search(fname)
    prior_m = prior_pattern.search(fname)

    if hpsr_m is None or prior_m is None:
        continue

    alpha, sharpness, source_model = hpsr_m.groups()
    source_model = source_model.lower()

    w1, w2 = prior_m.groups()

    attack_name = f"HPSR-PSP ({w1}, {w2})"

    with open(os.path.join(LOG_DIR, fname), "r") as f:
        for line in f:
            m = fr_pattern.search(line)
            if m:
                _, target, fr = m.groups()
                records.append({
                    "source": source_model,
                    "attack": attack_name,
                    "target": target.lower(),
                    "FR": float(fr),
                    "alpha": float(alpha),
                    "sharpness": float(sharpness),
                    "w1": float(w1),
                    "w2": float(w2),
                })

# ================= DataFrame =================
df = pd.DataFrame(records)
print(f"[INFO] Parsed records: {len(df)}")

# ================= 每个 source model 输出 CSV =================
for src in SOURCE_MODELS:

    df_src = df[df["source"] == src]
    if df_src.empty:
        continue

    table = (
        df_src
        .pivot_table(
            index="attack",
            columns="target",
            values="FR",
            aggfunc="mean"
        )
        .reindex(columns=TARGET_MODELS)
    )

    # Average
    table["Average"] = table.mean(axis=1)

    # 转为百分比
    table = table * 100

    # 排序（可删）
    table = table.sort_values("Average")

    # 保存 CSV
    out_path = os.path.join(OUTPUT_DIR, f"hpsr_psp_{src}.csv")
    table.reset_index().to_csv(out_path, index=False)

    print(f"[OK] Saved CSV: {out_path}")
