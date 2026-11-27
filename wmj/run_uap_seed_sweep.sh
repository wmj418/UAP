#!/usr/bin/env bash
# 在已激活的实验环境中运行：bash run_uap_seed_sweep.sh
# 只检查路径并显示 30 组命令：bash run_uap_seed_sweep.sh --dry-run
# 指定解释器：PYTHON_BIN=/path/to/env/bin/python bash run_uap_seed_sweep.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# 使用标准库调度，训练仍由原 Aux_Ensemble_UAP_attack.py 完成。
exec "$PYTHON_BIN" - "$SCRIPT_DIR" "$@" <<'PY'
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(sys.argv[1]).resolve()
SEEDS = (0, 1, 100, 126, 234)
SURROGATES = (
    "alexnet", "vgg16", "vgg19", "resnet152", "googlenet",
    "deit_base_patch16_224",
)
TARGETS = (
    "alexnet", "vgg16", "vgg19", "resnet101", "resnet152",
    "googlenet", "densenet121", "inception-v3",
    "vit_base_patch16_224", "deit_base_patch16_224",
)

parser = argparse.ArgumentParser(description="6 个代理模型 × 5 个种子，训练并评测 10 个目标模型。")
parser.add_argument("--dry-run", action="store_true", help="检查路径、打印命令，不启动训练或创建结果目录")
parser.add_argument("--synthetic-root", type=Path,
                    default=ROOT / "artifitial_imgs1" / "focus_logit(max)")
parser.add_argument("--val-path", type=Path, default=ROOT.parent / "data" / "Imagenet" / "val")
parser.add_argument("--test-path", type=Path, default=ROOT / "dataset" / "Nips2017" / "images")
parser.add_argument("--output-dir", type=Path, default=ROOT / "result" / "seed_sweep")
parser.add_argument("--batch-size", type=int, default=100, help="传给训练入口的 batch_size，按 README 示例默认 100")
parser.add_argument("--num-workers", type=int, default=0)
args = parser.parse_args(sys.argv[2:])
if args.batch_size < 1 or args.num_workers < 0:
    parser.error("batch-size 必须大于 0，num-workers 不能为负数")
for name in ("synthetic_root", "val_path", "test_path", "output_dir"):
    setattr(args, name, getattr(args, name).expanduser().resolve())
TRAINER = ROOT / "Aux_Ensemble_UAP_attack.py"
if not TRAINER.is_file():
    parser.error(f"训练入口不存在，请把脚本放在 wmj 项目根目录：{TRAINER}")
for path in [args.val_path, args.test_path] + [args.synthetic_root / m for m in SURROGATES]:
    if not path.is_dir():
        parser.error(f"数据目录不存在：{path}")

if args.dry_run:
    batch_root = args.output_dir / "DRY_RUN"
else:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
    batch_root = Path(tempfile.mkdtemp(prefix=prefix, dir=str(args.output_dir)))

print(f"代理模型：{', '.join(SURROGATES)}", flush=True)
print(f"训练种子：{SEEDS}；共 {len(SEEDS) * len(SURROGATES)} 组", flush=True)
print(f"测试模型（10 个）：{', '.join(TARGETS)}", flush=True)
print("合成图片供 SPS 辅助模型训练；UAP 优化沿用 jigsaw + MDM。", flush=True)
print("各组使用独立辅助权重目录；每组训练完成后由原入口直接测试这 10 个模型。", flush=True)
print(f"结果目录：{batch_root}", flush=True)

columns = ["surrogate", "seed", *TARGETS, "white_box", "black_box_avg", "all_target_avg", "uap_path"]
rows = []

def write_tables():
    # 每完成一组即落盘，后续组失败时已完成的数据仍保留；单位均为百分比。
    with (batch_root / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metrics = [*TARGETS, "white_box", "black_box_avg", "all_target_avg"]
    with (batch_root / "mean_std.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["surrogate", "completed_seeds", "metric", "mean_percent", "sample_std_percent"])
        for model in SURROGATES:
            subset = [row for row in rows if row["surrogate"] == model]
            if not subset:
                continue
            for metric in metrics:
                values = [row[metric] for row in subset]
                std = round(statistics.stdev(values), 4) if len(values) > 1 else ""
                writer.writerow([model, len(subset), metric, round(statistics.mean(values), 4), std])

def run_one(model, seed, index):
    run_dir = batch_root / model / f"seed_{seed}"
    command = [
        sys.executable, "-u", str(TRAINER),
        "--surrogate_model", model,
        "--seed", str(seed),
        "--target_model", ",".join(TARGETS),
        "--train_dataset_name", "jigsaw",
        "--aux_train_dataset_name", "Generation_images",
        "--aux_train_dataset_path", str(args.synthetic_root / model),
        "--aux_checkpoints_path", str(run_dir / "aux_checkpoints"),
        "--val_dataset_name", "IMAGENET",
        "--val_dataset_path", str(args.val_path),
        "--test_dataset_name", "NIPS2017",
        "--test_dataset_path", str(args.test_path),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--save_result", "true",
        "--experiment_title", f"seed_sweep_{model}_{seed}",
    ]
    print(f"\n[{index}/30] 代理模型={model}，种子={seed}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    run_dir.mkdir(parents=True)
    (run_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    # 不按修改时间猜测 UAP；使用本次进程打印的时间标识，并排除已有文件。
    existing = set((ROOT / "result" / "MDM").glob(f"*/uap/jigsaw/{model}/{model}.npy"))
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    log_path = run_dir / "train_test.log"
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                return_code = process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
    if return_code:
        raise RuntimeError(f"训练/测试退出码 {return_code}，日志：{log_path}")
    text = log_path.read_text(encoding="utf-8")
    timestamps = re.findall(r"^当前时间为：([^\r\n]+)", text, flags=re.MULTILINE)
    if len(timestamps) != 1:
        raise RuntimeError(f"无法唯一定位本次 UAP，日志：{log_path}")
    timestamp = timestamps[0].strip()
    datetime.datetime.strptime(timestamp, "%Y-%m-%d %H.%M.%S")
    source_uap = ROOT / "result" / "MDM" / timestamp / "uap" / "jigsaw" / model / f"{model}.npy"
    if source_uap in existing or not source_uap.is_file() or source_uap.stat().st_size == 0:
        raise RuntimeError(f"本次未生成新的有效 UAP：{source_uap}")
    uap_path = run_dir / "uap.npy"
    shutil.copy2(source_uap, uap_path)
    matches = re.findall(r"在" + re.escape(model) + r"上生成的UAP对目标模型(\S+)的攻击成功率为\s*([\d.]+)%", text)
    scores = {target: float(value) for target, value in matches}
    missing = [target for target in TARGETS if target not in scores]
    # 原入口会吞掉单个测试模型的异常，这里必须确认 10 个模型全部成功。
    if missing:
        raise RuntimeError(f"缺少测试结果：{', '.join(missing)}；UAP 已保留在 {uap_path}；日志：{log_path}")
    black = [scores[target] for target in TARGETS if target != model]
    row = {
        "surrogate": model, "seed": seed,
        **{target: scores[target] for target in TARGETS},
        "white_box": scores[model],
        "black_box_avg": round(statistics.mean(black), 4),
        "all_target_avg": round(statistics.mean(scores[target] for target in TARGETS), 4),
        "uap_path": str(uap_path),
    }
    (run_dir / "summary.json").write_text(json.dumps(
        {**row, "source_uap": str(source_uap), "metric_unit": "percent",
         "note": "分数来自原入口打印的两位小数；black_box_avg 排除代理模型自身。"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows.append(row)
    write_tables()
    print(f"本组完成：{uap_path}", flush=True)

try:
    index = 0
    for model in SURROGATES:
        for seed in SEEDS:
            index += 1
            run_one(model, seed, index)
except KeyboardInterrupt:
    print(f"\n已中断；已完成结果保留在：{batch_root}", file=sys.stderr)
    sys.exit(130)
except Exception as error:
    print(f"\n批次停止：{error}\n已完成结果保留在：{batch_root}", file=sys.stderr)
    sys.exit(1)
print("\n预览完成，未启动训练。" if args.dry_run else f"\n30 组全部完成：{batch_root / 'results.csv'}", flush=True)
PY
