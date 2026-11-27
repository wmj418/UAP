#!/usr/bin/env bash
# 合成数据种子 0/1/100；辅助模型及 UAP 训练种子固定为 255。
# 在激活 ae_uap 环境后运行：bash run_synthetic_seed_sweep.sh
# 预览：bash run_synthetic_seed_sweep.sh --dry-run
# 续跑：bash run_synthetic_seed_sweep.sh --resume <批次目录名>
# 默认合成类别 0–999，每类 10 张；与原生成器的默认数量一致。
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" - "$SCRIPT_DIR" "$@" <<'PY'
import argparse
import csv
import datetime
import fcntl
import hashlib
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
DATA_SEEDS = (0, 1, 100)
UAP_SEED = 255
MODELS = ("alexnet", "vgg16", "vgg19", "resnet152", "googlenet", "deit_base_patch16_224")
TARGETS = (
    "alexnet", "vgg16", "vgg19", "resnet101", "resnet152", "googlenet",
    "densenet121", "inception-v3", "vit_base_patch16_224", "deit_base_patch16_224",
)
LOSS = "focus_logit(max)"
GENERATOR = ROOT / "Create_data" / "main.py"
TRAINER = ROOT / "Aux_Ensemble_UAP_attack.py"

# 在新的 Python 进程中，先设置生成种子，再执行未经改动的原生成器。
# sys.path 模拟 python Create_data/main.py，确保 loader/utils 来自 Create_data。
GENERATOR_BOOTSTRAP = '''import os, random, runpy, sys
import numpy as np
import torch
seed = int(sys.argv[1])
entry = os.path.abspath(sys.argv[2])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
print(f"合成图片生成种子：{seed}", flush=True)
sys.path.insert(0, os.path.dirname(entry))
sys.argv = [entry, *sys.argv[3:]]
runpy.run_path(entry, run_name="__main__")
'''

TOTAL_RUNS = len(MODELS) * len(DATA_SEEDS)
parser = argparse.ArgumentParser(description=f"改变合成图片生成种子，固定 UAP 种子 255，顺序运行 {TOTAL_RUNS} 组实验。")
parser.add_argument("--dry-run", action="store_true", help="检查路径、显示全部配置；不生成图片、不训练、不写文件")
parser.add_argument("--resume", help="继续已有批次：批次目录名或完整路径；保留图片并跳过已完成组")
parser.add_argument("--max-generation-passes", type=int, default=5, help="每组本次最多运行几轮生成/补图，默认 5；单轮生成参数保持原默认值")
parser.add_argument("--synthetic-root", type=Path, default=ROOT / "artifitial_imgs2")
parser.add_argument("--output-root", type=Path, default=ROOT / "result" / "synthetic_seed_sweep")
parser.add_argument("--val-path", type=Path, default=ROOT.parent / "data" / "Imagenet" / "val")
parser.add_argument("--test-path", type=Path, default=ROOT / "dataset" / "Nips2017" / "images")
parser.add_argument("--start-class", type=int, default=0, help="起始类别，默认 0")
parser.add_argument("--end-class", type=int, default=1000, help="不含结束类别；默认 1000，即生成到类别 999")
parser.add_argument("--images-per-class", type=int, default=10, help="默认每类 10 张")
parser.add_argument("--batch-size", type=int, default=100, help="训练入口及其内置测试的 batch_size，README 示例为 100")
parser.add_argument("--num-workers", type=int, default=0, help="README 示例为 0")
parser.add_argument("--model-cache-root", type=Path, default=Path.home() / ".cache",
                    help="模型持久缓存根目录；默认 ~/.cache，同一服务器上的后续组直接复用")
parser.add_argument("--allow-model-download", action="store_true",
                    help="允许缺失模型联网下载到持久缓存；默认完全离线，只读本地缓存")
args = parser.parse_args(sys.argv[2:])
if not 0 <= args.start_class < args.end_class <= 1000:
    parser.error("类别范围必须满足 0 <= start-class < end-class <= 1000")
if args.images_per_class < 1 or args.batch_size < 1 or args.num_workers < 0 or args.max_generation_passes < 1:
    parser.error("图片数量和 batch-size 必须为正数，num-workers 不能为负数")
for name in ("synthetic_root", "output_root", "val_path", "test_path", "model_cache_root"):
    setattr(args, name, getattr(args, name).expanduser().resolve())
torch_home = args.model_cache_root / "torch"
hf_home = args.model_cache_root / "huggingface"
hf_hub_cache = hf_home / "hub"
for path in (GENERATOR, TRAINER):
    if not path.is_file():
        parser.error(f"找不到程序入口，请将脚本放在 wmj 根目录：{path}")
for path in (args.val_path, args.test_path):
    if not path.is_dir():
        parser.error(f"数据目录不存在：{path}")

saved_config = None
if args.resume:
    batch_root = Path(args.resume).expanduser()
    if not batch_root.is_absolute():
        batch_root = args.output_root / batch_root
    batch_root = batch_root.resolve()
    if not (batch_root / "config.json").is_file():
        parser.error(f"续跑批次缺少 config.json：{batch_root}")
    saved_config = json.loads((batch_root / "config.json").read_text(encoding="utf-8"))
elif args.dry_run:
    batch_root = args.output_root / "DRY_RUN"
else:
    args.output_root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
    batch_root = Path(tempfile.mkdtemp(prefix=prefix, dir=str(args.output_root)))
image_root = Path(saved_config["synthetic_root"]).resolve() if saved_config else args.synthetic_root / batch_root.name
columns = ["surrogate", "seed", *TARGETS, "uap_seed", "white_box", "black_box_avg", "all_target_avg", "synthetic_path", "uap_path"]
rows = []

def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

config = {
    "generation_seeds": DATA_SEEDS, "uap_seed": UAP_SEED,
    "surrogates": MODELS, "targets": TARGETS,
    "start_class": args.start_class, "end_class_exclusive": args.end_class,
    "images_per_class": args.images_per_class, "generation_loss": LOSS,
    "train_dataset_name": "jigsaw", "batch_size": args.batch_size, "num_workers": args.num_workers,
    "val_path": str(args.val_path), "test_path": str(args.test_path),
    "synthetic_root": str(image_root), "result_root": str(batch_root),
    "model_cache_root": str(args.model_cache_root),
    "model_loading": "persistent cache; online downloads allowed" if args.allow_model_download else "persistent cache; offline only",
    "python": sys.executable,
    "csv_seed_column": "synthetic image generation seed; UAP seed is always 255",
    "defaults_source": "Original generator defaults: classes 0-999, 10 images per class; README training example; all unspecified algorithm parameters use the original program defaults",
}
if saved_config:
    for key in ("generation_seeds", "uap_seed", "surrogates", "targets", "start_class",
                "end_class_exclusive", "images_per_class", "generation_loss",
                "train_dataset_name", "batch_size", "num_workers", "val_path", "test_path"):
        if json.dumps(saved_config.get(key)) != json.dumps(config[key]):
            parser.error(f"续跑配置不一致：{key}，原值={saved_config.get(key)}，本次={config[key]}")
    if not image_root.is_dir():
        parser.error(f"原合成图片目录不存在：{image_root}")
if not args.dry_run:
    # 同一批次只允许一个调度进程；退出时由系统自动释放锁。
    batch_lock = (batch_root / ".run.lock").open("a")
    try:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"该批次已有任务在运行：{batch_root}")
    if not saved_config:
        image_root.mkdir(parents=True, exist_ok=False)
        write_json(batch_root / "config.json", config)
    with (batch_root / "invocations.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(), "resume": bool(args.resume),
                            "python": sys.executable, "max_generation_passes": args.max_generation_passes,
                            "model_cache_root": str(args.model_cache_root),
                            "allow_model_download": args.allow_model_download,
                            "generation_protocol": "base-seed initial generation; sha256(model,base_seed,pass) for fills"}, ensure_ascii=False) + "\n")

print(f"实验：{len(MODELS)} 个代理模型 × {len(DATA_SEEDS)} 个合成图片种子 = {TOTAL_RUNS} 组", flush=True)
print(f"生成种子：{DATA_SEEDS}；辅助模型/UAP 训练种子：固定 {UAP_SEED}", flush=True)
print(f"图像配置：类别 {args.start_class}–{args.end_class - 1}，每类 {args.images_per_class} 张，损失 {LOSS}", flush=True)
print(f"训练入口：jigsaw + MDM；batch_size={args.batch_size}；num_workers={args.num_workers}", flush=True)
print(f"测试模型（10 个）：{', '.join(TARGETS)}", flush=True)
print(f"合成图片目录：{image_root}\n结果目录：{batch_root}", flush=True)
print(f"模型缓存：Torch={torch_home}；Hugging Face={hf_hub_cache}", flush=True)
print("模型加载模式：允许下载缺失模型并保存到缓存。" if args.allow_model_download else
      "模型加载模式：完全离线，只从服务器持久缓存加载（不会联网检查）。", flush=True)
if args.resume:
    print("续跑模式：复用现有图片，补齐缺图，跳过已完成组；已有 UAP 的未完成组只重新测试。", flush=True)

def run_logged(command, cwd, seed, path):
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    # 所有生成、训练、测试子进程共用服务器上的持久缓存。
    # 默认禁止 Hugging Face 发起 HEAD/GET 请求，避免代理或网络波动中断批次。
    env["TORCH_HOME"] = str(torch_home)
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_CACHE"] = str(hf_hub_cache)
    if args.allow_model_download:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
    else:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    with path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
    if code:
        raise RuntimeError(f"子进程退出码 {code}；查看日志：{path}")

def image_counts(dataset):
    expected = {str(i) for i in range(args.start_class, args.end_class)}
    actual = {p.name for p in dataset.iterdir() if p.is_dir()} if dataset.is_dir() else set()
    if actual - expected:
        raise RuntimeError(f"图片目录含额外类别：{sorted(actual - expected)}；目录：{dataset}")
    counts = {cls: len(list((dataset / cls).glob("*.png"))) for cls in sorted(expected, key=int)}
    excess = {cls: n for cls, n in counts.items() if n > args.images_per_class}
    if excess:
        raise RuntimeError(f"图片数超出目标数量，拒绝混用：{excess}；目录：{dataset}")
    return counts

def ensure_images(dataset, model, data_seed, run_dir, generation_args):
    history_path = run_dir / "generation_passes.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    # 兼容旧脚本已生成的图片和 generate.log；旧初始生成的种子仍是 data_seed。
    if not history and ((run_dir / "generate.log").exists() or any(image_counts(dataset).values())):
        history.append({"pass": 0, "kind": "legacy_initial", "seed": data_seed,
                        "note": "复用旧脚本的生成结果", "log": str(run_dir / "generate.log")})
    for _ in range(args.max_generation_passes):
        counts = image_counts(dataset)
        missing = {cls: args.images_per_class - n for cls, n in counts.items() if n < args.images_per_class}
        if not missing:
            return
        pass_no = len(history)
        if pass_no == 0:
            seed = data_seed
            kind = "initial"
        else:
            digest = hashlib.sha256(f"{model}:{data_seed}:fill:{pass_no}".encode()).digest()
            seed = int.from_bytes(digest[:4], "big")
            kind = "fill"
        log = run_dir / f"generate_pass_{pass_no:03d}.log"
        command = [sys.executable, "-u", "-c", GENERATOR_BOOTSTRAP, str(seed), str(GENERATOR), *generation_args]
        entry = {"pass": pass_no, "kind": kind, "seed": seed, "base_seed": data_seed,
                 "missing_before": missing, "log": str(log), "command": command, "state": "running"}
        history.append(entry)
        write_json(history_path, history)
        print(f"生成轮次 {pass_no}（{kind}）：缺少 {sum(missing.values())} 张，种子={seed}；已满类别由原生成器跳过。", flush=True)
        try:
            run_logged(command, ROOT, seed, log)
        except BaseException:
            entry["state"] = "interrupted_or_failed"
            write_json(history_path, history)
            raise
        after = image_counts(dataset)
        entry["state"] = "finished"
        entry["missing_after"] = {cls: args.images_per_class - n for cls, n in after.items() if n < args.images_per_class}
        write_json(history_path, history)
        if not entry["missing_after"]:
            return
    remaining = sum(args.images_per_class - n for n in image_counts(dataset).values())
    raise RuntimeError(f"本次生成/补图轮次用完后仍缺 {remaining} 张；图片已保留，可用 --resume {batch_root.name} 继续，或提高 --max-generation-passes。")

def inspect_images(dataset, model, data_seed):
    counts, digests = {}, {}
    expected_classes = {str(i) for i in range(args.start_class, args.end_class)}
    if dataset.is_dir():
        actual_classes = {p.name for p in dataset.iterdir() if p.is_dir()}
    else:
        actual_classes = set()
    if actual_classes != expected_classes:
        raise RuntimeError(f"生成图片类别不完整：{dataset}；期望 {sorted(expected_classes)}，实际 {sorted(actual_classes)}")
    for cls in sorted(expected_classes, key=int):
        images = sorted((dataset / cls).glob("*.png"))
        counts[cls] = len(images)
        if len(images) != args.images_per_class:
            raise RuntimeError(f"类别 {cls} 仅生成 {len(images)} 张，期望 {args.images_per_class} 张。为保持实验数据量一致，停止此批次：{dataset}")
        for path in images:
            digests[str(path.relative_to(dataset))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"surrogate": model, "generation_seed": data_seed, "uap_seed": UAP_SEED,
            "dataset_path": str(dataset), "class_counts": counts,
            "total_images": sum(counts.values()), "png_sha256": digests}

def write_tables():
    rows.sort(key=lambda row: (MODELS.index(row["surrogate"]), DATA_SEEDS.index(row["seed"])))
    tmp = batch_root / "results.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(batch_root / "results.csv")
    metrics = [*TARGETS, "white_box", "black_box_avg", "all_target_avg"]
    tmp = batch_root / "mean_std.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["surrogate", "completed_data_seeds", "uap_seed", "metric", "mean_percent", "sample_std_percent"])
        for model in MODELS:
            subset = [row for row in rows if row["surrogate"] == model]
            if not subset:
                continue
            for metric in metrics:
                values = [row[metric] for row in subset]
                std = round(statistics.stdev(values), 4) if len(values) > 1 else ""
                writer.writerow([model, len(subset), UAP_SEED, metric, round(statistics.mean(values), 4), std])
    tmp.replace(batch_root / "mean_std.csv")

failure_columns = ["surrogate", "seed", "stage", "error", "status_path", "log_path", "uap_path", "time"]
failures = []

def write_failures():
    tmp = batch_root / "failed_groups.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=failure_columns)
        writer.writeheader()
        writer.writerows(failures)
    tmp.replace(batch_root / "failed_groups.csv")
    write_json(batch_root / "failed_groups.json", failures)

def record_failure(model, data_seed, error):
    run_dir = batch_root / model / f"data_seed_{data_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    previous = {}
    if status_path.is_file():
        try:
            previous = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    stage = previous.get("stage", "unknown")
    message = str(error)
    failure = {
        "surrogate": model, "seed": data_seed, "stage": stage, "error": message,
        "status_path": str(status_path), "log_path": str(run_dir / "train_test.log"),
        "uap_path": str(run_dir / "uap.npy") if (run_dir / "uap.npy").is_file() else "",
        "time": datetime.datetime.now().isoformat(),
    }
    failures[:] = [item for item in failures
                   if (item["surrogate"], item["seed"]) != (model, data_seed)]
    failures.append(failure)
    write_json(status_path, {**previous, "stage": "failed", "failed_stage": stage,
                             "error": message, "failed_at": failure["time"],
                             "generation_seed": data_seed, "uap_seed": UAP_SEED})
    write_failures()

def run_one(model, data_seed, index):
    run_dir = batch_root / model / f"data_seed_{data_seed}"
    save_base = image_root / f"seed_{data_seed}"
    dataset = save_base / LOSS / model
    uap = run_dir / "uap.npy"
    reuse_uap = bool(args.resume and uap.is_file() and uap.stat().st_size)
    print(f"\n[{index}/{TOTAL_RUNS}] 模型={model}，生成种子={data_seed}，UAP 种子={UAP_SEED}", flush=True)
    if any(row["surrogate"] == model and row["seed"] == data_seed for row in rows):
        print("本组已有完整结果和 UAP，跳过。", flush=True)
        return
    # 已经保存 UAP、但测试不完整时，续跑只加载该 UAP 重测，避免重复训练。
    # 若 UAP 尚未生成，训练阶段仍从固定种子 255 在新工作目录中重新开始。
    attempt_no = 1
    while (run_dir / f"training_attempt_{attempt_no:03d}").exists():
        attempt_no += 1
    work_dir = run_dir / f"training_attempt_{attempt_no:03d}"
    generation_args = [
        "--surrogate_model", model, "--save_path", str(save_base),
        "--start_num_classes", str(args.start_class), "--end_num_classes", str(args.end_class),
        "--create_img_num", str(args.images_per_class), "--loss", LOSS,
    ]
    generation = [sys.executable, "-u", "-c", GENERATOR_BOOTSTRAP, str(data_seed), str(GENERATOR), *generation_args]
    # 原 trainer 的部分权重保存使用相对路径。cwd 和读取路径均指向本组，
    # 使所有辅助权重和原始 result/MDM 产物隔离；不修改原训练算法。
    training = [
        sys.executable, "-u", str(TRAINER),
        "--surrogate_model", model, "--seed", str(UAP_SEED),
        "--target_model", ",".join(TARGETS), "--train_dataset_name", "jigsaw",
        "--aux_train_dataset_name", "Generation_images", "--aux_train_dataset_path", str(dataset),
        "--aux_checkpoints_path", str(work_dir / "aux_models_weight"),
        "--val_dataset_name", "IMAGENET", "--val_dataset_path", str(args.val_path),
        "--test_dataset_name", "NIPS2017", "--test_dataset_path", str(args.test_path),
        "--batch_size", str(args.batch_size), "--num_workers", str(args.num_workers),
        "--save_result", "true", "--experiment_title", f"data_seed_{data_seed}_{model}_uap_{UAP_SEED}",
    ]
    if reuse_uap:
        training.extend(["--uap_path", str(uap)])
    print("生成（先通过包装器设置种子）：" + shlex.join([sys.executable, str(GENERATOR), *generation_args]), flush=True)
    if reuse_uap:
        print(f"检测到已保存 UAP，本次跳过辅助模型/UAP 训练，只重新测试：{uap}", flush=True)
    else:
        print("训练及内置 10 模型测试：" + shlex.join(training), flush=True)
    print("本次执行命令：" + shlex.join(training), flush=True)
    print(f"训练工作目录：{work_dir}", flush=True)
    if args.resume:
        counts = image_counts(dataset)
        print(f"复用图片 {sum(counts.values())} 张；待补 {sum(args.images_per_class - n for n in counts.values())} 张。", flush=True)
    if args.dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=bool(args.resume))
    if dataset.exists() and not args.resume:
        raise RuntimeError(f"拒绝复用已有图片目录，以免生成器跳过图片：{dataset}")
    if not (run_dir / "commands.json").exists():
        write_json(run_dir / "commands.json", {"generation": generation, "generation_cwd": str(ROOT),
                                              "training": training, "training_cwd": str(work_dir)})
    write_json(run_dir / "status.json", {"stage": "generating", "generation_seed": data_seed, "uap_seed": UAP_SEED})
    ensure_images(dataset, model, data_seed, run_dir, generation_args)
    write_json(run_dir / "dataset_manifest.json", inspect_images(dataset, model, data_seed))
    work_dir.mkdir(parents=True, exist_ok=False)
    write_json(work_dir / "command.json", {"command": training, "cwd": str(work_dir), "uap_seed": UAP_SEED})
    stage = "testing_existing_uap" if reuse_uap else "training_and_testing"
    write_json(run_dir / "status.json", {"stage": stage, "generation_seed": data_seed,
                                        "uap_seed": UAP_SEED, "training_cwd": str(work_dir)})
    run_logged(training, work_dir, UAP_SEED, run_dir / "train_test.log")
    text = (run_dir / "train_test.log").read_text(encoding="utf-8")
    timestamps = list(re.finditer(r"^当前时间为：([^\r\n]+)", text, flags=re.MULTILINE))
    if not timestamps:
        raise RuntimeError(f"无法定位本组 UAP，请查看：{run_dir / 'train_test.log'}")
    stamp = timestamps[-1].group(1).strip()
    text = text[timestamps[-1].start():]
    datetime.datetime.strptime(stamp, "%Y-%m-%d %H.%M.%S")
    if reuse_uap:
        source_uap = uap
    else:
        source_uap = work_dir / "result" / "MDM" / stamp / "uap" / "jigsaw" / model / f"{model}.npy"
        if not source_uap.is_file() or not source_uap.stat().st_size:
            raise RuntimeError(f"本组没有保存有效 UAP：{source_uap}")
        shutil.copy2(source_uap, uap)
    matches = re.findall(r"在" + re.escape(model) + r"上生成的UAP对目标模型(\S+)的攻击成功率为\s*([\d.]+)%", text)
    scores = {target: float(value) for target, value in matches}
    missing = [target for target in TARGETS if target not in scores]
    if missing:
        write_json(run_dir / "partial_summary.json", {
            "surrogate": model, "seed": data_seed, "uap_seed": UAP_SEED,
            "scores_percent": scores, "missing_targets": missing,
            "synthetic_path": str(dataset), "uap_path": str(uap),
            "log": str(run_dir / "train_test.log"),
        })
        raise RuntimeError(f"缺少目标模型测试结果：{', '.join(missing)}；本组 UAP 已保留：{uap}")
    row = {"surrogate": model, "seed": data_seed, **{target: scores[target] for target in TARGETS},
           "uap_seed": UAP_SEED, "white_box": scores[model],
           "black_box_avg": round(statistics.mean(scores[t] for t in TARGETS if t != model), 4),
           "all_target_avg": round(statistics.mean(scores[t] for t in TARGETS), 4),
           "synthetic_path": str(dataset), "uap_path": str(uap)}
    write_json(run_dir / "summary.json", {**row, "source_uap": str(source_uap), "metric_unit": "percent",
               "note": "seed 是合成图片生成种子；分数来自原入口打印的两位小数，黑盒平均排除代理模型自身。"})
    rows.append(row)
    write_tables()
    write_json(run_dir / "status.json", {"stage": "complete", "generation_seed": data_seed, "uap_seed": UAP_SEED})
    print(f"本组完成：{uap}", flush=True)

try:
    if args.resume:
        # 先恢复所有已完成行，再处理未完成组；即使某组再次失败，也不丢后面已完成的行。
        for model in MODELS:
            for data_seed in DATA_SEEDS:
                summary = batch_root / model / f"data_seed_{data_seed}" / "summary.json"
                if not summary.is_file():
                    continue
                saved = json.loads(summary.read_text(encoding="utf-8"))
                if any(key not in saved for key in columns):
                    raise RuntimeError(f"已有结果缺少字段：{summary}")
                if (saved["surrogate"], saved["seed"], saved["uap_seed"]) != (model, data_seed, UAP_SEED):
                    raise RuntimeError(f"已有结果的种子或模型不一致：{summary}")
                if not Path(saved["uap_path"]).is_file() or not Path(saved["uap_path"]).stat().st_size:
                    raise RuntimeError(f"已有结果缺少有效 UAP：{summary}")
                if not Path(saved["synthetic_path"]).is_dir():
                    raise RuntimeError(f"已有结果的合成图片目录不存在：{summary}")
                rows.append({key: saved[key] for key in columns})
        if rows and not args.dry_run:
            write_tables()
    index = 0
    for model in MODELS:
        for data_seed in DATA_SEEDS:
            index += 1
            try:
                run_one(model, data_seed, index)
            except Exception as error:
                if args.dry_run:
                    raise
                record_failure(model, data_seed, error)
                print(f"\n本组失败，但批次不会停止：模型={model}，生成种子={data_seed}\n"
                      f"原因：{error}\n继续下一组。", file=sys.stderr, flush=True)
except KeyboardInterrupt:
    print(f"\n已中断。图片保留在 {image_root}；结果保留在 {batch_root}", file=sys.stderr)
    sys.exit(130)
except Exception as error:
    print(f"\n批次停止：{error}\n图片保留在 {image_root}\n结果保留在 {batch_root}", file=sys.stderr)
    sys.exit(1)
if args.dry_run:
    print("\n预览完成，未生成图片或启动训练。", flush=True)
elif failures:
    print(f"\n全部组已处理完：完成 {len(rows)} 组，失败 {len(failures)} 组。\n"
          f"失败清单：{batch_root / 'failed_groups.csv'}\n"
          f"再次续跑会跳过完成组，并重试失败组。", file=sys.stderr, flush=True)
    sys.exit(1)
else:
    write_failures()
    print(f"\n{TOTAL_RUNS} 组全部完成：{batch_root / 'results.csv'}", flush=True)
PY
