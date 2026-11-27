#!/usr/bin/env python3
"""先测试五个现成 UAP，再为 ViT-B、DeiT-B 生成合成图片、训练 UAP 并测试。

所有 UAP 均测试相同的十个目标模型。训练 batch_size=100，测试
batch_size=10，num_workers=0，其余算法参数保持原脚本默认值。
合成图片使用原脚本默认的 1000 类、每类 10 张，保存在 artifitial_imgs1。
"""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from train_test_vgg19 import train_and_get_uap


SURROGATES = ("alexnet", "vgg16", "vgg19", "resnet152", "googlenet")
TRANSFORMER_SURROGATES = ("vit_base_patch16_224", "deit_base_patch16_224")
TARGETS = (
    "alexnet", "vgg16", "vgg19", "resnet101", "resnet152",
    "googlenet", "densenet121", "inception-v3",
    "vit_base_patch16_224", "deit_base_patch16_224",
)


def build_command(root, surrogate, uap_path=None):
    if uap_path is None:
        uap_path = root / "UAP Files" / "AE-UAP" / f"{surrogate}.npy"
    return [
        sys.executable, "-u", str(root / "Transferable test.py"),
        "--attack_name", "AE-UAP",
        "--surrogate_model", surrogate,
        "--uap_path", str(uap_path),
        "--test_dataset_name", "NIPS2017",
        "--test_dataset_path", str(root / "dataset" / "Nips2017" / "images"),
        "--target_model", ",".join(TARGETS),
        "--batch_size", "10",
        "--num_workers", "0",
    ]


def build_synthesis_command(root, surrogate):
    # 不传随机种子等原生成脚本未提供的参数；生成规模沿用其默认值。
    return [
        sys.executable, "-u", str(root / "Create_data" / "main.py"),
        "--surrogate_model", surrogate,
        "--save_path", str(root / "artifitial_imgs1"),
    ]


def build_training_command(root, surrogate):
    return [
        sys.executable, "-u", str(root / "Aux_Ensemble_UAP_attack.py"),
        "--surrogate_model", surrogate,
        "--target_model", ",".join(TARGETS),
        "--train_dataset_name", "jigsaw",
        "--batch_size", "100",
        "--num_workers", "0",
        "--aux_train_dataset_path", str(
            root / "artifitial_imgs1" / "focus_logit(max)" / surrogate
        ),
        "--val_dataset_path", str(root.parent / "data" / "Imagenet" / "val"),
        "--test_dataset_path", str(root / "dataset" / "Nips2017" / "images"),
    ]


def validate_synthetic_data(root, surrogate):
    dataset = root / "artifitial_imgs1" / "focus_logit(max)" / surrogate
    incomplete = []
    for label in range(1000):
        class_dir = dataset / str(label)
        count = sum(
            path.is_file() and path.suffix.lower() == ".png"
            for path in class_dir.iterdir()
        ) if class_dir.is_dir() else 0
        if count < 10:
            incomplete.append(f"{label}: {count}/10")
    if incomplete:
        raise RuntimeError(
            f"{surrogate} 合成数据有 {len(incomplete)} 个类别未满 10 张，"
            "停止该模型的训练；重新执行可继续补齐。示例："
            + ", ".join(incomplete[:10])
        )


def train_and_test_transformer(root, surrogate, dry_run=False):
    synthesis_command = build_synthesis_command(root, surrogate)
    print(f"\n[{surrogate}] 生成合成图片：", shlex.join(synthesis_command), flush=True)
    if not dry_run:
        # 原生成脚本会自动跳过已达到每类 10 张的类别。
        subprocess.run(synthesis_command, cwd=root, check=True)
        validate_synthetic_data(root, surrogate)

    train_command = build_training_command(root, surrogate)
    if dry_run:
        print("训练命令：", shlex.join(train_command), flush=True)
        uap_path = (
            root / "result" / "MDM" / "<本次训练时间>"
            / "uap" / "jigsaw" / surrogate / f"{surrogate}.npy"
        )
    else:
        # 根据当前训练进程的时间标识定位文件，绝不选择旧 UAP。
        uap_path = train_and_get_uap(train_command, root, surrogate=surrogate)
    test_command = build_command(root, surrogate, uap_path=uap_path)
    print(f"[{surrogate}] 独立测试加载：{uap_path}", flush=True)
    print("测试命令：", shlex.join(test_command), flush=True)
    if not dry_run:
        subprocess.run(test_command, cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只显示全部阶段的命令，不执行")
    parser.add_argument(
        "--skip-pretrained-tests", action="store_true",
        help="跳过前五个现成 UAP 的测试，直接开始 ViT-B、DeiT-B 流程",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent

    pretrained = () if args.skip_pretrained_tests else SURROGATES
    required_files = [
        root / "Transferable test.py",
        root / "Create_data" / "main.py",
        root / "Aux_Ensemble_UAP_attack.py",
    ] + [
        root / "UAP Files" / "AE-UAP" / f"{name}.npy" for name in pretrained
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"所需文件不存在：{path}")
    dataset = root / "dataset" / "Nips2017" / "images"
    if not dataset.is_dir():
        raise FileNotFoundError(f"测试数据目录不存在：{dataset}")
    validation_data = root.parent / "data" / "Imagenet" / "val"
    if not validation_data.is_dir():
        raise FileNotFoundError(f"UAP 训练验证数据目录不存在：{validation_data}")

    failed = []
    for index, surrogate in enumerate(pretrained, start=1):
        command = build_command(root, surrogate)
        print(f"\n[{index}/{len(pretrained)}] 源模型：{surrogate}；目标模型：{len(TARGETS)} 个", flush=True)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            failed.append(f"{surrogate}：现成 UAP 测试")
            print(
                f"{surrogate} 评测未完成（退出码 {result.returncode}），继续下一个 UAP。",
                file=sys.stderr, flush=True,
            )

    for surrogate in TRANSFORMER_SURROGATES:
        try:
            train_and_test_transformer(root, surrogate, dry_run=args.dry_run)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failed.append(f"{surrogate}：{error}")
            print(
                f"{surrogate} 流程未完成：{error}。继续下一个模型。",
                file=sys.stderr, flush=True,
            )

    if failed:
        print("以下任务未完成：\n" + "\n".join(failed), file=sys.stderr)
        return 1
    if not args.dry_run:
        print(f"\n全部任务完成，测试结果目录：{root / 'result' / 'transferable_test' / 'AE-UAP'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        print(f"无法完成评测：{error}", file=sys.stderr)
        sys.exit(1)
