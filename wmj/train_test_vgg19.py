#!/usr/bin/env python3
"""按 README 示例训练 VGG19 UAP，再加载本次 UAP 执行独立测试。

使用已经激活的实验环境运行：python train_test_vgg19.py
仅替换 README 示例中的源模型和本机数据/UAP 路径；其余参数保持示例设置。
"""

import argparse
import datetime
from pathlib import Path
import shlex
import subprocess
import sys


def train_and_get_uap(command, root, surrogate="vgg19"):
    """从当前训练进程的时间标识定位产物，拒绝使用已有 UAP。"""
    previous_uaps = set((root / "result" / "MDM").glob(
        f"*/uap/jigsaw/{surrogate}/{surrogate}.npy"
    ))
    uap_path = None
    print("训练命令：", shlex.join(command), flush=True)
    with subprocess.Popen(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("当前时间为："):
                timestamp = line.split("：", 1)[1].strip()
                datetime.datetime.strptime(timestamp, "%Y-%m-%d %H.%M.%S")
                uap_path = (
                    root / "result" / "MDM" / timestamp
                    / "uap" / "jigsaw" / surrogate / f"{surrogate}.npy"
                )
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    if uap_path is None:
        raise RuntimeError("没有读取到本次训练的时间标识，停止测试。")
    if uap_path in previous_uaps:
        raise RuntimeError(f"本次输出路径与已有 UAP 重合，停止测试：{uap_path}")
    if not uap_path.is_file() or uap_path.stat().st_size == 0:
        raise RuntimeError(f"本次训练没有保存有效的 UAP 文件，停止测试：{uap_path}")
    return uap_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parent
    synthetic_data = root / "artifitial_imgs1" / "focus_logit(max)" / "vgg19"
    validation_data = root.parent / "data" / "Imagenet" / "val"
    test_data = root / "dataset" / "Nips2017" / "images"
    for path in (synthetic_data, validation_data, test_data):
        if not path.is_dir():
            raise FileNotFoundError(f"数据目录不存在：{path}")

    # README 的 Train AE-UAP 命令，仅补充本机的数据路径。
    train_command = [
        sys.executable, "-u", "Aux_Ensemble_UAP_attack.py",
        "--surrogate_model", "vgg19",
        "--target_model", "alexnet,vgg16,vgg19,resnet152,googlenet",
        "--train_dataset_name", "jigsaw",
        "--batch_size", "100",
        "--num_workers", "0",
        "--aux_train_dataset_path", str(synthetic_data),
        "--val_dataset_path", str(validation_data),
        "--test_dataset_path", str(test_data),
    ]
    uap_path = train_and_get_uap(train_command, root)
    print(f"\n独立测试将加载本次训练生成的 UAP：{uap_path}", flush=True)

    # README 的 Evaluate transferability 示例：源模型改为 VGG19，
    # UAP 改为本次产物；保留示例的四个目标模型和 batch_size=10。
    test_command = [
        sys.executable, "-u", "Transferable test.py",
        "--attack_name", "AE-UAP",
        "--surrogate_model", "vgg19",
        "--uap_path", str(uap_path),
        "--test_dataset_name", "NIPS2017",
        "--test_dataset_path", str(test_data),
        "--target_model", "alexnet,vgg16,vgg19,resnet152",
        "--batch_size", "10",
        "--num_workers", "0",
    ]
    print("测试命令：", shlex.join(test_command), flush=True)
    subprocess.run(test_command, cwd=root, check=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"训练/测试未完成：{error}", file=sys.stderr)
        sys.exit(1)
