import argparse
import csv
import datetime
import json
import os
import random
import warnings

import numpy as np
import torch

from core import get_fooling_rate
from dataset.dataset_loader import datasets_paths, get_data_loader
from functions import load_uap, select_cuda_device
from model.aux_model.VariableForwardModel import VariableForwardAuxModel
from model.model_loader.loader import prepare_for_model
from utils.args import check_args


warnings.filterwarnings(
    "ignore",
    message="The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.",
)
warnings.filterwarnings(
    "ignore",
    message="Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future.",
)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_result_dir(attack_name, surrogate_model):
    now_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    result_dir = os.path.join("result", "transferable_test", attack_name, surrogate_model, now_time)
    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show_details", default=False, type=str2bool, help="显示进度条")
    parser.add_argument("--save_result", default=True, type=str2bool, help="是否保存评测结果")
    parser.add_argument("--surrogate_model", default="vgg19", help="替代模型")
    parser.add_argument(
        "--target_model",
        default=(
            "alexnet,vgg16,vgg19,resnet50,resnet101,resnet152,googlenet,densenet121,inception-v3,"
            "vit_base_patch16_224,vit_base_patch32_224,vit_large_patch16_224,vit_large_patch32_224,"
            "deit_base_patch16_224,deit_base_distilled_patch16_224,swin_base_patch4_window7_224,"
            "pit_b_224,visformer_small,adv_inception_v3,ens3_adv_inception_v3,ens4_adv_inception_v3,"
            "ens_adv_inception_resnet_v2"
        ),
        help="目标模型，逗号分隔",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="测试批量")
    parser.add_argument("--uap_path", default=None, help="UAP 路径")
    parser.add_argument("--seed", type=int, default=255, help="随机种子")
    parser.add_argument("--epsilon", default=10 / 255, help="UAP 的无穷范数限制")
    parser.add_argument("--test_dataset_name", default="NIPS2017", type=str, help="测试数据集名称")
    parser.add_argument("--test_dataset_path", default=None, type=str, help="测试数据集路径，可选覆盖自动配置")
    parser.add_argument("--inputs_size", default=224, type=int, help="测试图像尺寸")
    parser.add_argument("--num_workers", type=int, default=16, help="数据读取线程数")
    parser.add_argument("--attack_name", default="AE-UAP", help="UAP Files 下的方法目录名")

    args = parser.parse_args()
    args.load_datasets = datasets_paths
    args = check_args(args)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    available_device = select_cuda_device(1000)
    device = available_device if available_device else "cpu"

    now_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S").replace(":", ".")
    args.now_time = now_time

    print(f"当前时间为：{now_time}")
    print(f"当前设备为：{device}")
    print(f"当前数据集路径为：{args.test_dataset_path}")
    print("")

    set_seed(args.seed)

    if not args.uap_path:
        args.uap_path = os.path.join("UAP Files", args.attack_name, f"{args.surrogate_model}.npy")
    if not os.path.exists(args.uap_path):
        raise FileNotFoundError(f"UAP 文件不存在：{args.uap_path}")

    print(f"正在加载 UAP: {args.uap_path}")
    uap = load_uap(args.uap_path, device)
    uap = torch.clamp(uap, -args.epsilon, args.epsilon)
    print(f"UAP 最大值 {uap.max()}，最小值 {uap.min()}，平均值 {uap.mean()}")

    print("正在加载测试集...")
    test_dataloader = get_data_loader(
        args.test_dataset_path,
        dataset_name=args.test_dataset_name,
        size=args.inputs_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        analyze=True,
    )
    args.test_dataloader = test_dataloader

    if not isinstance(args.target_model, list):
        args.target_model = [args.target_model]

    transfering_fooling_rate = []
    rows = []
    for target_model_name in args.target_model:
        print(f"正在评测目标模型：{target_model_name}")
        target_model = prepare_for_model(args, target_model_name, device, pretrained=True)
        target_model = VariableForwardAuxModel(target_model, target_model_name, truncate_layer_rate=1, device=device)
        black_fooling_rate = get_fooling_rate(
            target_model,
            uap,
            test_dataloader,
            device,
            show=args.show_details,
        )
        transfering_fooling_rate.append(black_fooling_rate)
        rows.append(
            {
                "attack_name": args.attack_name,
                "surrogate_model": args.surrogate_model,
                "target_model": target_model_name,
                "fooling_rate": round(black_fooling_rate * 100, 2),
                "is_white_box": target_model_name == args.surrogate_model,
            }
        )
        print(f"UAP 对目标模型 {target_model_name} 的攻击成功率为 {black_fooling_rate * 100:.2f}%")

    transfering_fooling_rate_avg = sum(transfering_fooling_rate) / len(transfering_fooling_rate)
    print(f"黑盒/总体平均攻击成功率为 {transfering_fooling_rate_avg * 100:.2f}%")

    if args.save_result:
        result_dir = build_result_dir(args.attack_name, args.surrogate_model)
        summary = {
            "attack_name": args.attack_name,
            "surrogate_model": args.surrogate_model,
            "uap_path": args.uap_path,
            "dataset_name": args.test_dataset_name,
            "dataset_path": args.test_dataset_path,
            "epsilon": args.epsilon,
            "white_box": next((row["fooling_rate"] for row in rows if row["is_white_box"]), None),
            "black_box_avg": round(
                sum(row["fooling_rate"] for row in rows if not row["is_white_box"])
                / max(1, sum(1 for row in rows if not row["is_white_box"])),
                2,
            ),
            "all_target_avg": round(transfering_fooling_rate_avg * 100, 2),
            "per_target": rows,
        }
        with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)
        with open(os.path.join(result_dir, "per_target.csv"), "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["attack_name", "surrogate_model", "target_model", "fooling_rate", "is_white_box"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"结果已保存到 {result_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
