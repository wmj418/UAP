"""Convert an existing full AE-UAP wrapper checkpoint to a static model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.aux_model.static_export import export_static_aux_model


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = (
    ROOT
    / "result"
    / "aux_models"
    / "resnet152_jigsaw"
    / "resnet152_feature_skip_classifier_layer39_aux0_1.pth"
)
DEFAULT_OUTPUT = (
    ROOT
    / "result"
    / "static_aux_models"
    / "resnet152_feature_skip_classifier_layer39_aux0_1_static.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--validation-trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=126)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.is_file():
        raise FileNotFoundError(args.source)

    device = torch.device(args.device)
    print(f"正在加载动态辅助模型：{args.source}", flush=True)
    dynamic_model = torch.load(
        args.source,
        map_location=device,
        weights_only=False,
    )
    dynamic_model = dynamic_model.to(device).eval()
    dynamic_model.requires_grad_(False)

    print("正在构建静态模型并验证输出一致性……", flush=True)
    report = export_static_aux_model(
        dynamic_model,
        args.output,
        source_description=str(args.source.resolve()),
        validation_trials=args.validation_trials,
        validation_batch_size=1,
        validation_seed=args.seed,
    )
    print(f"静态辅助模型：{args.output}", flush=True)
    print(f"验证报告：{args.output.with_suffix('.validation.json')}", flush=True)
    print(
        "验证结果："
        f"max_abs={report['overall_max_abs_error']:.8g}, "
        f"min_cosine={report['minimum_cosine_similarity']:.8g}, "
        f"top1={report['top1_agreement']:.2%}",
        flush=True,
    )


if __name__ == "__main__":
    main()

