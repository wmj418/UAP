#!/usr/bin/env python3
"""Run HPSR on a base ResNet-152 and two frozen ConvLoRA variants."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from functions import get_data_loader, get_uap, validate_arguments
from lora_hpsr_diagnostics import JsonlLogger, summarize_lora_updates
from lora_variants.adapter_io import load_lora_adapter
from PSP_UAP_HPSR_LoRA import get_fooling_rate, psp_uap


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Imagenet" / "val"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "lora_hpsr"


def parse_float_list(value: str) -> list[float]:
    try:
        return [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated floats") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--surrogate_model", default="resnet152")
    parser.add_argument("--lora_layer12_path", type=Path, required=True)
    parser.add_argument("--lora_layer3_path", type=Path, required=True)
    parser.add_argument(
        "--model_ensemble_weights",
        type=parse_float_list,
        default=None,
        help="Optional base,layer12,layer3 weights; default is equal weighting",
    )
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience_interval", type=int, default=5)
    parser.add_argument("--val_dataset_name", default="imagenet", choices=["imagenet"])
    parser.add_argument("--p_active", action="store_true")
    parser.add_argument("--p_rate", type=float, default=0.65)
    parser.add_argument("--semantic_prior", action="store_true")
    parser.add_argument("--input_transform", action="store_true")
    parser.add_argument("--angle", type=float, default=6)
    parser.add_argument("--scale_t_low", type=float, default=0.8)
    parser.add_argument("--scale_t_high", type=float, default=4)
    parser.add_argument("--shuffle_block", type=int, default=2)
    parser.add_argument("--temper", type=float, default=3)
    parser.add_argument("--num_copies", type=int, default=10)
    parser.add_argument("--re_weight", action="store_true")
    parser.add_argument("--additional_cnn", action="store_true")
    parser.add_argument("--seed", type=int, default=126)
    parser.add_argument("--epsilon", type=float, default=10 / 255)
    parser.add_argument("--delta_size", type=int, default=224)
    parser.add_argument("--uap_lr", type=float, default=0.1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prior", default="hybrid", choices=["hybrid"])
    parser.add_argument("--prior_batch", type=int, default=1)
    parser.add_argument("--std", type=int, default=10)
    parser.add_argument("--fre", type=int, default=1)
    parser.add_argument("--uap_path", type=Path, default=None)
    parser.add_argument("--gauss_weight", type=float, default=1)
    parser.add_argument("--softmax_temp", type=float, default=1)
    parser.add_argument("--gauss_t0", type=int, default=400)
    parser.add_argument("--gauss_gamma", type=int, default=10)
    parser.add_argument("--jigsaw_t0", type=int, default=600)
    parser.add_argument("--jigsaw_gamma", type=int, default=1)
    parser.add_argument("--jigsaw_end_iter", type=int, default=4200)
    parser.add_argument("--stage", default="First")
    parser.add_argument("--neighbor_step", type=float, default=0.005)
    parser.add_argument(
        "--alpha",
        type=float,
        default=1,
        help="HPSR sharpness coefficient; unrelated to LoRA alpha",
    )
    parser.add_argument("--sharpness", type=float, default=4)
    parser.add_argument("--max_iter", type=int, default=10000)
    parser.add_argument("--checkpoint_interval", type=int, default=200)
    parser.add_argument(
        "--diagnostic_interval",
        type=int,
        default=20,
        help="Write gradient/UAP diagnostics every N iterations",
    )
    parser.add_argument("--diagnostic_samples", type=int, default=64)
    parser.add_argument("--diagnostic_batch_size", type=int, default=8)
    parser.add_argument(
        "--disable_diagnostics",
        action="store_true",
        help="Disable structured diagnostics and per-variant interim FR",
    )
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warning] CUDA is unavailable; falling back from {requested} to CPU")
        return torch.device("cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_convs(model: nn.Module) -> int:
    return sum(isinstance(module, nn.Conv2d) for module in model.modules())


def load_model_ensemble(args, device):
    if args.surrogate_model != "resnet152":
        raise ValueError("This first LoRA-HPSR implementation supports resnet152 only")

    # Do not use functions.prepare_for_model here: that legacy helper constructs
    # the same pretrained network twice per call. Three large ResNet-152 models
    # are already required, so load each member exactly once.
    base_model = models.resnet152(pretrained=True).to(device)
    layer12_model = models.resnet152(pretrained=True).to(device)
    layer3_model = models.resnet152(pretrained=True).to(device)

    layer12_checkpoint = load_lora_adapter(
        layer12_model,
        args.lora_layer12_path,
        map_location="cpu",
    )
    layer3_checkpoint = load_lora_adapter(
        layer3_model,
        args.lora_layer3_path,
        map_location="cpu",
    )
    if layer12_checkpoint["variant"] != "layer12":
        raise ValueError("--lora_layer12_path is not a layer12 adapter")
    if layer3_checkpoint["variant"] != "layer3_early":
        raise ValueError("--lora_layer3_path is not a layer3_early adapter")

    args.lora_update_summaries = {
        "lora_layer12": summarize_lora_updates(
            layer12_model, layer12_checkpoint["target_modules"]
        ),
        "lora_layer3_early": summarize_lora_updates(
            layer3_model, layer3_checkpoint["target_modules"]
        ),
    }

    ensemble = [base_model, layer12_model, layer3_model]
    for name, model in zip(("base", "lora_layer12", "lora_layer3_early"), ensemble):
        model.to(device).eval().requires_grad_(False)
        conv_count = count_convs(model)
        if conv_count != 155:
            raise RuntimeError(f"{name} exposes {conv_count} Conv2d modules; expected 155")
        print(f"loaded {name}: Conv2d count={conv_count}")
    args.ensemble_model_names = ["base", "lora_layer12", "lora_layer3_early"]
    return ensemble


def get_target_models(additional_cnn: bool):
    if additional_cnn:
        return [
            models.resnet50,
            models.densenet121,
            models.mobilenet_v3_large,
            models.inception_v3,
            models.efficientnet_b2,
            models.regnet_y_8gf,
        ]
    return [models.alexnet, models.vgg16, models.vgg19, models.resnet152, models.googlenet]


def resize_uap_for_target(uap: torch.Tensor, target_name: str) -> torch.Tensor:
    if "inception" in target_name:
        return uap if uap.shape[-1] == 299 else F.interpolate(uap, (299, 299))
    if "efficientnet_b2" in target_name:
        return uap if uap.shape[-1] == 260 else F.interpolate(uap, (260, 260))
    if uap.shape[-1] == 299:
        return uap[..., 37:261, 37:261]
    if uap.shape[-1] == 260:
        return uap[..., 18:242, 18:242]
    return uap


def main() -> None:
    args = build_parser().parse_args()
    if args.max_iter <= 0:
        raise ValueError("--max_iter must be positive")
    if args.diagnostic_interval <= 0:
        raise ValueError("--diagnostic_interval must be positive")
    if args.diagnostic_samples <= 0 or args.diagnostic_batch_size <= 0:
        raise ValueError("diagnostic sample and batch sizes must be positive")
    validate_arguments(args.surrogate_model)
    args.data_path = str(args.data_path.expanduser().resolve())
    args.output_dir = str(args.output_dir.expanduser().resolve())
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = resolve_device(args.device)

    model_ensemble = load_model_ensemble(args, device)
    output_prefix = os.path.join(
        args.output_dir,
        f"HPSR_LoRA_{args.surrogate_model}_seed={args.seed}_prior={args.prior}_"
        f"p_rate={args.p_rate}_sharpness={args.sharpness}_alpha={args.alpha}",
    )

    if args.uap_path is None:
        uap = psp_uap(model_ensemble, args, device, prior=args.prior)
        np.save(output_prefix, uap.detach().cpu().numpy())
        uap_path = output_prefix + ".npy"
        print(f"saved UAP: {uap_path}")
    else:
        uap_path = str(args.uap_path.expanduser().resolve())
        uap = get_uap(uap_path, device)
        output_prefix = os.path.splitext(uap_path)[0]

    final_fooling_rates = {}
    with open(output_prefix + ".txt", "a", encoding="utf-8") as log_file:
        for target_constructor in get_target_models(args.additional_cnn):
            target_name = target_constructor.__name__
            loader = get_data_loader(
                args.val_dataset_name,
                args.data_path,
                surrogate_model=target_name,
                batch_size=args.batch_size,
                shuffle=True,
                analyze=True,
            )
            noise = resize_uap_for_target(uap, target_name)
            target_model = target_constructor(pretrained=True).to(device).eval()
            final_fooling_rate = get_fooling_rate(
                target_model,
                torch.clamp(noise, -args.epsilon, args.epsilon),
                loader,
                device,
            )
            final_fooling_rates[target_name] = float(final_fooling_rate)
            message = (
                f"the FR of LoRA-HPSR UAP ({args.surrogate_model}) on "
                f"({target_name}) is {final_fooling_rate:.6f}"
            )
            print(message)
            log_file.write(message + "\n")
            del target_model

    if not args.disable_diagnostics:
        diagnostic_path = os.path.join(
            args.output_dir,
            "diagnostics",
            f"resnet152_lora_hpsr_seed={args.seed}.jsonl",
        )
        final_logger = JsonlLogger(diagnostic_path, mode="a")
        final_logger.write(
            "final_transfer_fooling_rate",
            seed=args.seed,
            uap_path=uap_path,
            rates=final_fooling_rates,
            mean=float(sum(final_fooling_rates.values()) / len(final_fooling_rates)),
            additional_cnn=bool(args.additional_cnn),
        )
        final_logger.close()


if __name__ == "__main__":
    main()
