"""Train and evaluate HPSR-UAP with one online LoRA ResNet-152 variant."""

from __future__ import annotations

import argparse
import copy
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

from functions import get_data_loader, get_uap, prepare_for_model, validate_arguments
from loss import get_fooling_rate

from .conv_lora import count_lora_parameters, register_conv_lora
from .online_hpsr import (
    OnlineLoRATrainer,
    capture_rng_state,
    psp_uap_online,
    restore_rng_state,
    seed_all,
)
from .targets import validate_resnet152_targets


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SYNTHETIC_ROOT = (
    THIS_DIR.parent.parent
    / "wmj"
    / "artifitial_imgs1"
    / "focus_logit(max)"
    / "resnet152"
)
DEFAULT_OUTPUT_DIR = THIS_DIR / "results" / "online_hpsr"
DEFAULT_IMAGENET_PATH = THIS_DIR.parent.parent / "data" / "Imagenet" / "val"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)

    # Original HPSR arguments and defaults.
    parser.add_argument("--data_path", type=Path, default=DEFAULT_IMAGENET_PATH)
    parser.add_argument("--surrogate_model", default="resnet152")
    parser.add_argument("--target_model", default="vgg16")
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
    parser.add_argument("--temper", type=float, default=0.7)
    parser.add_argument("--num_copies", type=int, default=10)
    parser.add_argument("--re_weight", action="store_true")
    parser.add_argument("--additional_cnn", action="store_true")
    parser.add_argument("--seed", type=int, default=126)
    parser.add_argument("--epsilon", type=float, default=10 / 255)
    parser.add_argument("--delta_size", type=int, default=224)
    parser.add_argument("--uap_lr", type=float, default=0.1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--prior",
        default="hybrid",
        choices=["gauss", "jigsaw", "None", "perlin", "hybrid"],
    )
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
    parser.add_argument(
        "--stage",
        default="First",
        choices=["First", "Second", "Third", "Fourth", "Fifth"],
    )
    parser.add_argument("--neighbor_step", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=1)
    parser.add_argument("--sharpness", type=float, default=1)
    parser.add_argument("--max_iter", type=int, default=10000)
    parser.add_argument("--checkpoint_interval", type=int, default=1)

    # Online LoRA additions.
    parser.add_argument("--synthetic_data_root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    parser.add_argument(
        "--lora_variant",
        default="layer3_early",
        choices=["layer3_early"],
    )
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--lora_refresh_interval", type=int, default=10)
    parser.add_argument("--lora_inner_steps", type=int, default=3)
    parser.add_argument("--lora_batch_size", type=int, default=32)
    parser.add_argument("--lora_lr", type=float, default=5e-4)
    parser.add_argument("--lora_weight_decay", type=float, default=0.0)
    parser.add_argument("--lora_clean_weight", type=float, default=0.5)
    parser.add_argument("--lora_adversarial_weight", type=float, default=0.5)
    parser.add_argument("--synthetic_val_fraction", type=float, default=0.2)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate and print configuration without loading neural networks.",
    )
    return parser


def validate_configuration(args: argparse.Namespace) -> None:
    validate_arguments(args.surrogate_model)
    if args.surrogate_model != "resnet152":
        raise ValueError("The first online LoRA-HPSR version supports resnet152 only")
    if args.prior != "hybrid":
        raise ValueError("The first online LoRA-HPSR version supports hybrid prior only")
    for name in (
        "batch_size",
        "patience_interval",
        "num_copies",
        "max_iter",
        "lora_rank",
        "lora_refresh_interval",
        "lora_inner_steps",
        "lora_batch_size",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name} must be positive")
    if args.checkpoint_interval < 0:
        raise ValueError("--checkpoint_interval must be non-negative")
    if not args.data_path.is_dir():
        raise FileNotFoundError(f"ImageNet validation path not found: {args.data_path}")
    if args.uap_path is None and not args.synthetic_data_root.is_dir():
        raise FileNotFoundError(
            f"Synthetic data path not found: {args.synthetic_data_root}"
        )


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warning] CUDA unavailable; falling back from {requested} to CPU")
        return torch.device("cpu")
    return torch.device(requested)


def target_model_factories(additional_cnn: bool):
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


def build_models_and_trainer(args, device):
    # Match main_HPSR.py: seed first, then construct the pretrained base model.
    seed_all(args.seed)
    base_model = prepare_for_model(args, args.surrogate_model, device, initialize=True)
    base_model.eval().requires_grad_(False)

    # Constructing/registering LoRA must not advance the HPSR RNG stream.
    hpsr_rng_state = capture_rng_state()
    seed_all(args.seed)
    try:
        variant_model = copy.deepcopy(base_model)
        target_names = validate_resnet152_targets(variant_model, args.lora_variant)
        register_conv_lora(
            variant_model,
            target_names,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
        )
        variant_model.to(device).eval().requires_grad_(False)
        trainer = OnlineLoRATrainer(
            base_model=base_model,
            variant_model=variant_model,
            target_names=target_names,
            data_root=args.synthetic_data_root,
            device=device,
            seed=args.seed,
            batch_size=args.lora_batch_size,
            inner_steps=args.lora_inner_steps,
            learning_rate=args.lora_lr,
            weight_decay=args.lora_weight_decay,
            clean_weight=args.lora_clean_weight,
            adversarial_weight=args.lora_adversarial_weight,
            val_fraction=args.synthetic_val_fraction,
        )
    finally:
        restore_rng_state(hpsr_rng_state)

    print("Synthetic dataset:", json.dumps(trainer.dataset_summary, ensure_ascii=False))
    print(
        f"Online LoRA: variant={args.lora_variant}, targets={len(target_names)}, "
        f"parameters={count_lora_parameters(variant_model):,}, "
        f"rank={args.lora_rank}, alpha={args.lora_alpha}, "
        f"R={args.lora_refresh_interval}"
    )
    return base_model, variant_model, trainer


def train_uap(args, device) -> tuple[torch.Tensor, str]:
    args.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.output_dir / (
        f"HPSR_OnlineLoRA_model={args.surrogate_model}_"
        f"time={args.run_timestamp}_seed={args.seed}_"
        f"prior={args.prior}_R={args.lora_refresh_interval}_"
        f"p_rate={args.p_rate}_sharpness={args.sharpness}_alpha={args.alpha}_"
        "stop=base_and_lora"
    )
    print(f"Run output prefix: {prefix}")
    base_model, variant_model, trainer = build_models_and_trainer(args, device)
    uap = psp_uap_online(base_model, variant_model, trainer, args, device)
    np.save(prefix, uap.detach().cpu().numpy())
    uap_path = str(prefix) + ".npy"
    print(f"Saved UAP: {uap_path}")

    # Release the online variant before loading target networks for evaluation.
    del trainer, variant_model, base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return uap, uap_path


def evaluate_uap(args, device, uap: torch.Tensor, uap_path: str) -> None:
    log_path = os.path.splitext(uap_path)[0] + ".txt"
    with open(log_path, "a", encoding="utf-8") as log_file:
        for factory in target_model_factories(args.additional_cnn):
            name = factory.__name__
            loader = get_data_loader(
                args.val_dataset_name,
                str(args.data_path),
                surrogate_model=name,
                batch_size=args.batch_size,
                shuffle=True,
                analyze=True,
            )
            noise = resize_uap_for_target(uap, name)
            target_model = factory(pretrained=True).to(device).eval()
            fooling_rate = get_fooling_rate(
                target_model,
                torch.clamp(noise, -args.epsilon, args.epsilon),
                loader,
                device,
            )
            message = (
                f"the FR of Online-LoRA HPSR UAP ({args.surrogate_model}) "
                f"on ({name}) is {100 * fooling_rate:.2f}%"
            )
            print(message)
            log_file.write(f"{name}: {fooling_rate}\n")
            del target_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"Evaluation log: {log_path}")


def main() -> None:
    args = build_parser().parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.synthetic_data_root = args.synthetic_data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.uap_path is not None:
        args.uap_path = args.uap_path.expanduser().resolve()
    validate_configuration(args)

    configuration = vars(args).copy()
    for key, value in configuration.items():
        if isinstance(value, Path):
            configuration[key] = str(value)
    print(json.dumps(configuration, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        print("Dry run passed; no model was loaded and no file was written.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)

    if args.uap_path is None:
        uap, uap_path = train_uap(args, device)
    else:
        uap_path = str(args.uap_path)
        uap = get_uap(uap_path, device)
    evaluate_uap(args, device, uap, uap_path)
    print("Online LoRA-HPSR training and testing finished.")


if __name__ == "__main__":
    main()
