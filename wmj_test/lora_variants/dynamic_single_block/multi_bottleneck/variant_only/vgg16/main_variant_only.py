"""Train/test VGG16 HPSR-UAP using one LoRA convolution per VGG block."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from functions import get_uap, prepare_for_model, validate_arguments

from .....conv_lora import count_lora_parameters, register_conv_lora
from .....main_online_hpsr import evaluate_uap, resolve_device
from .....online_hpsr import capture_rng_state, restore_rng_state, seed_all
from ...main_multi_bottleneck import build_parser as build_multi_parser
from ..variant_only_hpsr import psp_uap_dynamic_multi_bottleneck_variant_only
from .targets import VGG16_BLOCK_CONVS, all_target_names
from .trainer import DynamicVGG16BlockTrainer


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR.parent / "results"


def build_parser():
    parser = build_multi_parser()
    parser.description = __doc__
    parser.set_defaults(
        surrogate_model="vgg16",
        lora_variant="dynamic_vgg16_one_conv_per_block_variant_only",
        lora_refresh_interval=5,
        lora_inner_steps=5,
        # Original HPSR settings for VGG16 from PSP_HPSR_ALL.sh.
        p_rate=1.0,
        temper=5,
        neighbor_step=0.01,
        alpha=0.5,
        sharpness=4,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    for action in parser._actions:
        if action.dest == "lora_variant":
            action.choices = ["dynamic_vgg16_one_conv_per_block_variant_only"]
            action.help = "one fresh convolution from each of five VGG16 blocks"
            break
    return parser


def validate_vgg16_configuration(args) -> None:
    validate_arguments(args.surrogate_model)
    if args.surrogate_model != "vgg16":
        raise ValueError("This entry point supports VGG16 only")
    if args.prior != "hybrid":
        raise ValueError("VGG16 variant-only LoRA-HPSR supports hybrid prior only")
    for name in (
        "batch_size",
        "patience_interval",
        "num_copies",
        "max_iter",
        "lora_rank",
        "lora_refresh_interval",
        "lora_inner_steps",
        "lora_batch_size",
        "probe_batch_size",
        "probe_interval",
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


def build_models_and_trainer(args, device):
    seed_all(args.seed)
    base_model = prepare_for_model(args, args.surrogate_model, device, initialize=True)
    base_model.eval().requires_grad_(False)

    hpsr_rng_state = capture_rng_state()
    seed_all(args.seed)
    try:
        variant_model = copy.deepcopy(base_model)
        target_names = all_target_names(variant_model)
        register_conv_lora(
            variant_model,
            target_names,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
        )
        variant_model.to(device).eval().requires_grad_(False)
        trainer = DynamicVGG16BlockTrainer(
            base_model=base_model,
            variant_model=variant_model,
            all_target_names=target_names,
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
            probe_batch_size=args.probe_batch_size,
            probe_interval=args.probe_interval,
        )
    finally:
        restore_rng_state(hpsr_rng_state)

    print("Synthetic train dataset:", json.dumps(trainer.dataset_summary, ensure_ascii=False))
    print("Synthetic fixed probe:", json.dumps(trainer.probe_summary, ensure_ascii=False))
    print(
        "Dynamic Online LoRA: "
        "variant=dynamic_vgg16_one_conv_per_block_variant_only, "
        "convs_per_variant=5 (one per VGG block), "
        f"eligible_blocks={dict(VGG16_BLOCK_CONVS)}, "
        f"registered_targets={len(target_names)}, "
        f"registered_parameters={count_lora_parameters(variant_model):,}, "
        f"rank={args.lora_rank}, lora_alpha={args.lora_alpha}, "
        f"K={args.lora_inner_steps}, R={args.lora_refresh_interval}, "
        f"probe_batch={args.probe_batch_size}, probe_interval={args.probe_interval}"
    )
    return base_model, variant_model, trainer


def train_uap(args, device) -> tuple[torch.Tensor, str]:
    args.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.output_dir / (
        f"HPSR_OnlineLoRA_model={args.surrogate_model}_"
        "variant=dynamic_vgg16_one_conv_per_block_variant_only_"
        f"time={args.run_timestamp}_seed={args.seed}_prior={args.prior}_"
        f"K={args.lora_inner_steps}_R={args.lora_refresh_interval}_"
        f"p_rate={args.p_rate}_sharpness={args.sharpness}_alpha={args.alpha}_"
        "base_weight=0_variant_weight=1_stop=variant_only"
    )
    print(f"Run output prefix: {prefix}")
    base_model, variant_model, trainer = build_models_and_trainer(args, device)
    uap = psp_uap_dynamic_multi_bottleneck_variant_only(
        base_model, variant_model, trainer, args, device
    )
    np.save(prefix, uap.detach().cpu().numpy())
    uap_path = str(prefix) + ".npy"
    print(f"Saved UAP: {uap_path}")

    del trainer, variant_model, base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return uap, uap_path


def main() -> None:
    args = build_parser().parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.synthetic_data_root = args.synthetic_data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.uap_path is not None:
        args.uap_path = args.uap_path.expanduser().resolve()
    validate_vgg16_configuration(args)

    configuration = vars(args).copy()
    for key, value in configuration.items():
        if isinstance(value, Path):
            configuration[key] = str(value)
    configuration["uap_base_weight"] = 0.0
    configuration["uap_variant_weight"] = 1.0
    configuration["early_stop_model"] = "dynamic_variant_only"
    configuration["vgg16_selection"] = "one_convolution_per_block"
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
    print("VGG16 variant-only dynamic LoRA-HPSR finished.")


if __name__ == "__main__":
    main()

