"""Train/test HPSR-UAP using only one dynamic single-block LoRA variant."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from functions import get_uap, prepare_for_model

from ...conv_lora import count_lora_parameters, register_conv_lora
from ...main_online_hpsr import evaluate_uap, resolve_device, validate_configuration
from ...online_hpsr import capture_rng_state, restore_rng_state, seed_all
from ..main_dynamic_single_block import build_parser as build_single_parser
from ..targets import STAGE_BLOCKS, all_target_names
from .trainer import DynamicSingleBlockVariantOnlyTrainer
from .variant_only_hpsr import psp_uap_dynamic_single_block_variant_only


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "results"


def build_parser():
    parser = build_single_parser()
    parser.description = __doc__
    parser.set_defaults(
        lora_variant="dynamic_single_block_variant_only",
        lora_refresh_interval=5,
        lora_inner_steps=5,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    for action in parser._actions:
        if action.dest == "lora_variant":
            action.choices = ["dynamic_single_block_variant_only"]
            action.help = "UAP loss and early stopping use only one current block"
            break
    parser.add_argument("--probe_batch_size", type=int, default=64)
    parser.add_argument("--probe_interval", type=int, default=10)
    return parser


def validate_variant_only_configuration(args) -> None:
    validate_configuration(args)
    if args.probe_batch_size <= 0 or args.probe_interval <= 0:
        raise ValueError("Probe batch size and interval must be positive")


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
        trainer = DynamicSingleBlockVariantOnlyTrainer(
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
        "Dynamic Online LoRA: variant=dynamic_single_block_variant_only, "
        "blocks_per_variant=1, "
        f"eligible_stages={dict(STAGE_BLOCKS)}, eligible_blocks=32, "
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
        f"variant=dynamic_single_block_variant_only_time={args.run_timestamp}_"
        f"seed={args.seed}_prior={args.prior}_"
        f"K={args.lora_inner_steps}_R={args.lora_refresh_interval}_"
        f"p_rate={args.p_rate}_sharpness={args.sharpness}_alpha={args.alpha}_"
        "base_weight=0_variant_weight=1_stop=variant_only"
    )
    print(f"Run output prefix: {prefix}")
    base_model, variant_model, trainer = build_models_and_trainer(args, device)
    uap = psp_uap_dynamic_single_block_variant_only(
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
    validate_variant_only_configuration(args)

    configuration = vars(args).copy()
    for key, value in configuration.items():
        if isinstance(value, Path):
            configuration[key] = str(value)
    configuration["uap_base_weight"] = 0.0
    configuration["uap_variant_weight"] = 1.0
    configuration["early_stop_model"] = "dynamic_variant_only"
    configuration["blocks_per_variant"] = 1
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
    print("Variant-only dynamic single-block LoRA-HPSR finished.")


if __name__ == "__main__":
    main()
