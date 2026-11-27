"""Run original-HPSR-aligned UAP training on a dynamic LoRA variant model."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from functions import get_uap, prepare_for_model, save as save_uap_image

from .....main_online_hpsr import evaluate_uap, resolve_device
from .....online_hpsr import seed_all
from ...main_multi_bottleneck import validate_multi_configuration
from ..main_variant_only import build_parser as build_variant_parser
from .lora_variant import build_lora_variant
from .model_layer_strategies import (
    RESNET152_MODEL_NAME,
    validate_non_resnet_configuration,
)
from .PSP_UAP_HPSR import psp_uap


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "results"


def build_parser():
    """Reuse existing HPSR+LoRA arguments and add aligned-run metadata."""

    parser = build_variant_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--run_timestamp",
        default=None,
        help=(
            "Optional YYYYMMDD_HHMMSS shared by the run directory and result "
            "filenames; generated automatically when omitted"
        ),
    )
    return parser


def validate_run_timestamp(run_timestamp: str | None) -> None:
    """Reject malformed user-provided timestamps before creating any files."""

    if run_timestamp is None:
        return
    try:
        parsed = datetime.strptime(run_timestamp, "%Y%m%d_%H%M%S")
    except ValueError as error:
        raise ValueError(
            "--run_timestamp must use YYYYMMDD_HHMMSS, for example "
            "20261126_120000"
        ) from error
    if parsed.strftime("%Y%m%d_%H%M%S") != run_timestamp:
        raise ValueError(
            "--run_timestamp must use exactly YYYYMMDD_HHMMSS, for example "
            "20261126_120000"
        )


def validate_aligned_configuration(args) -> None:
    """Keep ResNet-152 validation unchanged; validate new models separately."""

    if args.surrogate_model == RESNET152_MODEL_NAME:
        validate_multi_configuration(args)
    else:
        validate_non_resnet_configuration(args)
    validate_run_timestamp(args.run_timestamp)


def train_uap(args, device: torch.device) -> tuple[torch.Tensor, str]:
    if args.run_timestamp is None:
        args.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.output_dir / (
        f"HPSR_ALIGNED_OnlineLoRA_model={args.surrogate_model}_"
        f"time={args.run_timestamp}_seed={args.seed}_prior={args.prior}_"
        f"K={args.lora_inner_steps}_R={args.lora_refresh_interval}_"
        f"p_rate={args.p_rate}_sharpness={args.sharpness}_alpha={args.alpha}_"
        "base_weight=0_variant_weight=1"
    )
    print(f"Run output prefix: {prefix}")

    # Same location in the workflow as main_HPSR.py's surrogate construction.
    seed_all(args.seed)
    base_model = prepare_for_model(
        args,
        args.surrogate_model,
        device,
        initialize=True,
    )
    base_model.eval().requires_grad_(False)
#得到lora变体模型
    # [LoRA ADDITION] Replace the HPSR surrogate with its dynamic LoRA copy.
    lora_controller = build_lora_variant(base_model, args, device)
    model = lora_controller.model

    # Same call shape as original main_HPSR.py, plus the isolated controller.
    uap = psp_uap(
        model,
        args,
        device,
        prior=args.prior,
        lora_controller=lora_controller,
    )
    np.save(prefix, uap.detach().cpu().numpy())
    uap_path = str(prefix) + ".npy"
    print(f"Saved UAP: {uap_path}")

    visualization_path = prefix.with_name(
        prefix.name + "_uap_visualization.png"
    )
    # Reuse original HPSR's min-max visualization and plt.imsave behavior.
    save_uap_image(
        uap,
        output_dir=str(visualization_path.parent),
        filename=visualization_path.name,
    )
    return uap, uap_path


def main() -> None:
    args = build_parser().parse_args()
    args.surrogate_model = args.surrogate_model.lower()
    args.data_path = args.data_path.expanduser().resolve()
    args.synthetic_data_root = args.synthetic_data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.uap_path is not None:
        args.uap_path = args.uap_path.expanduser().resolve()
    validate_aligned_configuration(args)

    configuration = vars(args).copy()
    for key, value in configuration.items():
        if isinstance(value, Path):
            configuration[key] = str(value)
    configuration["implementation"] = "original_hpsr_aligned"
    configuration["uap_model"] = "dynamic_lora_variant_only"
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
    print("Original-HPSR-aligned dynamic LoRA experiment finished.")


if __name__ == "__main__":
    main()

