"""Run the original HPSR pipeline with a static AE-UAP layer-39 surrogate."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import models

from functions import get_data_loader, get_uap, validate_arguments
from loss import get_fooling_rate
import PSP_UAP_HPSR as original_hpsr

from .static_aux_loader import load_static_aux_for_hpsr
from ..static_diagnostics import (
    add_static_diagnostic_arguments,
    run_static_diagnostics,
    validate_static_diagnostic_arguments,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = Path(
    "/mnt/experiment_data/tanzhi/PSP_UAP/wmj/result/static_aux_models/"
    "resnet152_jigsaw_retrain/2026-11-20 02.01.50/"
    "resnet152_feature_skip_classifier_layer39_aux0_static.pth"
)
DEFAULT_DATA_PATH = Path(
    "/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val"
)
DEFAULT_OUTPUT_DIR = THIS_DIR / "results"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--static_checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--surrogate_model", default="resnet152")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--patience_interval", type=int, default=5)
    parser.add_argument("--val_dataset_name", default="imagenet", choices=["imagenet"])
    parser.add_argument("--p_active", action="store_true")
    parser.add_argument(
        "--p_rate",
        type=float,
        default=0.65,
        help="Reference full-ResNet152 HPSR rate; mapped to the same layer count",
    )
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
    parser.add_argument("--dry_run", action="store_true")
    add_static_diagnostic_arguments(parser)
    return parser


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warning] CUDA unavailable; using CPU instead of {requested}")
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


def get_fooling_rate_with_internal_normalizer(
    model: torch.nn.Module,
    delta: torch.Tensor,
    data_loader,
    device: torch.device,
) -> float:
    """Fooling rate for a surrogate that normalizes inside its forward pass."""
    flipped = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for images, _ in tqdm(
            data_loader,
            desc="Calculating Static-AE Fooling Rate",
        ):
            images = images.to(device)
            clean_predictions = model(images).argmax(dim=1)
            adversarial_images = torch.add(delta, images).clamp(0, 1)
            adversarial_predictions = model(adversarial_images).argmax(dim=1)
            total += images.size(0)
            flipped += clean_predictions.ne(adversarial_predictions).sum().item()
    if total == 0:
        raise ValueError("Cannot compute fooling rate on an empty data loader")
    return flipped / total


def evaluate_uap(args, device: torch.device, uap: torch.Tensor, result_prefix: Path) -> None:
    log_path = result_prefix.with_suffix(".txt")
    with log_path.open("a", encoding="utf-8") as log_file:
        for factory in target_model_factories(args.additional_cnn):
            target_name = factory.__name__
            loader = get_data_loader(
                args.val_dataset_name,
                str(args.data_path),
                surrogate_model=target_name,
                batch_size=args.batch_size,
                shuffle=True,
                analyze=True,
            )
            noise = resize_uap_for_target(uap, target_name)
            target_model = factory(pretrained=True).to(device).eval()
            fooling_rate = get_fooling_rate(
                target_model,
                torch.clamp(noise, -args.epsilon, args.epsilon),
                loader,
                device,
            )
            print(
                f"the FR of Static-AE HPSR UAP (layer39) on "
                f"({target_name}) is {100 * fooling_rate:.2f}%"
            )
            log_file.write(f"{target_name}: {fooling_rate}\n")
            del target_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"Evaluation log: {log_path}")


def validate_configuration(args) -> None:
    validate_arguments(args.surrogate_model)
    if args.surrogate_model != "resnet152":
        raise ValueError("Static AE-HPSR currently supports resnet152 only")
    if not args.data_path.is_dir():
        raise FileNotFoundError(f"ImageNet validation path not found: {args.data_path}")
    if not args.static_checkpoint.is_file():
        raise FileNotFoundError(
            f"Static auxiliary checkpoint not found: {args.static_checkpoint}"
        )
    validate_static_diagnostic_arguments(args)


def main() -> None:
    args = build_parser().parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.static_checkpoint = args.static_checkpoint.expanduser().resolve()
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
        print("Dry run passed; no model was loaded and no result was written.")
        return

    # Match the original main_HPSR.py random setup.
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reference_p_rate = args.p_rate
    static_model, layer_budget = load_static_aux_for_hpsr(
        args.static_checkpoint,
        device,
        reference_p_rate,
    )
    args.reference_p_rate = reference_p_rate
    args.p_rate = layer_budget.effective_static_rate
    print(
        "HPSR layer budget: "
        f"reference_total={layer_budget.reference_total}, "
        f"reference_p_rate={layer_budget.reference_rate}, "
        f"reference_selected={layer_budget.selected_layers}, "
        f"static_total={layer_budget.static_total}, "
        f"effective_static_p_rate={layer_budget.effective_static_rate:.12f}, "
        f"actual_selected={int(layer_budget.static_total * args.p_rate)}"
    )
    print(
        "Static auxiliary internal normalizer: enabled "
        "(ImageNet mean/std from checkpoint)"
    )
    print(
        "Early stopping: raw [0,1] ImageNet tensors -> internal normalizer; "
        "no external normalization"
    )

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_prefix = args.output_dir / (
        f"HPSR_StaticAE_model=resnet152_layer=39_time={run_timestamp}_"
        f"seed={args.seed}_prior={args.prior}_reference_p_rate={reference_p_rate}_"
        f"selected_layers={layer_budget.selected_layers}_"
        f"sharpness={args.sharpness}_alpha={args.alpha}"
    )
    print(f"Run output prefix: {result_prefix}")

    if args.uap_path is None:
        # psp_uap resolves get_fooling_rate from the PSP_UAP_HPSR module at
        # runtime.  Temporarily replace only that early-stopping evaluator so
        # the static surrogate does not receive external + internal
        # normalization.  The original function is restored before final
        # evaluation of ordinary torchvision target models.
        original_early_stop = original_hpsr.get_fooling_rate
        original_hpsr.get_fooling_rate = get_fooling_rate_with_internal_normalizer
        try:
            uap = original_hpsr.psp_uap(
                static_model,
                args,
                device,
                prior=args.prior,
            )
        finally:
            original_hpsr.get_fooling_rate = original_early_stop
        np.save(result_prefix, uap.detach().cpu().numpy())
        print(f"Saved UAP: {result_prefix}.npy")
    else:
        uap = get_uap(str(args.uap_path), device)
        result_prefix = args.uap_path.with_suffix("")

    run_static_diagnostics(
        static_model,
        torch.clamp(uap, -args.epsilon, args.epsilon),
        args,
        device,
        variant_name="static_ae",
        variant_has_internal_normalizer=True,
        base_p_rate=reference_p_rate,
        variant_p_rate=args.p_rate,
    )

    del static_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.diagnostics_only:
        print("Diagnostics-only run finished; target-model evaluation was skipped.")
        return
    evaluate_uap(args, device, uap, result_prefix)
    print("Static AE-UAP auxiliary + original HPSR finished.")


if __name__ == "__main__":
    main()
