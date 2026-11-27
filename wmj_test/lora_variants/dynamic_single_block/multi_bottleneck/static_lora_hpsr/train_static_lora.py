"""Train fixed LoRA layers on clean synthetic images and export a static model."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms

from ....adapter_io import save_lora_adapter
from ....conv_lora import (
    count_lora_parameters,
    get_lora_parameters,
    get_named_lora_modules,
    register_conv_lora,
)
from ....synthetic_dataset import SyntheticClassDataset
from ...targets import all_target_names
from .model_io import merge_conv_lora_, relative_lora_updates, save_static_checkpoint, torch_load


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_DATA_ROOT = (
    PROJECT_ROOT / "wmj" / "artifitial_imgs1" / "focus_logit(max)" / "resnet152"
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--adapter_output", type=Path, default=THIS_DIR / "checkpoints" / "adapter.pt")
    parser.add_argument("--static_output", type=Path, default=THIS_DIR / "checkpoints" / "static_model.pth")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--split_seed", type=int, default=126)
    parser.add_argument("--train_seed", type=int, default=126)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true", help="Only for offline smoke tests")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warning] CUDA unavailable; using CPU instead of {requested}")
        return torch.device("cpu")
    return torch.device(requested)


def load_resnet152(pretrained: bool) -> nn.Module:
    if not pretrained:
        return models.resnet152(weights=None)
    try:
        return models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
    except (AttributeError, TypeError):
        return models.resnet152(pretrained=True)


def build_loaders(args: argparse.Namespace, device: torch.device):
    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    train_dataset = SyntheticClassDataset(
        args.data_root,
        split="train",
        transform=train_transform,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
    )
    val_dataset = SyntheticClassDataset(
        args.data_root,
        split="val",
        transform=val_transform,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
    )
    common = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.train_seed),
        **common,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **common,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def run_epoch(
    teacher: nn.Module,
    student: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    amp_enabled: bool,
    progress_label: str,
) -> dict[str, float]:
    teacher.eval()
    student.eval()  # BatchNorm statistics remain frozen.
    training = optimizer is not None
    totals = {
        "loss": 0.0,
        "agreement": 0.0,
        "teacher_folder_accuracy": 0.0,
        "student_folder_accuracy": 0.0,
        "logit_cosine": 0.0,
        "kl_teacher_to_student": 0.0,
    }
    count = 0

    context = torch.enable_grad if training else torch.no_grad
    with context():
        total_batches = len(loader)
        for batch_index, (images, folder_labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            folder_labels = folder_labels.to(device, non_blocking=True)
            with torch.no_grad():#  # Teacher 生成伪标签
                teacher_logits = teacher(images)
                pseudo_labels = teacher_logits.argmax(dim=1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                student_logits = student(images)## Student 前向传播
                loss = F.cross_entropy(student_logits, pseudo_labels)
            if training:# 反向传播和更新 LoRA
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch = images.size(0)
            student_predictions = student_logits.detach().argmax(dim=1)
            teacher_predictions = pseudo_labels
            teacher_detached = teacher_logits.detach().float()
            student_detached = student_logits.detach().float()
            totals["loss"] += float(loss.detach().item()) * batch
            totals["agreement"] += student_predictions.eq(teacher_predictions).sum().item()
            totals["teacher_folder_accuracy"] += teacher_predictions.eq(folder_labels).sum().item()
            totals["student_folder_accuracy"] += student_predictions.eq(folder_labels).sum().item()
            totals["logit_cosine"] += float(
                F.cosine_similarity(student_detached, teacher_detached, dim=1).sum().item()
            )
            per_item_kl = F.kl_div(
                F.log_softmax(student_detached, dim=1),
                F.softmax(teacher_detached, dim=1),
                reduction="none",
            ).sum(dim=1)
            totals["kl_teacher_to_student"] += float(per_item_kl.sum().item())
            count += batch
            if batch_index == 1 or batch_index % 25 == 0 or batch_index == total_batches:
                print(
                    f"[{progress_label}] batch={batch_index}/{total_batches} "
                    f"running_ce={totals['loss'] / count:.6f} "
                    f"running_teacher_agreement={100 * totals['agreement'] / count:.2f}%",
                    flush=True,
                )
    if count == 0:
        raise ValueError("Empty synthetic data loader")
    return {key: value / count for key, value in totals.items()}


def restore_adapter_(model: nn.Module, adapter_path: Path, target_names: list[str]) -> dict:
    payload = torch_load(adapter_path, "cpu")
    if list(payload["target_modules"]) != target_names:
        raise ValueError("Best adapter target list does not match the static target list")
    modules = get_named_lora_modules(model, target_names)
    with torch.no_grad():
        for name, module in modules.items():
            module.lora_A.copy_(payload["adapter_state"][name]["lora_A"].to(module.lora_A))
            module.lora_B.copy_(payload["adapter_state"][name]["lora_B"].to(module.lora_B))
    return payload


def main() -> None:
    args = build_parser().parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.adapter_output = args.adapter_output.expanduser().resolve()
    args.static_output = args.static_output.expanduser().resolve()
    if args.epochs <= 0 or args.batch_size <= 0 or args.rank <= 0:
        raise ValueError("epochs, batch_size, and rank must be positive")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Synthetic data directory not found: {args.data_root}")

    print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2))
    if args.dry_run:
        print("Dry run passed; no model was loaded and no checkpoint was written.")
        return

    seed_everything(args.train_seed)
    device = resolve_device(args.device)
    train_dataset, val_dataset, train_loader, val_loader = build_loaders(args, device)
    print("Synthetic train dataset:", json.dumps(train_dataset.summary(), ensure_ascii=False))
    print("Synthetic validation dataset:", json.dumps(val_dataset.summary(), ensure_ascii=False))

    teacher = load_resnet152(pretrained=not args.no_pretrained)
    student = copy.deepcopy(teacher)
    teacher.requires_grad_(False)
    student.requires_grad_(False)
    target_names = all_target_names(student)
    registered = register_conv_lora(student, target_names, rank=args.rank, alpha=args.lora_alpha)
    if registered != target_names or len(target_names) != 96:
        raise RuntimeError(f"Expected 96 fixed LoRA convolution targets, got {len(registered)}")
    lora_parameters = get_lora_parameters(student)
    for parameter in lora_parameters:
        parameter.requires_grad_(True)
    teacher = teacher.to(device).eval()
    student = student.to(device).eval()
    print(
        f"Fixed targets: layer1=0..2, layer2=0..7, layer3=0..20; "
        f"convolutions={len(target_names)}, LoRA parameters={count_lora_parameters(student):,}"
    )
#创建 AdamW 优化器。
    optimizer = torch.optim.AdamW(lora_parameters, lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    history: list[dict] = []
    best_agreement = -1.0
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            teacher,
            student,
            train_loader,
            device,
            optimizer,
            scaler,
            amp_enabled,
            progress_label=f"train epoch {epoch}/{args.epochs}",
        )
        val_metrics = run_epoch(
            teacher,
            student,
            val_loader,
            device,
            None,
            scaler,
            amp_enabled,
            progress_label=f"validation epoch {epoch}/{args.epochs}",
        )
        record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        history.append(record)
        print(
            f"[epoch {epoch:02d}/{args.epochs}] "
            f"train_ce={train_metrics['loss']:.6f} "
            f"train_teacher_agreement={100 * train_metrics['agreement']:.2f}% | "
            f"val_ce={val_metrics['loss']:.6f} "
            f"val_teacher_agreement={100 * val_metrics['agreement']:.2f}% "
            f"val_prediction_difference={100 * (1 - val_metrics['agreement']):.2f}% "
            f"val_logit_cos={val_metrics['logit_cosine']:.6f} "
            f"val_kl={val_metrics['kl_teacher_to_student']:.6f} "
            f"teacher_folder_acc={100 * val_metrics['teacher_folder_accuracy']:.2f}% "
            f"student_folder_acc={100 * val_metrics['student_folder_accuracy']:.2f}%"
        )
        improved = (
            val_metrics["agreement"] > best_agreement
            or (
                val_metrics["agreement"] == best_agreement
                and val_metrics["loss"] < best_loss
            )
        )
        if improved:
            best_agreement = val_metrics["agreement"]
            best_loss = val_metrics["loss"]
            best_epoch = epoch
            save_lora_adapter(
                args.adapter_output,
                student,
                architecture="resnet152",
                variant="static_layer1_0_2_layer2_0_7_layer3_0_20",
                target_names=target_names,
                rank=args.rank,
                lora_alpha=args.lora_alpha,
                metadata={
                    "label_source": "clean_resnet152_argmax_pseudo_labels",
                    "loss": "cross_entropy_clean_only",
                    "normalization": "external_imagenet_mean_std",
                    "best_epoch": best_epoch,
                    "best_val_teacher_agreement": best_agreement,
                    "best_val_ce": best_loss,
                    "train_seed": args.train_seed,
                    "split_seed": args.split_seed,
                    "val_fraction": args.val_fraction,
                    "data_root": str(args.data_root),
                    "history": history,
                },
            )
            print(f"Saved best adapter: {args.adapter_output}")
#保存最好的lora模型
    best_payload = restore_adapter_(student, args.adapter_output, target_names)
    update_ratios = relative_lora_updates(student, target_names)
    print("Best adapter relative update ratios:", json.dumps(update_ratios, sort_keys=True))

    validation_images, _ = next(iter(val_loader))
    validation_images = validation_images.to(device)
    student.eval()
    with torch.no_grad():
        logits_before = student(validation_images).float()
    merge_conv_lora_(student, target_names)
    student.eval()
    with torch.no_grad():
        logits_after = student(validation_images).float()
    difference = logits_after - logits_before
    merge_validation = {
        "max_abs_logit_error": float(difference.abs().max().item()),
        "mean_abs_logit_error": float(difference.abs().mean().item()),
        "minimum_logit_cosine": float(
            F.cosine_similarity(logits_before, logits_after, dim=1).min().item()
        ),
        "top1_agreement": float(
            logits_before.argmax(dim=1).eq(logits_after.argmax(dim=1)).float().mean().item()
        ),
    }
    print("Merge validation:", json.dumps(merge_validation, sort_keys=True))
    if merge_validation["top1_agreement"] != 1.0 or merge_validation["minimum_logit_cosine"] < 0.999999:
        raise RuntimeError("Merged static model failed output-equivalence validation")

    static_path = save_static_checkpoint(
        args.static_output,
        student,
        target_names=target_names,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        metadata={
            **best_payload["metadata"],
            "relative_update_ratios": update_ratios,
            "num_target_convolutions": len(target_names),
            "internal_normalizer": False,
        },
        merge_validation=merge_validation,
    )
    print(f"Saved merged static ResNet152: {static_path}")
    print(f"Best epoch={best_epoch}, validation teacher agreement={100 * best_agreement:.2f}%")


if __name__ == "__main__":
    main()
