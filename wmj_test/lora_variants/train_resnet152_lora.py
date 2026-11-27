#!/usr/bin/env python3
"""Train one ResNet-152 ConvLoRA variant using CE on AE-UAP images."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lora_variants.adapter_io import save_lora_adapter
    from lora_variants.conv_lora import count_lora_parameters, get_lora_parameters, register_conv_lora
    from lora_variants.synthetic_dataset import SyntheticClassDataset
    from lora_variants.targets import SUPPORTED_VARIANTS, validate_resnet152_targets
else:
    from .adapter_io import save_lora_adapter
    from .conv_lora import count_lora_parameters, get_lora_parameters, register_conv_lora
    from .synthetic_dataset import SyntheticClassDataset
    from .targets import SUPPORTED_VARIANTS, validate_resnet152_targets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "wmj" / "artifitial_imgs1" / "focus_logit(max)" / "resnet152"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "checkpoints"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=SUPPORTED_VARIANTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=126)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="Only for offline code tests")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_resnet152(pretrained: bool = True) -> nn.Module:
    if not pretrained:
        try:
            return models.resnet152(weights=None)
        except TypeError:
            return models.resnet152(pretrained=False)
    try:
        return models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
    except (AttributeError, TypeError):
        return models.resnet152(pretrained=True)


def build_transforms():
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
    return train_transform, val_transform


def build_loaders(args: argparse.Namespace, device: torch.device):
    train_transform, val_transform = build_transforms()
    train_dataset = SyntheticClassDataset(
        args.data_root,
        split="train",
        transform=train_transform,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        bootstrap=args.bootstrap,
        bootstrap_seed=args.train_seed,
    )
    val_dataset = SyntheticClassDataset(
        args.data_root,
        split="val",
        transform=val_transform,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
    )
    generator = torch.Generator().manual_seed(args.train_seed)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warning] CUDA is unavailable; falling back from {requested} to CPU")
        return torch.device("cpu")
    return torch.device(requested)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    amp_enabled: bool,
) -> tuple[float, float]:
    # Keep BatchNorm frozen. LoRA parameters still receive gradients in eval mode.
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0#判断是训练
    training = optimizer is not None

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):#选择精度，fp32,16
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()#放大 loss，计算放大后的 A、B 梯度。
                scaler.step(optimizer)#用adamw更新优化器，恢复梯度尺度、检查 Inf/NaN，然后通过 AdamW 更新 A、B。
                scaler.update()

            batch_size = labels.size(0)
            total_loss += loss.detach().item() * batch_size
            total_correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    set_seed(args.train_seed)
    device = resolve_device(args.device)

    train_dataset, val_dataset, train_loader, val_loader = build_loaders(args, device)
    print("train dataset:", json.dumps(train_dataset.summary(), ensure_ascii=False))
    print("validation dataset:", json.dumps(val_dataset.summary(), ensure_ascii=False))

    model = load_resnet152(pretrained=not args.no_pretrained)
    model.requires_grad_(False)#冻结源模型
    target_names = validate_resnet152_targets(model, args.variant)#取得指定 variant 的所有卷积层名称
    register_conv_lora(model, target_names, rank=args.rank, alpha=args.lora_alpha)#对目标卷积层注册lora，w1=w0+BA
    lora_parameters = get_lora_parameters(model)#搜集所有lora参数，给优化器生成参数列表
    for parameter in lora_parameters:
        parameter.requires_grad_(True)
    model.to(device)
    model.eval()

    trainable_count = count_lora_parameters(model)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"variant={args.variant} targets={len(target_names)}")
    print(
        f"LoRA parameters={trainable_count:,} "
        f"({100.0 * trainable_count / total_count:.4f}% of model parameters)"
    )

    optimizer = torch.optim.AdamW(
        lora_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    history: list[dict[str, float | int]] = []
    best_val_accuracy = -1.0
    checkpoint_name = (
        f"resnet152_{args.variant}_r{args.rank}_a{args.lora_alpha:g}_seed{args.train_seed}.pt"
    )
    checkpoint_path = args.output_dir / checkpoint_name

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler,
            amp_enabled,
        )
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            scaler=scaler,
            amp_enabled=amp_enabled,
        )
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(metrics)
        print(
            f"epoch {epoch:02d}/{args.epochs}: "
            f"train loss={train_loss:.5f} acc={100 * train_accuracy:.2f}% | "
            f"val loss={val_loss:.5f} acc={100 * val_accuracy:.2f}%"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            save_lora_adapter(
                checkpoint_path,
                model,
                architecture="resnet152",
                variant=args.variant,
                target_names=target_names,
                rank=args.rank,
                lora_alpha=args.lora_alpha,
                metadata={
                    "loss": "cross_entropy",
                    "best_epoch": epoch,
                    "best_val_accuracy": val_accuracy,
                    "train_seed": args.train_seed,
                    "split_seed": args.split_seed,
                    "val_fraction": args.val_fraction,
                    "bootstrap": args.bootstrap,
                    "data_root": str(args.data_root.expanduser().resolve()),
                    "history": history,
                },
            )
            print(f"saved best adapter: {checkpoint_path.resolve()}")

    print(f"finished; best validation accuracy={100 * best_val_accuracy:.2f}%")


if __name__ == "__main__":
    main()
