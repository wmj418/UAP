"""Numeric-label loader and class-balanced split for AE-UAP synthetic images."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SyntheticClassDataset(Dataset):
    """Read numeric class directories without ImageFolder's lexicographic labels."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        transform: Callable | None = None,
        val_fraction: float = 0.2,
        split_seed: int = 126,
        bootstrap: bool = False,
        bootstrap_seed: int = 0,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1")

        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.transform = transform
        if not self.root.is_dir():
            raise FileNotFoundError(f"Synthetic dataset directory does not exist: {self.root}")

        class_dirs = sorted(
            (path for path in self.root.iterdir() if path.is_dir() and path.name.isdigit()),
            key=lambda path: int(path.name),
        )
        if not class_dirs:
            raise ValueError(f"No numeric class directories found under {self.root}")

        samples: list[tuple[Path, int]] = []
        class_counts: dict[int, int] = {}
        for class_dir in class_dirs:
            class_id = int(class_dir.name)
            paths = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if len(paths) < 2:
                raise ValueError(
                    f"Class {class_id} has {len(paths)} image(s); at least 2 are required"
                )

            rng = random.Random(split_seed * 1009 + class_id)
            rng.shuffle(paths)
            val_count = max(1, int(round(len(paths) * val_fraction)))
            val_count = min(val_count, len(paths) - 1)
            selected = paths[val_count:] if split == "train" else paths[:val_count]

            if split == "train" and bootstrap:
                bootstrap_rng = random.Random(bootstrap_seed * 1000003 + class_id)
                selected = [bootstrap_rng.choice(selected) for _ in range(len(selected))]

            class_counts[class_id] = len(selected)
            samples.extend((path, class_id) for path in selected)

        self.samples = samples
        self.class_counts = class_counts
        self.class_ids = sorted(class_counts)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, numeric_label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, numeric_label

    def summary(self) -> dict[str, int | str]:
        return {
            "root": str(self.root),
            "split": self.split,
            "num_classes": len(self.class_ids),
            "num_images": len(self.samples),
            "min_images_per_class": min(self.class_counts.values()),
            "max_images_per_class": max(self.class_counts.values()),
        }
