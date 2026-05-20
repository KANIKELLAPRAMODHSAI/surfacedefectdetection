"""PyTorch dataset for good/defective surface images."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def default_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def train_transform(image_size: int = 224) -> transforms.Compose:
    """Light augmentations — heavy aug hides micro-defects on small synthetic sets."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class SurfaceDefectDataset(Dataset):
    """
    Expects directory layout:
        root/good/*.jpg
        root/defective/*.jpg
    Class index follows `class_names` order in config.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    # Skip reference/demo files — not for training
    EXCLUDE_PREFIXES = ("REFERENCE_",)

    def __init__(
        self,
        root: str | Path,
        class_names: list[str],
        transform: transforms.Compose | None = None,
        exclude_prefixes: tuple[str, ...] | None = None,
    ):
        self.root = Path(root)
        self.class_names = class_names
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.transform = transform or default_transform()
        prefixes = exclude_prefixes if exclude_prefixes is not None else self.EXCLUDE_PREFIXES
        self.samples: list[tuple[Path, int]] = []
        for name in class_names:
            folder = self.root / name
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in self.EXTENSIONS:
                    continue
                if any(path.name.startswith(p) for p in prefixes):
                    continue
                self.samples.append((path, self.class_to_idx[name]))
        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {self.root}/{{{','.join(class_names)}}}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label
