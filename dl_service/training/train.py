"""
Training loop with validation, early stopping, and checkpointing.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from dl_service.config import load_config
from dl_service.datasets.defect_dataset import (
    SurfaceDefectDataset,
    default_transform,
    train_transform,
)
from dl_service.models.backbone import build_model
from dl_service.training.losses import build_loss
from dl_service.training.metrics import (
    accuracy,
    accuracy_from_confusion,
    balanced_accuracy_from_confusion,
    confusion_counts,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split_indices(
    dataset: SurfaceDefectDataset,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Keep both classes in train and val — critical for tiny datasets."""
    by_label: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_label.setdefault(label, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    g = torch.Generator().manual_seed(seed)

    for label in sorted(by_label):
        indices = by_label[label]
        n_val = max(1, int(len(indices) * val_ratio))
        perm = torch.randperm(len(indices), generator=g).tolist()
        shuffled = [indices[i] for i in perm]
        val_idx.extend(shuffled[:n_val])
        train_idx.extend(shuffled[n_val:])

    return train_idx, val_idx


def _class_weights(dataset: SurfaceDefectDataset, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float)
    for _, label in dataset.samples:
        counts[label] += 1
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights.to(device)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item()
        total_acc += accuracy(logits, targets)
        cm += confusion_counts(logits, targets, num_classes)
        n_batches += 1

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_accuracy": accuracy_from_confusion(cm),
        "val_balanced_accuracy": balanced_accuracy_from_confusion(cm),
        "confusion_matrix": cm,
    }


def train(
    config_path: str | None = None,
    data_dir: str | None = None,
) -> Path:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    root = Path(cfg["_root"])
    raw_dir = Path(data_dir) if data_dir else root / cfg["data"]["raw_dir"]
    checkpoint_dir = root / cfg["model"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Prefer CPU when CUDA driver is mismatched (common on older NVIDIA drivers)
    force_cpu = cfg["training"].get("force_cpu", False)
    if force_cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    class_names = cfg["data"]["class_names"]
    num_classes = len(class_names)
    image_size = cfg["data"]["image_size"]

    dataset = SurfaceDefectDataset(
        raw_dir,
        class_names,
        transform=default_transform(image_size),
    )
    print(f"Training samples: {len(dataset)} ({dict((n, sum(1 for _, l in dataset.samples if l == i)) for i, n in enumerate(class_names))})")

    train_idx, val_idx = stratified_split_indices(
        dataset,
        cfg["training"]["val_split"],
        cfg["project"]["seed"],
    )
    train_base = SurfaceDefectDataset(
        raw_dir,
        class_names,
        transform=train_transform(image_size),
    )
    val_base = SurfaceDefectDataset(
        raw_dir,
        class_names,
        transform=default_transform(image_size),
    )
    train_ds = Subset(train_base, train_idx)
    val_ds = Subset(val_base, val_idx)
    print(f"Split: train={len(train_ds)} val={len(val_ds)}")

    train_labels = [train_base.samples[i][1] for i in train_idx]
    label_counts = torch.bincount(torch.tensor(train_labels), minlength=num_classes).float()
    sample_weights = [1.0 / label_counts[label] for label in train_labels]
    train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        sampler=train_sampler,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        architecture=cfg["model"]["architecture"],
        num_classes=num_classes,
        dropout=cfg["model"]["dropout"],
    ).to(device)

    class_weights = _class_weights(dataset, num_classes, device)
    criterion = build_loss(
        use_focal=cfg["training"]["use_focal_loss"],
        gamma=cfg["training"]["focal_gamma"],
        class_weights=class_weights,
        num_classes=num_classes,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"]
    )

    best_acc = 0.0
    best_bal_acc = 0.0
    patience_counter = 0
    patience = cfg["training"]["early_stopping_patience"]
    target_acc = cfg["training"]["target_accuracy"]
    best_path = checkpoint_dir / "best.pt"

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        n_batches = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_acc += accuracy(logits, targets)
            n_batches += 1

        scheduler.step()
        metrics = validate(model, val_loader, criterion, device, num_classes)
        val_acc = metrics["val_accuracy"]
        val_bal = metrics["val_balanced_accuracy"]
        cm = metrics["confusion_matrix"]
        good_rec = cm[0, 0].item() / max(cm[0].sum().item(), 1)
        def_rec = cm[1, 1].item() / max(cm[1].sum().item(), 1)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss / n_batches:.4f} train_acc={train_acc / n_batches:.4f} | "
            f"val_loss={metrics['val_loss']:.4f} val_acc={val_acc:.4f} val_bal_acc={val_bal:.4f} | "
            f"recall(good)={good_rec:.2f} recall(defective)={def_rec:.2f}\n"
            f"val_confusion [rows=true, cols=pred]:\n{cm.numpy()}"
        )

        if val_bal > best_bal_acc:
            best_bal_acc = val_bal
            best_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": cfg["model"]["architecture"],
                    "class_names": class_names,
                    "val_accuracy": val_acc,
                    "val_balanced_accuracy": val_bal,
                    "epoch": epoch,
                },
                best_path,
            )
            print(f"  -> Saved checkpoint (val_acc={val_acc:.4f}, val_bal_acc={val_bal:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if val_acc >= target_acc:
            print(f"Target accuracy {target_acc:.0%} reached.")
            break

    print(f"Best validation accuracy: {best_acc:.4f} | balanced: {best_bal_acc:.4f}")
    return best_path


if __name__ == "__main__":
    train()
