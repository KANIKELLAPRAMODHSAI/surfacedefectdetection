"""Validation metrics."""

from __future__ import annotations

import torch


@torch.no_grad()
def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


@torch.no_grad()
def confusion_counts(
    logits: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> torch.Tensor:
    preds = logits.argmax(dim=1)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(targets.view(-1), preds.view(-1)):
        cm[t.long(), p.long()] += 1
    return cm


def accuracy_from_confusion(cm: torch.Tensor) -> float:
    """Overall fraction correct (matches confusion matrix)."""
    total = cm.sum().item()
    if total == 0:
        return 0.0
    return cm.diag().sum().item() / total


def balanced_accuracy_from_confusion(cm: torch.Tensor) -> float:
    """Average per-class recall — better for small imbalanced sets."""
    recalls = []
    for i in range(cm.size(0)):
        row_sum = cm[i].sum().item()
        if row_sum == 0:
            continue
        recalls.append(cm[i, i].item() / row_sum)
    return sum(recalls) / len(recalls) if recalls else 0.0
