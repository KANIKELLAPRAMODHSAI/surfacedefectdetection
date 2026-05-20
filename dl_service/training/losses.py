"""Loss functions for imbalanced defect detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal loss down-weights easy negatives — critical when defects are rare
    (<5% of line throughput) but must not be missed.
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


def build_loss(
    use_focal: bool,
    gamma: float,
    class_weights: torch.Tensor | None,
    num_classes: int,
) -> nn.Module:
    if use_focal:
        return FocalLoss(gamma=gamma, alpha=class_weights)
    return nn.CrossEntropyLoss(weight=class_weights)
