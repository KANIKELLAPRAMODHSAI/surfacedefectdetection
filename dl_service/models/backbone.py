"""
CNN backbones for surface defect classification.

MicroFlawNet: lightweight depthwise-separable stack tuned for micro-flaws
(scratches, pits) on high-resolution crops.

ResNet18: transfer-learning baseline for stronger feature extraction when
compute budget allows.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


class DepthwiseSeparableConv(nn.Module):
    """MobileNet-style block: fewer params, fast inference on edge devices."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.pw(self.dw(x))))
        return x


class MicroFlawNet(nn.Module):
    """
    Custom lightweight backbone for micro-surface anomalies.

    Shallow wide receptive field at early layers preserves fine scratch detail;
    deeper separable blocks aggregate context without heavy FLOPs.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        channels = [32, 64, 128, 256]
        blocks = []
        for i in range(1, len(channels)):
            blocks.append(DepthwiseSeparableConv(channels[i - 1], channels[i], stride=2))
            blocks.append(DepthwiseSeparableConv(channels[i], channels[i]))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x)
        return self.head(x)


def build_model(
    architecture: str = "micro_flaw_net",
    num_classes: int = 2,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    arch = architecture.lower().replace("-", "_")
    if arch in ("micro_flaw_net", "microflawnet"):
        return MicroFlawNet(num_classes=num_classes, dropout=dropout)
    if arch == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        return model
    raise ValueError(f"Unknown architecture: {architecture}")
