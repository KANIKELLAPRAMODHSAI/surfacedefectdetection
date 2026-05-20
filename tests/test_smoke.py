"""Smoke tests (run after training with checkpoint present)."""

import pytest

from dl_service.config import load_config
from dl_service.models.backbone import build_model, MicroFlawNet


def test_config_loads():
    cfg = load_config()
    assert "model" in cfg
    assert cfg["data"]["image_size"] == 224


def test_micro_flaw_net_forward():
    import torch

    model = MicroFlawNet(num_classes=2)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2)


def test_build_resnet():
    model = build_model("resnet18", num_classes=2, pretrained=False)
    import torch

    out = model(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 2)
