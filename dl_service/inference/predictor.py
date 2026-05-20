"""
Low-latency inference wrapper with optional eval-mode optimizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from dl_service.config import load_config
from dl_service.datasets.defect_dataset import default_transform
from dl_service.models.backbone import build_model


class DefectPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        config_path: str | None = None,
        device: str | None = None,
    ):
        self.cfg = load_config(config_path)
        root = Path(self.cfg["_root"])
        ckpt_path = Path(checkpoint_path or root / self.cfg["model"]["default_checkpoint"])

        if device == "auto" or device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.class_names: list[str] = self.cfg["data"]["class_names"]
        self.defective_idx = self.class_names.index("defective")
        self.threshold = self.cfg["inference"]["confidence_threshold"]
        self.image_size = self.cfg["data"]["image_size"]
        self.transform = default_transform(self.image_size)

        self.model = self._load_model(ckpt_path)
        self.model.eval()
        if self.device.type == "cuda":
            self.model = self.model.to(self.device)
            # cudnn benchmark helps fixed-size manufacturing crops
            torch.backends.cudnn.benchmark = True

    def _load_model(self, ckpt_path: Path) -> nn.Module:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. Train with scripts/train_model.py first."
            )
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = checkpoint.get("architecture", self.cfg["model"]["architecture"])
        self.class_names = checkpoint.get("class_names", self.class_names)
        self.defective_idx = self.class_names.index("defective")

        model = build_model(
            architecture=arch,
            num_classes=len(self.class_names),
            dropout=self.cfg["model"]["dropout"],
            pretrained=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model

    @torch.inference_mode()
    def predict_from_array(self, bgr: np.ndarray) -> dict[str, Any]:
        """Run inference on OpenCV BGR uint8 array."""
        rgb = bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        tensor = self.transform(pil).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        defective_prob = float(probs[self.defective_idx].item())
        defect_detected = defective_prob >= self.threshold
        confidence = defective_prob if defect_detected else float(1.0 - defective_prob)

        return {
            "defect_detected": defect_detected,
            "confidence": round(confidence, 4),
            "probabilities": {
                name: round(float(probs[i].item()), 4)
                for i, name in enumerate(self.class_names)
            },
            "predicted_class": self.class_names[int(probs.argmax().item())],
        }

    @torch.inference_mode()
    def predict_from_path(self, image_path: str | Path) -> dict[str, Any]:
        import cv2

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.predict_from_array(bgr)
