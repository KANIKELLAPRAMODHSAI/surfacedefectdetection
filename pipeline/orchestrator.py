"""
Pipeline orchestrator: OpenCV pre-processing then PyTorch inference.

Single entry point for the microservice and hardware integration layer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dl_service.config import load_config
from dl_service.inference.predictor import DefectPredictor
from pipeline.augmentations import AugmentationConfig, preprocess_frame


class SurfaceInspectionPipeline:
    def __init__(
        self,
        config_path: str | None = None,
        checkpoint_path: str | Path | None = None,
    ):
        self.cfg = load_config(config_path)
        pp = self.cfg["preprocessing"]
        self.aug_cfg = AugmentationConfig(
            adaptive_block_size=pp["adaptive_block_size"],
            adaptive_c=pp["adaptive_c"],
            morph_kernel=pp["morph_kernel"],
            morph_iterations=pp["morph_iterations"],
            rotation_range=tuple(pp["rotation_range"]),
            scale_range=tuple(pp["scale_range"]),
            perspective_jitter=pp["perspective_jitter"],
            output_size=(self.cfg["data"]["image_size"], self.cfg["data"]["image_size"]),
        )
        self.predictor = DefectPredictor(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            device=self.cfg["inference"].get("device"),
        )

    def inspect(self, bgr: np.ndarray, *, apply_preprocess: bool = True) -> dict[str, Any]:
        """
        Run full inspection on a BGR frame from camera / PLC trigger.

        Returns JSON-serializable result for sorting automation APIs.
        """
        if apply_preprocess:
            processed, mask = preprocess_frame(bgr, self.aug_cfg)
        else:
            processed = bgr
            mask = None

        result = self.predictor.predict_from_array(processed)
        result["pipeline"] = {
            "preprocessing_applied": apply_preprocess,
            "architecture": self.cfg["model"]["architecture"],
        }
        if mask is not None:
            result["pipeline"]["defect_pixel_ratio"] = round(
                float((mask > 0).sum()) / mask.size, 6
            )
        return result

    def inspect_file(self, path: str | Path) -> dict[str, Any]:
        import cv2

        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Could not read: {path}")
        return self.inspect(bgr)
