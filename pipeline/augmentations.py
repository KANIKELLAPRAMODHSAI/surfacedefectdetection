"""
Manufacturing-oriented augmentation pipeline (OpenCV).

Produces both augmented RGB crops for training and binary defect masks
for optional weak supervision / QC logging.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from pipeline.morphology import apply_morphology, enhance_defect_channels
from pipeline.thresholding import combined_defect_mask, to_grayscale
from pipeline.transforms import perspective_warp, random_rotation, random_scale


@dataclass
class AugmentationConfig:
    adaptive_block_size: int = 31
    adaptive_c: int = 5
    morph_kernel: int = 3
    morph_iterations: int = 2
    rotation_range: tuple[float, float] = (-15.0, 15.0)
    scale_range: tuple[float, float] = (0.85, 1.15)
    perspective_jitter: float = 0.02
    output_size: tuple[int, int] = (224, 224)


def preprocess_frame(bgr: np.ndarray, cfg: AugmentationConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Full deterministic pre-processing for inference:
    grayscale enhance -> threshold -> morphology -> 3-channel tensor-ready BGR.
    """
    gray = to_grayscale(bgr)
    enhanced = enhance_defect_channels(gray, cfg.morph_kernel)
    mask = combined_defect_mask(enhanced, cfg.adaptive_block_size, cfg.adaptive_c)
    mask = apply_morphology(mask, cfg.morph_kernel, cfg.morph_iterations)

    # Fuse enhanced structure into RGB for CNN (keeps color if present)
    if len(bgr.shape) == 3:
        fused = bgr.copy()
        fused[:, :, 1] = cv2.addWeighted(fused[:, :, 1], 0.6, enhanced, 0.4, 0)
    else:
        fused = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    fused = cv2.resize(fused, cfg.output_size, interpolation=cv2.INTER_AREA)
    return fused, mask


def augment_sample(
    bgr: np.ndarray,
    cfg: AugmentationConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stochastic augmentation for training set expansion."""
    rng = random.Random(seed)
    angle = rng.uniform(*cfg.rotation_range)
    scale = rng.uniform(*cfg.scale_range)

    aug = random_rotation(bgr, angle)
    aug = random_scale(aug, scale)
    aug = perspective_warp(aug, cfg.perspective_jitter, seed=rng.randint(0, 2**31 - 1))
    return preprocess_frame(aug, cfg)


def batch_augment_directory(
    input_dir: Path,
    output_dir: Path,
    cfg: AugmentationConfig,
    variants_per_image: int = 3,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() not in extensions:
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        for v in range(variants_per_image):
            fused, mask = augment_sample(bgr, cfg, seed=hash((path.name, v)) % (2**31))
            stem = f"{path.stem}_aug{v}"
            cv2.imwrite(str(output_dir / f"{stem}.png"), fused)
            cv2.imwrite(str(output_dir / f"{stem}_mask.png"), mask)
            count += 1
    return count


def iter_augmented(
    bgr: np.ndarray,
    cfg: AugmentationConfig,
    n: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for i in range(n):
        yield augment_sample(bgr, cfg, seed=i)
