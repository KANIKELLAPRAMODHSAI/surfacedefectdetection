"""
Geometric transforms simulating line-camera pose variation.

Rotation: belt misalignment / part orientation jitter.
Scaling: distance-to-camera variation on vibrating conveyors.
Perspective: lens tilt and part height differences.
"""

from __future__ import annotations

import cv2
import numpy as np


def random_rotation(
    image: np.ndarray,
    angle_deg: float,
    border_value: int | tuple[int, ...] = 0,
) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def random_scale(
    image: np.ndarray,
    scale: float,
    border_value: int | tuple[int, ...] = 0,
) -> np.ndarray:
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full_like(image, border_value)
    y0 = max(0, (h - new_h) // 2)
    x0 = max(0, (w - new_w) // 2)
    y1 = min(h, y0 + new_h)
    x1 = min(w, x0 + new_w)
    sy1 = y1 - y0
    sx1 = x1 - x0
    canvas[y0:y1, x0:x1] = resized[:sy1, :sx1]
    return canvas


def perspective_warp(
    image: np.ndarray,
    jitter: float = 0.02,
    seed: int | None = None,
) -> np.ndarray:
    """Small perspective jitter mimics camera mounting drift."""
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx = w * jitter
    dy = h * jitter
    dst = np.float32(
        [
            [rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), h - rng.uniform(0, dy)],
            [rng.uniform(0, dx), h - rng.uniform(0, dy)],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
