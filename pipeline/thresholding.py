"""
Thresholding strategies for industrial surface imagery.

Choice rationale:
- Otsu: automatic bimodal split when lighting is stable (coated panels).
- Adaptive Gaussian: handles uneven illumination from curved parts or
  moving belt reflections — block size ~ 1–2% of image width.
- Combined mask: union highlights both dark scratches and bright inclusions.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    if len(bgr.shape) == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def otsu_threshold(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def adaptive_threshold(
    gray: np.ndarray,
    block_size: int = 31,
    c: int = 5,
) -> np.ndarray:
    if block_size % 2 == 0:
        block_size += 1
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c,
    )


def combined_defect_mask(
    gray: np.ndarray,
    block_size: int = 31,
    c: int = 5,
) -> np.ndarray:
    otsu = otsu_threshold(gray)
    adapt = adaptive_threshold(gray, block_size, c)
    return cv2.bitwise_or(otsu, adapt)
