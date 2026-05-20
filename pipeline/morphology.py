"""
Morphological operations for micro-defect enhancement.

Manufacturing surfaces often have uniform texture; defects appear as
local intensity breaks. Opening removes bright speckle noise; closing
bridges thin scratch gaps so downstream CNN sees connected structures.
"""

from __future__ import annotations

import cv2
import numpy as np


def apply_morphology(
    binary: np.ndarray,
    kernel_size: int = 3,
    iterations: int = 2,
) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=iterations)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k, iterations=iterations)
    return closed


def enhance_defect_channels(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Gradient + tophat emphasizes micro-pits and scratches on flat metal."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    enhanced = cv2.add(gray, tophat)
    enhanced = cv2.subtract(enhanced, blackhat)
    return enhanced
