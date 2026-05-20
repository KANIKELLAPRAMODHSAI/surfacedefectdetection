#!/usr/bin/env python3
"""
Generate synthetic good/defective images for pipeline smoke tests.
Not suitable for production accuracy — replace with real line captures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COUNT = 20
SIZE = 512


def _base_surface(seed: int, smooth: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gray = np.zeros((SIZE, SIZE), dtype=np.float32)
    base = float(rng.uniform(155, 170))
    for y in range(SIZE):
        streak = 6 * np.sin(y / rng.uniform(11, 15))
        noise = rng.integers(-4, 5, SIZE) if not smooth else rng.integers(-2, 3, SIZE)
        gray[y, :] = np.clip(base + streak + noise, 130, 200)
    gray = gray.astype(np.uint8)
    if smooth:
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _add_scratch(img: np.ndarray, rng: np.random.Generator) -> None:
    x1, y1 = rng.integers(30, 200, 2)
    x2, y2 = rng.integers(250, SIZE - 30, 2)
    cv2.line(img, (x1, y1), (x2, y2), (8, 8, 10), int(rng.integers(4, 7)))


def _add_pit(img: np.ndarray, rng: np.random.Generator) -> None:
    x, y = rng.integers(60, SIZE - 60, 2)
    r = int(rng.integers(14, 26))
    cv2.circle(img, (x, y), r, (5, 5, 8), -1)


def _add_stain(img: np.ndarray, rng: np.random.Generator) -> None:
    x, y = rng.integers(50, SIZE - 50, 2)
    axes = (int(rng.integers(20, 36)), int(rng.integers(12, 22)))
    cv2.ellipse(img, (x, y), axes, int(rng.integers(0, 180)), 0, 360, (40, 35, 30), -1)


def _write_good(out_dir: Path, n: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = _base_surface(seed=1000 + i, smooth=True)
        cv2.imwrite(str(out_dir / f"sample_{i:03d}.png"), img)
    return n


def _write_defective(out_dir: Path, n: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        rng = np.random.default_rng(2000 + i)
        # Same lighting family as good, but always has visible flaws
        img = _base_surface(seed=1000 + (i % 10), smooth=False)
        _add_scratch(img, rng)
        _add_pit(img, rng)
        if i % 2 == 0:
            _add_stain(img, rng)
        cv2.imwrite(str(out_dir / f"sample_{i:03d}.png"), img)
    return n


def main() -> None:
    raw = ROOT / "data" / "raw"
    good_dir = raw / "good"
    def_dir = raw / "defective"
    ng = _write_good(good_dir, COUNT)
    nd = _write_defective(def_dir, COUNT)
    print(f"Wrote {ng} images -> {good_dir}")
    print(f"Wrote {nd} images -> {def_dir}")
    print("(REFERENCE_*.png kept if already present)")


if __name__ == "__main__":
    main()
