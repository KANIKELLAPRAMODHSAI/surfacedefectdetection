#!/usr/bin/env python3
"""Batch-generate augmented training images with OpenCV pipeline."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dl_service.config import load_config  # noqa: E402
from pipeline.augmentations import AugmentationConfig, batch_augment_directory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Source image directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pp = cfg["preprocessing"]
    aug_cfg = AugmentationConfig(
        adaptive_block_size=pp["adaptive_block_size"],
        adaptive_c=pp["adaptive_c"],
        morph_kernel=pp["morph_kernel"],
        morph_iterations=pp["morph_iterations"],
        rotation_range=tuple(pp["rotation_range"]),
        scale_range=tuple(pp["scale_range"]),
        perspective_jitter=pp["perspective_jitter"],
        output_size=(cfg["data"]["image_size"], cfg["data"]["image_size"]),
    )
    n = batch_augment_directory(
        Path(args.input),
        Path(args.output),
        aug_cfg,
        variants_per_image=args.variants,
    )
    print(f"Generated {n} augmented samples in {args.output}")


if __name__ == "__main__":
    main()
