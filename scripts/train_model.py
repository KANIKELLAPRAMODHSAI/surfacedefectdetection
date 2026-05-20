#!/usr/bin/env python3
"""CLI entry point for model training."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dl_service.training.train import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train surface defect classifier")
    parser.add_argument("--config", default=None, help="Path to settings.yaml")
    parser.add_argument("--data-dir", default=None, help="Override data/raw directory")
    args = parser.parse_args()
    path = train(config_path=args.config, data_dir=args.data_dir)
    print(f"Training complete. Best checkpoint: {path}")


if __name__ == "__main__":
    main()
