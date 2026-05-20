#!/usr/bin/env python3
"""
Test the model on ANY image file (your own photos).

Examples:
  python scripts/predict_image.py --image ~/Pictures/panel1.jpg
  python scripts/predict_image.py --image test.jpg --show
  python scripts/predict_image.py --folder ~/my-test-images/
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.orchestrator import SurfaceInspectionPipeline  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _annotate(img: np.ndarray, result: dict) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    label = "REJECT" if result["defect_detected"] else "PASS"
    color = (0, 80, 255) if result["defect_detected"] else (0, 180, 0)
    conf = result["confidence"]
    lines = [
        f"RESULT: {label}",
        f"CONF: {conf:.1%}",
        f"CLASS: {result['predicted_class']}",
    ]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    y = 28
    for line in lines:
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        y += 28
    return out


def _show_image(path: Path) -> None:
    if platform.system() == "Linux":
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def predict_one(pipeline: SurfaceInspectionPipeline, path: Path, show: bool, save_dir: Path | None) -> dict:
    result = pipeline.inspect_file(path)
    print(f"\n{'=' * 60}")
    print(f"INPUT:  {path}")
    print(f"OUTPUT: {'REJECT (defect)' if result['defect_detected'] else 'PASS (good)'}")
    print(f"CONF:   {result['confidence']:.1%}")
    print(f"CLASS:  {result['predicted_class']}")
    print(f"PROBS:  {result['probabilities']}")
    print("=" * 60)

    if save_dir or show:
        save_dir = save_dir or (ROOT / "outputs" / "predictions")
        save_dir.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(path))
        if img is not None:
            annotated = _annotate(img, result)
            out_path = save_dir / f"{path.stem}_result.png"
            cv2.imwrite(str(out_path), annotated)
            print(f"Saved: {out_path}")
            if show:
                _show_image(out_path)

    return result


def collect_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXT
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict on your own images")
    parser.add_argument("--image", type=str, help="Path to one image")
    parser.add_argument("--folder", type=str, help="Folder of images to test")
    parser.add_argument("--show", action="store_true", help="Open annotated result image(s)")
    parser.add_argument("--save", action="store_true", default=True, help="Save annotated images to outputs/predictions/")
    parser.add_argument("--json", action="store_true", help="Print full JSON")
    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.error("Provide --image PATH or --folder PATH")

    pipeline = SurfaceInspectionPipeline()
    save_dir = ROOT / "outputs" / "predictions" if args.save else None
    results = []

    paths: list[Path] = []
    if args.image:
        paths.append(Path(args.image).expanduser().resolve())
    if args.folder:
        paths.extend(collect_images(Path(args.folder).expanduser().resolve()))

    for path in paths:
        if not path.exists():
            print(f"SKIP (not found): {path}")
            continue
        r = predict_one(pipeline, path, show=args.show and len(paths) == 1, save_dir=save_dir)
        r["input"] = str(path)
        results.append(r)

    if args.json:
        print(json.dumps(results, indent=2))

    if len(paths) > 1:
        print(f"\nTested {len(results)} image(s). Results in outputs/predictions/")


if __name__ == "__main__":
    main()
