#!/usr/bin/env python3
"""
Run inference on sample images and save a demo report you can show/share.

Output:
  outputs/demo_report.txt    — human-readable table
  outputs/demo_report.json   — machine-readable results
  outputs/demo_visual.png    — image grid (input + PASS/REJECT labels)

With --show (default): opens a window with the visual grid. Press any key to close.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.orchestrator import SurfaceInspectionPipeline  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
SAMPLES = [
    ("GOOD", ROOT / "data/raw/good/sample_000.png"),
    ("GOOD", ROOT / "data/raw/good/sample_005.png"),
    ("GOOD", ROOT / "data/raw/good/sample_010.png"),
    ("DEFECTIVE", ROOT / "data/raw/defective/sample_000.png"),
    ("DEFECTIVE", ROOT / "data/raw/defective/sample_005.png"),
    ("DEFECTIVE", ROOT / "data/raw/defective/sample_010.png"),
]

THUMB = 300
BANNER_H = 110
TITLE_H = 50
GAP = 12
COLS = 3


def _render_panel(
    path: Path,
    expected: str,
    result_str: str,
    conf: float,
    ok: bool,
) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        img = np.zeros((THUMB, THUMB, 3), dtype=np.uint8)
    else:
        img = cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA)

    border_color = (0, 180, 0) if ok else (0, 0, 220)
    cv2.rectangle(img, (0, 0), (THUMB - 1, THUMB - 1), border_color, 4)

    panel = np.zeros((THUMB + BANNER_H, THUMB, 3), dtype=np.uint8)
    panel[:THUMB] = img
    panel[THUMB:] = (40, 40, 40)

    result_color = (0, 200, 0) if result_str == "PASS" else (0, 80, 255)
    lines = [
        (f"INPUT: {path.name}", (255, 255, 255)),
        (f"EXPECTED: {expected}", (200, 200, 200)),
        (f"OUTPUT: {result_str}  ({conf:.1%})", result_color),
        (f"MATCH: {'YES' if ok else 'NO'}", border_color),
    ]
    y = THUMB + 22
    for text, color in lines:
        cv2.putText(panel, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        y += 22

    return panel


def _build_montage(panels: list[np.ndarray], correct: int, total: int) -> np.ndarray:
    rows = (len(panels) + COLS - 1) // COLS
    row_w = COLS * THUMB + (COLS + 1) * GAP
    row_h = THUMB + BANNER_H + GAP
    montage_h = TITLE_H + rows * row_h + GAP
    montage = np.full((montage_h, row_w, 3), 32, dtype=np.uint8)

    title = f"Surface Defect Detection  |  {correct}/{total} correct"
    cv2.putText(
        montage,
        title,
        (GAP, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        montage,
        "Top row = GOOD inputs  |  Bottom row = DEFECTIVE inputs",
        (GAP, TITLE_H - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    for idx, panel in enumerate(panels):
        r, c = divmod(idx, COLS)
        y0 = TITLE_H + GAP + r * row_h
        x0 = GAP + c * (THUMB + GAP)
        h, w = panel.shape[:2]
        montage[y0 : y0 + h, x0 : x0 + w] = panel

    return montage


def _show_with_opencv(montage: np.ndarray, window_name: str) -> bool:
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1400, montage.shape[1]), min(900, montage.shape[0]))
        cv2.imshow(window_name, montage)
        print("\n>>> Visual demo window opened. Press any key in the window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return True
    except cv2.error:
        return False


def _show_with_matplotlib(montage: np.ndarray, correct: int, total: int) -> bool:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    rgb = cv2.cvtColor(montage, cv2.COLOR_BGR2RGB)
    plt.figure("Surface Defect Detection — Demo", figsize=(14, 9))
    plt.imshow(rgb)
    plt.axis("off")
    plt.title(f"Surface Defect Detection — {correct}/{total} correct\n(Close window to continue)")
    plt.tight_layout()
    print("\n>>> Matplotlib window opened. Close the figure window to continue.")
    plt.show()
    return True


def _open_in_system_viewer(path: Path) -> bool:
    system = platform.system()
    try:
        if system == "Linux":
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Darwin":
            subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Windows":
            subprocess.Popen(["start", "", str(path)], shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            return False
        print(f"\n>>> Opened in your image viewer: {path}")
        print("    (Install matplotlib for an in-Python window: pip install matplotlib)")
        return True
    except OSError:
        return False


def show_visual(montage: np.ndarray, image_path: Path, correct: int, total: int) -> None:
    if _show_with_opencv(montage, "Surface Defect Detection — Demo"):
        return
    if _show_with_matplotlib(montage, correct, total):
        return
    if _open_in_system_viewer(image_path):
        return
    print(f"\n>>> No GUI available. Open manually:\n    xdg-open {image_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run visual surface defect demo")
    parser.add_argument("--show", action="store_true", default=True, help="Open result window (default: on)")
    parser.add_argument("--no-show", action="store_false", dest="show", help="Skip window (save image only)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = SurfaceInspectionPipeline()

    rows: list[dict] = []
    panels: list[np.ndarray] = []
    correct = 0
    lines = [
        "=" * 72,
        "  SURFACE DEFECT DETECTION — DEMO REPORT",
        f"  Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "=" * 72,
        "",
        f"{'INPUT IMAGE':<42} {'EXPECTED':<12} {'RESULT':<10} {'CONF':>6}  OK?",
        "-" * 72,
    ]

    for expected_label, path in SAMPLES:
        if not path.exists():
            lines.append(f"{path.name:<42} MISSING")
            continue

        result = pipeline.inspect_file(path)
        expected_defect = expected_label == "DEFECTIVE"
        got_defect = result["defect_detected"]
        ok = expected_defect == got_defect
        if ok:
            correct += 1

        result_str = "REJECT" if got_defect else "PASS"
        conf = result["confidence"]
        mark = "YES" if ok else "NO"
        short_path = f".../{path.parent.name}/{path.name}"

        lines.append(
            f"{short_path:<42} {expected_label:<12} {result_str:<10} {conf:>5.1%}  {mark}"
        )

        panels.append(_render_panel(path, expected_label, result_str, conf, ok))

        rows.append(
            {
                "input_image": str(path.relative_to(ROOT)),
                "expected": "defective" if expected_defect else "good",
                "defect_detected": got_defect,
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "inference_ms": result.get("pipeline", {}).get("inference_ms"),
                "correct": ok,
            }
        )

    total = len(rows)
    lines.extend(
        [
            "-" * 72,
            f"  SUMMARY: {correct}/{total} correct ({100 * correct / max(total, 1):.0f}%)",
            "",
            "  HOW TO READ:",
            "    INPUT IMAGE  = photo from camera / dataset",
            "    EXPECTED     = ground truth label",
            "    RESULT       = PASS (good) or REJECT (defective) from our model",
            "    CONF         = model confidence",
            "    OK?          = YES if RESULT matches EXPECTED",
            "",
            "  API equivalent:",
            "    curl -X POST http://localhost:8000/v1/predict -F file=@<image>",
            "=" * 72,
        ]
    )

    report_txt = OUTPUT_DIR / "demo_report.txt"
    report_json = OUTPUT_DIR / "demo_report.json"
    visual_png = OUTPUT_DIR / "demo_visual.png"
    report_txt.write_text("\n".join(lines) + "\n")

    payload = {
        "project": "surface-defect-detection",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {"correct": correct, "total": total, "accuracy": correct / max(total, 1)},
        "predictions": rows,
    }
    report_json.write_text(json.dumps(payload, indent=2) + "\n")

    montage = _build_montage(panels, correct, total)
    cv2.imwrite(str(visual_png), montage)

    print(report_txt.read_text())
    print(f"\nSaved: {report_txt}")
    print(f"Saved: {report_json}")
    print(f"Saved: {visual_png}")

    if args.show:
        show_visual(montage, visual_png, correct, total)
    else:
        print(f"\nOpen image: xdg-open {visual_png}")


if __name__ == "__main__":
    main()
