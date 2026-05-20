#!/usr/bin/env python3
"""Measure p50/p95 inference latency for line-speed budgeting."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.orchestrator import SurfaceInspectionPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"Cannot read {args.image}")

    pipeline = SurfaceInspectionPipeline()
    for _ in range(args.warmup):
        pipeline.inspect(bgr)

    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        pipeline.inspect(bgr)
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    p50 = statistics.median(times)
    p95 = times[int(0.95 * len(times)) - 1]
    print(f"Runs={args.runs} p50={p50:.2f}ms p95={p95:.2f}ms min={min(times):.2f}ms max={max(times):.2f}ms")


if __name__ == "__main__":
    main()
