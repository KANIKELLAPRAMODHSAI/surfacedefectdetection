"""
FastAPI microservice for surface defect inference.

Designed for PLC / MES integration: low-latency JSON over HTTP from
sorting lines, reject gates, and vision PCs on the factory subnet.
"""

from __future__ import annotations

import io
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import get_pipeline
from api.schemas import HealthResponse, PredictionResponse
from dl_service.config import load_config

cfg = load_config(os.environ.get("SDD_CONFIG"))
app = FastAPI(
    title="Surface Defect Detection API",
    version="1.0.0",
    description="Inference microservice for manufacturing surface inspection",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def warmup() -> None:
    """Load model at startup to avoid cold-start latency on first reject."""
    try:
        get_pipeline()
    except FileNotFoundError:
        pass  # Health endpoint reports model_loaded=false until trained


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        get_pipeline()
        return HealthResponse(status="ok", model_loaded=True)
    except Exception:
        return HealthResponse(status="ok", model_loaded=False)


@app.post("/v1/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="Surface image (JPEG/PNG/BMP)"),
    preprocess: bool = True,
) -> PredictionResponse:
    """
    Accept image bytes from camera buffer or upstream vision node.

    Response fields map directly to sorting PLC bits:
    - defect_detected -> reject solenoid / divert command
    - confidence -> optional hysteresis thresholding
    """
    max_bytes = cfg["api"]["max_upload_mb"] * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(413, detail="Image exceeds max upload size")

    arr = np.frombuffer(content, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, detail="Invalid or unsupported image format")

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as e:
        raise HTTPException(503, detail=str(e)) from e

    t0 = time.perf_counter()
    result = pipeline.inspect(bgr, apply_preprocess=preprocess)
    result["pipeline"] = result.get("pipeline") or {}
    result["pipeline"]["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return PredictionResponse(**{k: result[k] for k in PredictionResponse.model_fields})


@app.post("/v1/predict/raw")
async def predict_raw_bytes(
    file: UploadFile = File(...),
    preprocess: bool = True,
) -> dict:
    """Extended response including timing metadata for line tuning."""
    max_bytes = cfg["api"]["max_upload_mb"] * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(413, detail="Image exceeds max upload size")

    bgr = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, detail="Invalid image")

    pipeline = get_pipeline()
    t0 = time.perf_counter()
    out = pipeline.inspect(bgr, apply_preprocess=preprocess)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out
