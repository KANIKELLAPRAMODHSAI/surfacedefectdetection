from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool


class PredictionResponse(BaseModel):
    defect_detected: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    predicted_class: str
    probabilities: dict[str, float]
    pipeline: dict | None = None
