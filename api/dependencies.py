from __future__ import annotations

import os
from functools import lru_cache

from pipeline.orchestrator import SurfaceInspectionPipeline


@lru_cache(maxsize=1)
def get_pipeline() -> SurfaceInspectionPipeline:
    config_path = os.environ.get("SDD_CONFIG", None)
    checkpoint_path = os.environ.get("SDD_CHECKPOINT", None)
    return SurfaceInspectionPipeline(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
    )
