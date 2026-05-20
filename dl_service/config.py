"""Load YAML configuration with sensible defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG = _ROOT / "config" / "settings.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else _DEFAULT_CONFIG
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(_ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    return (_ROOT / cfg[key]).resolve()
