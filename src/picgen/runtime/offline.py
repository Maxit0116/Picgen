"""Keep inference offline: never download weights at predict time."""

from __future__ import annotations

import os
from pathlib import Path


def enable_offline_mode() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("PICGEN_OFFLINE", "1")


def is_offline() -> bool:
    return os.environ.get("PICGEN_OFFLINE", "1") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1"


def resolve_weights_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_path = os.environ.get("PICGEN_WEIGHTS")
    if env_path:
        return Path(env_path).expanduser().resolve()
    kaggle_candidates = [
        Path("/kaggle/input"),
        Path("/kaggle/working/weights"),
    ]
    local = Path(__file__).resolve().parents[3] / "weights"
    for candidate in [local, *kaggle_candidates]:
        if candidate.exists():
            return candidate
    return local
