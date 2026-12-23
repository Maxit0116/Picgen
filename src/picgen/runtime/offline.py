"""Keep inference offline: never download weights at predict time."""

from __future__ import annotations

import os
from pathlib import Path

_TRUE_VALUES = {"1", "true", "yes", "on"}


def enable_offline_mode() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("PICGEN_OFFLINE", "1")


def is_offline() -> bool:
    return os.environ.get("PICGEN_OFFLINE", "1") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1"


def env_flag_enabled(*names: str) -> bool:
    """Return True when any named environment variable is a truthy flag."""
    for name in names:
        value = os.environ.get(name, "").strip().lower()
        if value in _TRUE_VALUES:
            return True
    return False


def paligemma_disabled() -> bool:
    """Skip the 10B PaliGemma OCR/VQA model on memory-constrained machines."""
    return env_flag_enabled("PICGEN_DISABLE_PALIGEMMA", "PICGEN_DISABLE_VQA_MODEL")


def repo_weights_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "weights"


def env_weights_dir() -> Path | None:
    env_path = os.environ.get("PICGEN_WEIGHTS") or os.environ.get("PICGEN_WEIGHTS_DIR")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return None


def resolve_weights_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env_path = env_weights_dir()
    if env_path is not None:
        return env_path
    kaggle_candidates = [
        Path("/kaggle/input"),
        Path("/kaggle/working/weights"),
    ]
    local = repo_weights_dir()
    for candidate in [local, *kaggle_candidates]:
        if candidate.exists():
            return candidate
    return local


def candidate_weight_roots(weights_dir: str | Path | None = None) -> list[Path]:
    """Return weight roots to search.

    An explicit ``weights_dir`` is isolated to that directory. When it is
    omitted, ``PICGEN_WEIGHTS`` / ``PICGEN_WEIGHTS_DIR`` is used if set;
    otherwise the repository ``weights/`` folder and Kaggle defaults apply.
    """
    if weights_dir is not None:
        return [Path(weights_dir).expanduser().resolve()]

    env_path = env_weights_dir()
    if env_path is not None:
        return [env_path]

    roots = [
        resolve_weights_dir(None),
        repo_weights_dir(),
        Path("/kaggle/input"),
        Path("/kaggle/working/weights"),
    ]
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.expanduser().resolve() if root.exists() else root
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(root)
    return unique
