"""Keep inference offline: never download weights at predict time."""

from __future__ import annotations

import os
from pathlib import Path

_TRUE_VALUES = {"1", "true", "yes", "on"}

# Folder names that identify a single model snapshot rather than a shared weights root.
_SNAPSHOT_NAME_MARKERS = (
    "sd-turbo",
    "sd_turbo",
    "sdxl-turbo",
    "sdxl_turbo",
    "sdxl-lightning",
    "sdxl_lightning",
    "ssd-1b",
    "ssd_1b",
    "sd3.5",
    "sd3_5",
    "flux",
    "clip-vit",
    "clip_vit",
    "paligemma",
)

KAGGLE_WEIGHT_ROOTS: tuple[Path, ...] = (
    Path("/kaggle/input"),
    Path("/kaggle/input/models"),
    Path("/kaggle/input/models/google/paligemma-2/transformers/paligemma2-10b-mix-448/1"),
    Path("/kaggle/working/weights"),
)

TMP_WEIGHTS_ROOT = Path("/tmp/weights")


def enable_offline_mode() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("PICGEN_OFFLINE", "1")
    os.environ.setdefault("DIFFUSERS_OFFLINE", "1")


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


def _normalize_weight_root(root: str | Path) -> Path:
    return Path(root).expanduser().resolve()


def looks_like_model_snapshot(path: str | Path | None) -> bool:
    """Return True when ``path`` is a single model folder, not a shared weights root."""
    if path is None:
        return False
    candidate = Path(path).expanduser()
    name = candidate.name.lower()
    if any(marker in name for marker in _SNAPSHOT_NAME_MARKERS):
        return True
    if not candidate.is_dir():
        return False
    if (candidate / "model_index.json").is_file():
        return True
    has_config = (candidate / "config.json").is_file()
    has_weights = any(candidate.glob("*.safetensors")) or any(candidate.glob("*.bin"))
    return bool(has_config and has_weights)


def _dedupe_weight_roots(roots: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = _normalize_weight_root(root)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _fallback_weight_roots() -> list[Path]:
    roots: list[Path] = []
    env_path = env_weights_dir()
    if env_path is not None:
        roots.append(env_path)
    roots.append(TMP_WEIGHTS_ROOT)
    roots.extend(KAGGLE_WEIGHT_ROOTS)
    return roots


def candidate_weight_roots(weights_dir: str | Path | None = None) -> list[Path]:
    """Return weight roots to search.

    An explicit snapshot folder such as ``/tmp/weights/sd-turbo`` is searched
    first, then its parent shared root, ``PICGEN_WEIGHTS``, ``/tmp/weights``,
    and standard Kaggle mount roots. Shared explicit roots keep the same
    fallbacks so sibling CLIP / PaliGemma snapshots remain discoverable.

    When ``weights_dir`` is omitted, ``PICGEN_WEIGHTS`` / ``PICGEN_WEIGHTS_DIR``
    is used if set; otherwise the repository ``weights/`` folder and Kaggle
    defaults apply.
    """
    if weights_dir is not None:
        explicit = _normalize_weight_root(weights_dir)
        roots = [explicit]
        parent = explicit.parent
        if parent != explicit and looks_like_model_snapshot(explicit):
            roots.append(parent)
        roots.extend(_fallback_weight_roots())
        return _dedupe_weight_roots(roots)

    env_path = env_weights_dir()
    if env_path is not None:
        return _dedupe_weight_roots([env_path, TMP_WEIGHTS_ROOT, *KAGGLE_WEIGHT_ROOTS])

    roots = [
        resolve_weights_dir(None),
        repo_weights_dir(),
        TMP_WEIGHTS_ROOT,
        *KAGGLE_WEIGHT_ROOTS,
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
