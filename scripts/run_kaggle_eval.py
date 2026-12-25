#!/usr/bin/env python3
"""Turnkey offline Kaggle GPU evaluation for Picgen.

Runs default_svg, template, and any available local diffusion snapshots
(sd-turbo, sdxl-turbo, SSD-1B) on the official and/or validation sets, then
writes a consolidated Markdown + JSON comparison. Scoring uses the local
fidelity pipeline and reports real ``score_sources`` so a full-weight run
shows ``vqa: ['paligemma']``, ``ocr: ['paligemma']``, ``aesthetic: ['clip']``.

This script never downloads models. Set ``PICGEN_OFFLINE=1`` and point
``PICGEN_WEIGHTS`` at a local snapshot root.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.eval.score import load_descriptions, score_results_dir
from picgen.eval.vqa import load_questions, resolve_questions_path
from picgen.generate.diffusion import find_local_model_dir
from picgen.eval.paligemma_loader import load_paligemma, release_paligemma
from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model, release_accelerator_memory
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.render import svg_to_png

DATASETS = {
    "official": {
        "label": "Official 15",
        "descriptions": ("data", "official", "train.csv"),
        "questions": ("data", "official", "questions.csv"),
    },
    "val": {
        "label": "Validation 80",
        "descriptions": ("data", "val", "descriptions.csv"),
        "questions": ("data", "val", "questions.csv"),
    },
    "holdout": {
        "label": "Holdout 30",
        "descriptions": ("data", "val", "kaggle_holdout", "train.csv"),
        "questions": ("data", "val", "kaggle_holdout", "questions.csv"),
    },
}

DIFFUSION_SYSTEMS = {
    "sd-turbo": ("sd-turbo", "sd_turbo", "stabilityai-sd-turbo"),
    "sdxl-turbo": ("sdxl-turbo", "sdxl_turbo", "stabilityai-sdxl-turbo"),
    "SSD-1B": ("SSD-1B", "ssd-1b", "ssd_1b", "segmind-SSD-1B", "segmind-ssd-1b"),
}

DEFAULT_SYSTEMS = ("default_svg", "template", "sd-turbo", "sdxl-turbo", "SSD-1B")
SMOKE_SYSTEMS = ("default_svg", "template")
# Closest Round 0 sd-turbo eval recipe the current CLI can express.
# Later optional features stay off. preprocess-aware rerank defaults on, so
# the control must pass --no-preprocess-aware-rerank.
SD_TURBO_BASELINE = {
    "name": "sd-turbo-baseline",
    "system": "sd-turbo",
    "candidates": 2,
    "vectorizer": "opencv",
    "ocr_guard": False,
    "metric_opt": False,
    "metric_opt_raster_enhance": False,
    "preprocess_aware_rerank": False,
    "dual_vectorizer": False,
    "hybrid_llm_svg": False,
}
SD_TURBO_BASELINE_FLAGS = (
    "--systems",
    "sd-turbo",
    "--candidates",
    "2",
    "--vectorizer",
    "opencv",
    "--no-preprocess-aware-rerank",
)
# Unconditional defaults that drifted after Round 0 and cannot be restored
# from this CLI without generation / vectorize / eval source changes.
SD_TURBO_BASELINE_CLI_GAPS = (
    "OpenCV vectorizer internals now use a 10000-byte hard cap, palette cleanup, speckle filtering, and text-like artifact suppression; Round 0 packed to a 9500-byte default.",
    "Diffusion prompt templates and category-aware prompt building differ from the Round 0 strings.",
    "Candidate rerank uses the current score_item path; only preprocess-aware rerank is CLI-switchable.",
    "Scoring uses the current real PaliGemma / CLIP stack required by --require-real-scores.",
)
CATEGORY_ORDER = ("landscapes", "abstract", "fashion")
SCORE_KEYS = (
    "mean_final",
    "mean_vqa",
    "mean_vqa_adjusted",
    "mean_aesthetic",
    "mean_ocr_penalty",
)
REAL_SCORE_SOURCES = {
    "vqa": "paligemma",
    "ocr": "paligemma",
    "aesthetic": "clip",
}
LOGGER = logging.getLogger("picgen.run_kaggle_eval")
OCR_HIT_PENALTY_FLOOR = 0.99
OCR_HIT_CHAR_LIMIT = 4
PALIGEMMA_OCR_SOURCES = ("paligemma",)
_RERANK_SUMMARY_KEYS = (
    "paligemma_rerank_enabled",
    "paligemma_loaded",
    "clip_loaded",
    "ocr_source",
    "ocr_sources",
    "perturbed_count",
    "selected_candidate_index",
    "selected_perturbed",
    "candidates_total",
    "candidates_clean",
    "selected_ocr_raw_chars",
    "selected_ocr_pre_chars",
    "selected_final_off",
    "selected_final_on",
)

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def configure_eval_logging() -> None:
    """Send pipeline reranker INFO/WARNING records to Kaggle kernel logs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline Kaggle GPU evaluation: compare default_svg, template, and "
            "local diffusion models with real PaliGemma / CLIP scoring."
        )
    )
    parser.add_argument(
        "--datasets",
        default="official,val",
        help="Comma-separated dataset names: official,val,holdout",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Single dataset alias: official, val, or holdout. Overrides --datasets when set.",
    )
    parser.add_argument(
        "--systems",
        default=None,
        help=(
            "Comma-separated systems: default_svg,template,sd-turbo,sdxl-turbo,SSD-1B. "
            "Default: all available systems."
        ),
    )
    parser.add_argument(
        "--vectorizer",
        default="opencv",
        choices=["opencv", "vtracer"],
        help="Raster-to-SVG backend for diffusion systems",
    )
    parser.add_argument("--candidates", type=int, default=DEFAULT_DIFFUSION_CANDIDATES)
    parser.add_argument(
        "--ocr-guard",
        action="store_true",
        help="Enable post-generation OCR guard on diffusion candidates",
    )
    parser.add_argument(
        "--metric-opt",
        action="store_true",
        help="Enable switchable metric optimization on diffusion candidates",
    )
    parser.add_argument(
        "--metric-opt-raster-enhance",
        action="store_true",
        help="Enable metric_opt raster enhancement before vectorize (requires --metric-opt)",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Score with official-style image preprocessing",
    )
    parser.add_argument(
        "--preprocess-aware-rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Score rerank candidates with official preprocess (default: on)",
    )
    parser.add_argument(
        "--dual-vectorizer",
        action="store_true",
        help="Score both OpenCV and vtracer SVGs for each raster candidate",
    )
    parser.add_argument(
        "--hybrid-llm-svg",
        action="store_true",
        help="Pool an offline LLM/geometric SVG with diffusion candidates when routing matches",
    )
    parser.add_argument(
        "--paligemma-rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use live PaliGemma 2 10B dual-view candidate rerank during generation "
            "(default: off so CPU / unit tests never load the 10B scorer)"
        ),
    )
    parser.add_argument("--aesthetic-weight", type=float, default=None)
    parser.add_argument("--alignment-weight", type=float, default=None)
    parser.add_argument("--ocr-weight", type=float, default=None)
    parser.add_argument("--time-budget-s", type=float, default=None)
    parser.add_argument("--early-stop-score", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None, help="Override diffusion inference steps")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Override diffusion guidance scale",
    )
    parser.add_argument("--weights-dir", default=None, help="Local weights root (PICGEN_WEIGHTS)")
    parser.add_argument("--output", default=None, help="Directory for the Markdown/JSON report")
    parser.add_argument(
        "--timeout",
        type=float,
        default=240.0,
        help="Per-item generation timeout. PaliGemma rerank raises the default to 600s.",
    )
    parser.add_argument(
        "--score-both-preprocess",
        action="store_true",
        help="Score generated SVGs with preprocess OFF and ON in the same process",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on items per dataset, useful for smoke tests",
    )
    parser.add_argument(
        "--descriptions",
        default=None,
        help="Override descriptions CSV (tiny temp datasets / tests)",
    )
    parser.add_argument(
        "--questions",
        default=None,
        help="Override questions CSV used with --descriptions",
    )
    parser.add_argument(
        "--train-csv",
        default=None,
        help="Alias for --descriptions, including data/val/kaggle_holdout/train.csv",
    )
    parser.add_argument(
        "--questions-csv",
        default=None,
        help="Alias for --questions, including data/val/kaggle_holdout/questions.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve paths, print GPU/CUDA info, and exit without generating",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast isolated run: default_svg + template, limit 1 unless --limit is set",
    )
    parser.add_argument(
        "--require-real-scores",
        action="store_true",
        help="Fail if VQA/OCR/aesthetic sources are not paligemma/paligemma/clip",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail when CUDA is unavailable",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Reuse SVG files already written under the output work directory",
    )
    parser.add_argument(
        "--skip-score",
        action="store_true",
        help="Generate SVGs only and skip PaliGemma / CLIP scoring",
    )
    parser.add_argument(
        "--results-from",
        default=None,
        help="Directory of previously generated SVGs to score (implies --skip-generate)",
    )
    args = parser.parse_args(argv)
    if bool(getattr(args, "paligemma_rerank", False)) and float(args.timeout) == 240.0:
        args.timeout = 600.0
    return args


def is_kaggle() -> bool:
    return KAGGLE_INPUT.is_dir() or KAGGLE_WORKING.is_dir() or bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def first_existing_dir(candidates: list[str | Path | None]) -> Path | None:
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        if path.is_dir():
            return path.resolve()
    return None


def first_existing_file(candidates: list[str | Path | None]) -> Path | None:
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        if path.is_file():
            return path.resolve()
    return None


def resolve_repo_root() -> Path:
    env_src = os.environ.get("PICGEN_SRC")
    candidates = [
        ROOT,
        Path.cwd(),
        KAGGLE_WORKING,
        Path("/kaggle/input/picgen-src"),
        Path("/kaggle/input/picgen"),
        Path("/kaggle/input/picgen-kaggle-bundle"),
        Path("/kaggle/input/picgen-bundle"),
    ]
    if env_src:
        src_path = Path(env_src).expanduser()
        candidates.insert(0, src_path.parent if src_path.name == "src" else src_path)
    for candidate in candidates:
        if candidate and (candidate / "src" / "picgen").is_dir():
            return candidate.resolve()
        if candidate and (candidate / "picgen").is_dir() and candidate.name == "src":
            return candidate.parent.resolve()
    return ROOT


def resolve_weights_dir(explicit: str | None, repo_root: Path) -> Path:
    env_path = explicit or os.environ.get("PICGEN_WEIGHTS") or os.environ.get("PICGEN_WEIGHTS_DIR")
    found = first_existing_dir(
        [
            env_path,
            "/kaggle/input/picgen-weights",
            "/kaggle/input/picgen-eval-weights",
            "/tmp/weights",
            "/kaggle/working/weights",
            str(repo_root / "weights"),
            "/kaggle/input",
        ]
    )
    if found is not None:
        return found
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (repo_root / "weights").resolve()


def resolve_output_dir(explicit: str | None, repo_root: Path) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if is_kaggle() and KAGGLE_WORKING.is_dir():
        return (KAGGLE_WORKING / "picgen_eval").resolve()
    return (repo_root / "outputs" / "kaggle_eval").resolve()


def dataset_search_roots(repo_root: Path) -> list[Path]:
    roots = [
        repo_root,
        Path.cwd(),
        KAGGLE_WORKING,
        Path("/kaggle/input/picgen-src"),
        Path("/kaggle/input/picgen"),
        Path("/kaggle/input/picgen-kaggle-bundle"),
        Path("/kaggle/input/picgen-data"),
        Path("/kaggle/input/drawing-with-llms"),
        KAGGLE_INPUT,
    ]
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root:
            continue
        resolved = root.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def resolve_dataset_file(repo_root: Path, relative: tuple[str, ...], override: str | None = None) -> Path | None:
    if override:
        path = Path(override).expanduser()
        return path.resolve() if path.exists() else path
    candidates: list[Path] = []
    for root in dataset_search_roots(repo_root):
        candidates.append(root.joinpath(*relative))
        candidates.append(root / relative[-1])
        if relative[0] == "data" and len(relative) >= 3:
            candidates.append(root / relative[1] / relative[-1])
    return first_existing_file(candidates)


def parse_csv_names(raw: str | None, allowed: tuple[str, ...] | dict[str, Any], label: str) -> list[str]:
    if raw is None:
        return []
    names = [part.strip() for part in raw.split(",") if part.strip()]
    allowed_set = set(allowed)
    unknown = [name for name in names if name not in allowed_set]
    if unknown:
        raise SystemExit(f"Unknown {label}: {', '.join(unknown)}")
    if not names:
        raise SystemExit(f"Provide at least one {label}")
    return names


def describe_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "message": "",
    }
    try:
        import torch
    except ImportError:
        info["message"] = "CUDA: torch is not installed; diffusion GPU eval cannot run."
        return info

    info["torch_installed"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    cuda_available = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_available
    if not cuda_available:
        info["message"] = "CUDA: unavailable. Template/default_svg can still run on CPU."
        return info

    count = int(torch.cuda.device_count())
    info["device_count"] = count
    devices: list[dict[str, Any]] = []
    lines = [f"CUDA: available  devices={count}  torch={info['torch_version']}"]
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        total_gb = round(float(props.total_memory) / (1024**3), 2)
        free_gb = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            free_gb = round(float(free_bytes) / (1024**3), 2)
            total_gb = round(float(total_bytes) / (1024**3), 2)
        except Exception:
            free_gb = None
        device = {
            "index": index,
            "name": props.name,
            "total_vram_gb": total_gb,
            "free_vram_gb": free_gb,
            "major": int(getattr(props, "major", 0)),
            "minor": int(getattr(props, "minor", 0)),
        }
        devices.append(device)
        free_text = f"{free_gb:.2f} GiB free" if free_gb is not None else "free VRAM unknown"
        lines.append(f"GPU {index}: {props.name}  VRAM {total_gb:.2f} GiB  {free_text}")
    info["devices"] = devices
    info["message"] = "\n".join(lines)
    return info


def print_gpu_report(info: dict[str, Any]) -> None:
    print(info.get("message") or "CUDA: unknown")


def _looks_like_sdxl_dir(path: Path) -> bool:
    return (path / "text_encoder_2").is_dir() or (path / "tokenizer_2").is_dir()


def find_named_snapshot(weights_dir: Path, system: str) -> Path | None:
    aliases = DIFFUSION_SYSTEMS.get(system, (system,))
    if weights_dir.is_dir():
        if weights_dir.name in aliases:
            snapshot = find_local_model_dir(weights_dir)
            if snapshot is None:
                return None
            if system in {"sdxl-turbo", "SSD-1B"} and not _looks_like_sdxl_dir(snapshot):
                return None
            return snapshot
        for alias in aliases:
            candidate = weights_dir / alias
            snapshot = find_local_model_dir(candidate) if candidate.exists() else None
            if snapshot is None:
                continue
            if system in {"sdxl-turbo", "SSD-1B"} and not _looks_like_sdxl_dir(snapshot):
                continue
            return snapshot
        # Nested Kaggle dataset layout: /kaggle/input/<dataset>/sdxl-turbo
        for child in sorted(weights_dir.iterdir()) if weights_dir.is_dir() else []:
            if not child.is_dir():
                continue
            for alias in aliases:
                nested = child / alias
                snapshot = find_local_model_dir(nested) if nested.exists() else None
                if snapshot is None:
                    continue
                if system in {"sdxl-turbo", "SSD-1B"} and not _looks_like_sdxl_dir(snapshot):
                    continue
                return snapshot
    return None


def available_systems(weights_dir: Path, requested: list[str]) -> tuple[list[str], dict[str, str]]:
    selected: list[str] = []
    skipped: dict[str, str] = {}
    for name in requested:
        if name in {"default_svg", "template"}:
            selected.append(name)
            continue
        snapshot = find_named_snapshot(weights_dir, name)
        if snapshot is None:
            skipped[name] = f"local snapshot not found under {weights_dir}"
            continue
        selected.append(name)
    return selected, skipped


def write_subset_csv(rows: list[dict[str, str]], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "description", "category"]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "id": row["id"],
                    "description": row["description"],
                    "category": row.get("category") or "",
                }
            )
    return destination


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass


def release_generation_memory(model: Model | None = None) -> None:
    """Release a generation model and cached accelerator memory."""
    if model is not None:
        releaser = getattr(model, "release", None) or getattr(model, "unload", None)
        if callable(releaser):
            try:
                releaser()
            except Exception:
                pass
    gc.collect()
    try:
        release_accelerator_memory()
    except Exception:
        pass
    _empty_cuda_cache()


def release_scoring_memory() -> None:
    """Drop the shared PaliGemma bundle after VQA / OCR scoring."""
    try:
        release_paligemma()
    except Exception:
        pass
    try:
        from picgen.eval import aesthetic

        cache = getattr(aesthetic, "_MODEL_CACHE", None)
        if isinstance(cache, dict):
            cache.clear()
    except Exception:
        pass
    gc.collect()
    try:
        release_accelerator_memory()
    except Exception:
        pass
    _empty_cuda_cache()


def release_between_backends() -> None:
    """Free PaliGemma / CUDA memory between generation backends or eval phases."""
    release_scoring_memory()
    release_generation_memory()


def _item_fell_back(svg: str, raised: bool, model: Model | None = None) -> bool:
    if raised:
        return True
    if svg == DEFAULT_SVG:
        return True
    if model is not None and bool(getattr(model, "last_fallback", False)):
        return True
    return False


def _rerank_summary_mapping(stats: Any) -> dict[str, Any]:
    """Read generate-level rerank fields from dicts, _RerankStats.summary, or attributes."""
    if stats is None:
        return {}
    mapping: dict[str, Any] = {}
    if isinstance(stats, dict):
        mapping.update(stats)
        nested = stats.get("summary")
        if isinstance(nested, dict):
            for key, value in nested.items():
                mapping.setdefault(key, value)
        return mapping
    summary = getattr(stats, "summary", None)
    if isinstance(summary, dict):
        mapping.update(summary)
    getter = getattr(stats, "get", None)
    for key in _RERANK_SUMMARY_KEYS:
        if key in mapping and mapping[key] is not None:
            continue
        if hasattr(stats, key):
            value = getattr(stats, key)
            if not callable(value):
                mapping[key] = value
                continue
        if callable(getter) and not isinstance(stats, (list, tuple)):
            try:
                mapping[key] = getter(key)
            except Exception:
                pass
        elif callable(getter) and isinstance(summary, dict):
            try:
                mapping[key] = getter(key)
            except Exception:
                pass
    return mapping


def jsonable(value: Any) -> Any:
    summary = getattr(value, "summary", None)
    if isinstance(summary, dict) and not isinstance(value, dict):
        summary_payload = {str(key): jsonable(item) for key, item in summary.items()}
        payload = dict(summary_payload)
        payload["summary"] = dict(summary_payload)
        if isinstance(value, (list, tuple)):
            payload["candidates"] = [jsonable(item) for item in value]
        return payload
    if not isinstance(value, (dict, list, tuple, str, bytes, int, float, bool, type(None))):
        attr_summary = {
            key: getattr(value, key)
            for key in _RERANK_SUMMARY_KEYS
            if hasattr(value, key) and not callable(getattr(value, key))
        }
        if attr_summary:
            return {str(key): jsonable(item) for key, item in attr_summary.items()}
    try:
        json.dumps(value)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [jsonable(item) for item in value]
        return str(value)


def callable_supports_kwarg(func: Any, name: str) -> bool:
    """True when *func* accepts *name* as an explicit parameter or **kwargs."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get(name)
    if parameter is not None and parameter.kind in {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_ONLY,
    }:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())


def generator_supports_require_paligemma_rerank(model_cls: type | None = None) -> bool:
    """Stay compatible before and after the parallel pipeline PR lands."""
    cls = Model if model_cls is None else model_cls
    if hasattr(cls, "require_paligemma_rerank"):
        return True
    init = getattr(cls, "__init__", None)
    if callable(init) and callable_supports_kwarg(init, "require_paligemma_rerank"):
        return True
    return callable_supports_kwarg(cls, "require_paligemma_rerank")


def read_generator_rerank_stats(generator: Any) -> Any:
    """Read last_rerank_stats from the generator or its wrapped backend."""
    if generator is None:
        return None
    stats = getattr(generator, "last_rerank_stats", None)
    if stats is not None:
        return stats
    backend = getattr(generator, "_backend", None)
    seen: set[int] = set()
    while backend is not None and id(backend) not in seen:
        seen.add(id(backend))
        stats = getattr(backend, "last_rerank_stats", None)
        if stats is not None:
            return stats
        backend = getattr(backend, "_inner", None)
    return None


def iter_rerank_records(stats: Any) -> list[dict[str, Any]]:
    if stats is None:
        return []
    if isinstance(stats, dict):
        records = [stats]
        nested_summary = stats.get("summary")
        if isinstance(nested_summary, dict):
            records.append(nested_summary)
        for key in ("candidates", "items", "stats", "records"):
            nested = stats.get(key)
            if isinstance(nested, list):
                records.extend(item for item in nested if isinstance(item, dict))
        return records
    records: list[dict[str, Any]] = []
    summary = _rerank_summary_mapping(stats)
    if summary:
        records.append(summary)
    if isinstance(stats, list):
        records.extend(item for item in stats if isinstance(item, dict))
        return records
    return records


def _collect_ocr_sources(records: list[dict[str, Any]], stats: Any) -> list[str]:
    sources: list[str] = []
    summary = _rerank_summary_mapping(stats)
    raw_sources = summary.get("ocr_sources")
    if isinstance(raw_sources, (list, tuple, set)):
        sources.extend(str(item) for item in raw_sources if item)
    elif summary.get("ocr_source"):
        sources.append(str(summary.get("ocr_source")))
    for record in records:
        source = record.get("ocr_source")
        if source:
            sources.append(str(source))
        nested = record.get("ocr_sources")
        if isinstance(nested, (list, tuple, set)):
            sources.extend(str(item) for item in nested if item)
    unique: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if source in seen:
            continue
        seen.add(source)
        unique.append(source)
    return unique


def normalize_rerank_stats(stats: Any) -> dict[str, Any]:
    """Flatten list-or-dict last_rerank_stats into the Round 6 probe fields."""
    records = iter_rerank_records(stats)
    summary = _rerank_summary_mapping(stats)
    paligemma_loaded: bool | None = None
    clip_loaded: bool | None = None
    perturbed_count = 0
    if "paligemma_loaded" in summary:
        if summary.get("paligemma_loaded") is False:
            paligemma_loaded = False
        elif summary.get("paligemma_loaded") is True:
            paligemma_loaded = True
        elif summary.get("paligemma_loaded") is not None:
            paligemma_loaded = bool(summary.get("paligemma_loaded"))
    if "clip_loaded" in summary:
        if summary.get("clip_loaded") is False:
            clip_loaded = False
        elif summary.get("clip_loaded") is True:
            clip_loaded = True
    if isinstance(summary.get("perturbed_count"), int):
        perturbed_count = int(summary["perturbed_count"])
    for record in records:
        if record.get("paligemma_loaded") is False:
            paligemma_loaded = False
        elif record.get("paligemma_loaded") is True and paligemma_loaded is not False:
            paligemma_loaded = True
        if record.get("clip_loaded") is False:
            clip_loaded = False
        elif record.get("clip_loaded") is True and clip_loaded is not False:
            clip_loaded = True
        if record.get("perturbed"):
            perturbed_count += 1
    ocr_sources = _collect_ocr_sources(records, stats)
    ocr_source = None
    if "ocr_source" in summary:
        ocr_source = summary.get("ocr_source")
    if ocr_sources:
        non_paligemma = [source for source in ocr_sources if source != "paligemma"]
        ocr_source = non_paligemma[0] if non_paligemma else "paligemma"
    return {
        "paligemma_loaded": paligemma_loaded,
        "clip_loaded": clip_loaded,
        "ocr_source": ocr_source,
        "ocr_sources": ocr_sources,
        "perturbed_count": perturbed_count,
        "raw": jsonable(stats),
    }


def paligemma_rerank_failure_reason(stats: Any) -> str | None:
    """Return a fail-fast reason when live PaliGemma rerank did not actually run."""
    normalized = normalize_rerank_stats(stats)
    paligemma_loaded = normalized.get("paligemma_loaded")
    ocr_source = normalized.get("ocr_source")
    if paligemma_loaded is not True or ocr_source != "paligemma":
        return (
            "PaliGemma rerank is not active: "
            f"paligemma_loaded={paligemma_loaded!r} ocr_source={ocr_source!r}. "
            "Aborting instead of continuing with a heuristic OCR fallback."
        )
    for source in normalized.get("ocr_sources") or []:
        if source not in PALIGEMMA_OCR_SOURCES:
            return (
                "PaliGemma rerank is not active: "
                f"ocr_sources={normalized.get('ocr_sources')!r}. "
                "Aborting instead of continuing with a heuristic OCR fallback."
            )
    return None


def assert_real_paligemma_rerank(stats: Any) -> dict[str, Any]:
    reason = paligemma_rerank_failure_reason(stats)
    if reason:
        raise RuntimeError(reason)
    return normalize_rerank_stats(stats)


def should_require_real_paligemma_rerank(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "paligemma_rerank", False)) and bool(
        getattr(args, "require_real_scores", False)
    )


def aggregate_rerank_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    paligemma_loaded_count = 0
    clip_loaded_count = 0
    perturbed_count = 0
    ocr_sources: list[str] = []
    seen_sources: set[str] = set()
    per_prompt: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        normalized = item.get("rerank")
        if not isinstance(normalized, dict):
            normalized = normalize_rerank_stats(item.get("last_rerank_stats"))
        if normalized.get("paligemma_loaded") is True:
            paligemma_loaded_count += 1
        if normalized.get("clip_loaded") is True:
            clip_loaded_count += 1
        perturbed_count += int(normalized.get("perturbed_count") or 0)
        for source in normalized.get("ocr_sources") or []:
            if source and source not in seen_sources:
                seen_sources.add(str(source))
                ocr_sources.append(str(source))
        per_prompt.append(
            {
                "id": item.get("id"),
                "paligemma_loaded": normalized.get("paligemma_loaded"),
                "clip_loaded": normalized.get("clip_loaded"),
                "ocr_source": normalized.get("ocr_source"),
                "ocr_sources": list(normalized.get("ocr_sources") or []),
                "perturbed_count": int(normalized.get("perturbed_count") or 0),
            }
        )
    return {
        "paligemma_rerank_loaded_count": paligemma_loaded_count,
        "clip_rerank_loaded_count": clip_loaded_count,
        "ocr_sources": ocr_sources,
        "perturbed_count": perturbed_count,
        "prompts": per_prompt,
    }


def is_ocr_hit(item: dict[str, Any]) -> bool:
    penalty = item.get("ocr_penalty", item.get("ocr_pen"))
    chars = item.get("ocr_chars")
    penalty_hit = isinstance(penalty, (int, float)) and float(penalty) < OCR_HIT_PENALTY_FLOOR
    chars_hit = isinstance(chars, (int, float)) and int(chars) > OCR_HIT_CHAR_LIMIT
    return bool(penalty_hit or chars_hit)


def count_ocr_hits(details: list[dict[str, Any]] | None) -> tuple[int, int]:
    items = [item for item in (details or []) if isinstance(item, dict)]
    hits = sum(1 for item in items if is_ocr_hit(item))
    return hits, len(items)


def format_ocr_hits(details: list[dict[str, Any]] | None) -> str:
    hits, total = count_ocr_hits(details)
    return f"{hits}/{total}"


def load_details_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        items = payload.get("items") or payload.get("details") or []
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    return []


def merge_generation_rerank_into_details(
    details: list[dict[str, Any]],
    generation: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    generated = {
        str(item.get("id")): item
        for item in ((generation or {}).get("items") or [])
        if isinstance(item, dict) and item.get("id") is not None
    }
    merged: list[dict[str, Any]] = []
    for item in details:
        payload = dict(item)
        source = generated.get(str(item.get("id") or ""))
        if source:
            if source.get("last_rerank_stats") is not None:
                payload["last_rerank_stats"] = source.get("last_rerank_stats")
            if source.get("rerank") is not None:
                payload["rerank"] = source.get("rerank")
        elif payload.get("last_rerank_stats") is not None and payload.get("rerank") is None:
            payload["rerank"] = normalize_rerank_stats(payload.get("last_rerank_stats"))
        merged.append(payload)
    return merged


def persist_rerank_summary(directory: Path, aggregate: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    payload: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload.update(
        {
            "paligemma_rerank_loaded_count": aggregate.get("paligemma_rerank_loaded_count", 0),
            "clip_rerank_loaded_count": aggregate.get("clip_rerank_loaded_count", 0),
            "ocr_sources": list(aggregate.get("ocr_sources") or []),
            "perturbed_count": aggregate.get("perturbed_count", 0),
            "rerank": aggregate,
        }
    )
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_default_svg(rows: list[dict[str, str]], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in rows:
        item_started = time.perf_counter()
        svg_path = output_dir / f"{row['id']}.svg"
        svg_path.write_text(DEFAULT_SVG, encoding="utf-8")
        elapsed = time.perf_counter() - item_started
        items.append(
            {
                "id": row["id"],
                "description": row["description"],
                "category": row.get("category") or "",
                "svg_path": str(svg_path),
                "bytes": len(DEFAULT_SVG.encode("utf-8")),
                "elapsed_seconds": round(elapsed, 6),
                "fallback": False,
            }
        )
    summary = _generation_summary("default_svg", items, time.perf_counter() - started)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_system_svg(
    rows: list[dict[str, str]],
    output_dir: Path,
    system: str,
    args: argparse.Namespace,
    weights_dir: Path,
    questions_by_id: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_kwargs: dict[str, Any] = {
        "timeout_seconds": args.timeout,
        "weights_dir": str(weights_dir),
        "seed": args.seed,
        "candidates": args.candidates,
        "vectorizer": args.vectorizer,
        "preprocess_aware_rerank": bool(getattr(args, "preprocess_aware_rerank", True)),
        "dual_vectorizer": bool(getattr(args, "dual_vectorizer", False)),
        "hybrid_llm_svg": bool(getattr(args, "hybrid_llm_svg", False)),
        "metric_opt_raster_enhance": bool(getattr(args, "metric_opt_raster_enhance", False)),
        "paligemma_rerank": bool(getattr(args, "paligemma_rerank", False)),
    }
    if should_require_real_paligemma_rerank(args) and generator_supports_require_paligemma_rerank():
        model_kwargs["require_paligemma_rerank"] = True
    if getattr(args, "aesthetic_weight", None) is not None:
        model_kwargs["aesthetic_weight"] = args.aesthetic_weight
    if getattr(args, "alignment_weight", None) is not None:
        model_kwargs["alignment_weight"] = args.alignment_weight
    if getattr(args, "ocr_weight", None) is not None:
        model_kwargs["ocr_weight"] = args.ocr_weight
    if getattr(args, "time_budget_s", None) is not None:
        model_kwargs["time_budget_s"] = args.time_budget_s
    if getattr(args, "early_stop_score", None) is not None:
        model_kwargs["early_stop_score"] = args.early_stop_score
    if getattr(args, "steps", None) is not None:
        model_kwargs["steps"] = args.steps
    if getattr(args, "guidance_scale", None) is not None:
        model_kwargs["guidance_scale"] = args.guidance_scale
    model: Model | None = None
    try:
        if system == "template":
            model = Model(backend="template", **model_kwargs)
        else:
            snapshot = find_named_snapshot(weights_dir, system)
            if snapshot is None:
                raise FileNotFoundError(f"Diffusion snapshot for {system} not found under {weights_dir}")
            model_kwargs["weights_dir"] = str(snapshot)
            if args.ocr_guard:
                model_kwargs["ocr_guard"] = True
            if args.metric_opt or args.metric_opt_raster_enhance:
                model_kwargs["metric_opt"] = True
            model = Model(backend="diffusion", **model_kwargs)

        if bool(getattr(args, "paligemma_rerank", False)):
            preload_started = time.perf_counter()
            paligemma_loaded = False
            preloader = getattr(model, "preload_reranker", None)
            try:
                if callable(preloader):
                    paligemma_loaded = bool(preloader())
                else:
                    bundle = load_paligemma(str(weights_dir))
                    paligemma_loaded = isinstance(bundle, dict) and bundle.get("model") is not None
            except Exception:
                LOGGER.exception("PaliGemma reranker preload failed")
            LOGGER.info(
                "PaliGemma preload elapsed=%.3fs paligemma_loaded=%s",
                time.perf_counter() - preload_started,
                paligemma_loaded,
            )

        items: list[dict[str, Any]] = []
        started = time.perf_counter()
        probe_real_rerank = should_require_real_paligemma_rerank(args)
        probed_first_prompt = False
        for row in rows:
            item_started = time.perf_counter()
            item_questions = questions_by_id.get(row["id"]) or questions_by_id.get("") or None
            raised = False
            try:
                svg = model.predict(row["description"], questions=item_questions)
            except Exception:
                raised = True
                svg = DEFAULT_SVG
            elapsed = time.perf_counter() - item_started
            raw_stats = read_generator_rerank_stats(model)
            normalized = normalize_rerank_stats(raw_stats)
            LOGGER.info(
                "rerank id=%s paligemma_loaded=%s clip_loaded=%s ocr_source=%s ocr_sources=%s perturbed_count=%s",
                row["id"],
                normalized.get("paligemma_loaded"),
                normalized.get("clip_loaded"),
                normalized.get("ocr_source"),
                normalized.get("ocr_sources"),
                normalized.get("perturbed_count"),
            )
            if probe_real_rerank and not probed_first_prompt:
                probed_first_prompt = True
                assert_real_paligemma_rerank(raw_stats)
            svg_path = output_dir / f"{row['id']}.svg"
            png_path = output_dir / f"{row['id']}.png"
            svg_path.write_text(svg, encoding="utf-8")
            try:
                svg_to_png(svg, output_path=png_path)
            except Exception:
                pass
            items.append(
                {
                    "id": row["id"],
                    "description": row["description"],
                    "category": row.get("category") or "",
                    "svg_path": str(svg_path),
                    "bytes": len(svg.encode("utf-8")),
                    "elapsed_seconds": round(elapsed, 6),
                    "fallback": _item_fell_back(svg, raised, model),
                    "last_rerank_stats": jsonable(raw_stats),
                    "rerank": {key: value for key, value in normalized.items() if key != "raw"},
                }
            )
        summary = _generation_summary(system, items, time.perf_counter() - started)
        summary["resolved_backend"] = model.backend_name
        rerank_aggregate = aggregate_rerank_stats(items)
        summary.update(
            {
                "paligemma_rerank_loaded_count": rerank_aggregate["paligemma_rerank_loaded_count"],
                "clip_rerank_loaded_count": rerank_aggregate["clip_rerank_loaded_count"],
                "ocr_sources": rerank_aggregate["ocr_sources"],
                "perturbed_count": rerank_aggregate["perturbed_count"],
                "rerank": rerank_aggregate,
            }
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        persist_item_diagnostics(output_dir, items)
        return summary
    finally:
        release_generation_memory(model)


def _generation_summary(name: str, items: list[dict[str, Any]], total_seconds: float) -> dict[str, Any]:
    elapsed = [float(item["elapsed_seconds"]) for item in items]
    fallback_count = sum(1 for item in items if item.get("fallback"))
    return {
        "system": name,
        "count": len(items),
        "total_elapsed_seconds": round(total_seconds, 6),
        "mean_elapsed_seconds": round(sum(elapsed) / len(elapsed), 6) if elapsed else None,
        "max_elapsed_seconds": round(max(elapsed), 6) if elapsed else None,
        "fallback_count": fallback_count,
        "items": items,
    }


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "items"}


def _format_score(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "-"


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def collect_score_sources(systems: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {"vqa": set(), "ocr": set(), "aesthetic": set()}
    for payload in systems.values():
        sources = (payload.get("metrics") or {}).get("score_sources") or {}
        for key in merged:
            for value in sources.get(key) or []:
                if value:
                    merged[key].add(str(value))
    return {key: sorted(values) for key, values in merged.items()}


def real_scores_ok(score_sources: dict[str, list[str]]) -> bool:
    for key, expected in REAL_SCORE_SOURCES.items():
        values = score_sources.get(key) or []
        if values != [expected]:
            return False
    return True


def overall_table(systems: dict[str, dict[str, Any]]) -> str:
    headers = (
        "system",
        "count",
        "fail",
        "fallback",
        "mean_final",
        "mean_vqa",
        "mean_aesthetic",
        "mean_ocr_pen",
        "mean_gen_s",
        "eval_s",
    )
    rows: list[tuple[str, ...]] = []
    for name, payload in systems.items():
        metrics = payload.get("metrics") or {}
        generation = payload.get("generation") or {}
        rows.append(
            (
                name,
                str(metrics.get("count", generation.get("count", 0))),
                str(metrics.get("fail_count", 0)),
                str(payload.get("fallback_count", generation.get("fallback_count", 0))),
                _format_score(metrics.get("mean_final")),
                _format_score(metrics.get("mean_vqa")),
                _format_score(metrics.get("mean_aesthetic")),
                _format_score(metrics.get("mean_ocr_penalty")),
                _format_score(generation.get("mean_elapsed_seconds")),
                _format_score(metrics.get("eval_seconds")),
            )
        )
    return _markdown_table(headers, rows)


def category_comparison_table(systems: dict[str, dict[str, Any]]) -> str:
    categories: list[str] = []
    seen: set[str] = set()
    for preferred in CATEGORY_ORDER:
        for payload in systems.values():
            by_category = (payload.get("metrics") or {}).get("by_category") or {}
            if preferred in by_category and preferred not in seen:
                categories.append(preferred)
                seen.add(preferred)
    for payload in systems.values():
        by_category = (payload.get("metrics") or {}).get("by_category") or {}
        for category in by_category:
            if category not in seen:
                categories.append(category)
                seen.add(category)
    if not categories:
        return "_No category breakdown available._"

    headers = ("category",) + tuple(f"{name} mean_final" for name in systems)
    rows: list[tuple[str, ...]] = []
    for category in categories:
        cells = [category]
        for payload in systems.values():
            stats = ((payload.get("metrics") or {}).get("by_category") or {}).get(category) or {}
            cells.append(_format_score(stats.get("mean_final")))
        rows.append(tuple(cells))
    return _markdown_table(headers, rows)


def render_markdown(report: dict[str, Any]) -> str:
    gpu = report.get("gpu") or {}
    sources = report.get("score_sources") or {}
    lines = [
        "# Kaggle full evaluation",
        "",
        f"- Datasets: `{', '.join(report.get('datasets_requested') or [])}`",
        f"- Systems: `{', '.join(report.get('systems') or [])}`",
        f"- Vectorizer: `{report.get('vectorizer')}`",
        f"- Candidates: `{report.get('candidates')}`",
        f"- OCR guard: `{'on' if report.get('ocr_guard') else 'off'}`",
        f"- Metric opt: `{'on' if report.get('metric_opt') else 'off'}`",
        f"- Metric opt raster enhance: `{'on' if report.get('metric_opt_raster_enhance') else 'off'}`",
        f"- Preprocess: `{'on' if report.get('preprocess') else 'off'}`",
        f"- Preprocess-aware rerank: `{'on' if report.get('preprocess_aware_rerank', True) else 'off'}`",
        f"- Dual vectorizer: `{'on' if report.get('dual_vectorizer') else 'off'}`",
        f"- Hybrid LLM SVG: `{'on' if report.get('hybrid_llm_svg') else 'off'}`",
        f"- PaliGemma rerank: `{'on' if report.get('paligemma_rerank') else 'off'}`",
        f"- Weights: `{report.get('weights_dir')}`",
        f"- Limit per dataset: `{report['limit'] if report.get('limit') is not None else 'none'}`",
        "",
        "## GPU / CUDA",
        "",
        "```",
        str(gpu.get("message") or "CUDA: unknown"),
        "```",
        "",
        "## Score source verification",
        "",
        f"- vqa: `{sources.get('vqa')}`",
        f"- ocr: `{sources.get('ocr')}`",
        f"- aesthetic: `{sources.get('aesthetic')}`",
        f"- real_scores: `{'yes' if report.get('real_scores') else 'no'}`",
        "",
    ]
    skipped = report.get("skipped_systems") or {}
    if skipped:
        lines.extend(["Skipped systems:", ""])
        for name, reason in skipped.items():
            lines.append(f"- `{name}`: {reason}")
        lines.append("")

    for dataset_name, dataset in (report.get("datasets") or {}).items():
        lines.extend(
            [
                f"## {dataset.get('label') or dataset_name}",
                "",
                f"- Descriptions: `{dataset.get('descriptions')}`",
                f"- Questions: `{dataset.get('questions')}`",
                f"- Items: `{dataset.get('count')}`",
                "",
                overall_table(dataset.get("systems") or {}),
                "",
                "### Per-category mean_final",
                "",
                category_comparison_table(dataset.get("systems") or {}),
                "",
            ]
        )
        for system_name, payload in (dataset.get("systems") or {}).items():
            metrics = payload.get("metrics") or {}
            by_category = metrics.get("by_category") or {}
            if by_category:
                headers = (
                    "category",
                    "count",
                    "fail",
                    "fallback",
                    "mean_final",
                    "mean_vqa_adj",
                    "mean_aesthetic",
                    "mean_ocr_pen",
                    "mean_svg_bytes",
                    "mean_gen_s",
                )
                rows = []
                ordered = [name for name in CATEGORY_ORDER if name in by_category]
                ordered.extend(name for name in by_category if name not in ordered)
                for category in ordered:
                    stats = by_category[category]
                    rows.append(
                        (
                            str(category),
                            str(stats.get("count", 0)),
                            str(stats.get("fail_count", 0)),
                            str(stats.get("fallback_count", 0)),
                            _format_score(stats.get("mean_final")),
                            _format_score(stats.get("mean_vqa_adj", stats.get("mean_vqa_adjusted"))),
                            _format_score(stats.get("mean_aesthetic")),
                            _format_score(stats.get("mean_ocr_pen", stats.get("mean_ocr_penalty"))),
                            _format_score(stats.get("mean_svg_bytes")),
                            _format_score(stats.get("mean_gen_s")),
                        )
                    )
                lines.extend(
                    [
                        f"#### {system_name} by category",
                        "",
                        _markdown_table(headers, rows),
                        "",
                    ]
                )
            details_for_hits = payload.get("items") or []
            ocr_hits = payload.get("ocr_hits") or format_ocr_hits(details_for_hits)
            lines.extend(
                [
                    f"#### {system_name} OCR hits",
                    "",
                    f"- ocr_hits: `{ocr_hits}`",
                    "",
                ]
            )
            bottom = payload.get("bottom5") or payload.get("worst5") or []
            if bottom:
                worst_headers = (
                    "id",
                    "category",
                    "final",
                    "vqa_adj",
                    "aesthetic",
                    "ocr_pen",
                    "ocr_chars",
                    "ocr_text",
                    "svg_bytes",
                    "description",
                )
                worst_rows = []
                for item in bottom:
                    ocr_pen = item.get("ocr_pen", item.get("ocr_penalty"))
                    show_ocr = isinstance(ocr_pen, (int, float)) and float(ocr_pen) < 1.0
                    worst_rows.append(
                        (
                            str(item.get("id") or ""),
                            str(item.get("category") or ""),
                            _format_score(item.get("final")),
                            _format_score(item.get("vqa_adj", item.get("vqa_adjusted"))),
                            _format_score(item.get("aesthetic")),
                            _format_score(ocr_pen),
                            str(item.get("ocr_chars") if show_ocr and item.get("ocr_chars") is not None else "-"),
                            str(item.get("ocr_text") or "-").replace("|", "/") if show_ocr else "-",
                            str(item.get("svg_bytes") if item.get("svg_bytes") is not None else "-"),
                            str(item.get("description") or "").replace("|", "/"),
                        )
                    )
                lines.extend(
                    [
                        f"#### {system_name} lowest-scoring prompts",
                        "",
                        _markdown_table(worst_headers, worst_rows),
                        "",
                    ]
                )
    return "\n".join(lines).rstrip() + "\n"


def resolve_run_datasets(
    args: argparse.Namespace,
    repo_root: Path,
) -> list[dict[str, Any]]:
    descriptions_override = args.descriptions or getattr(args, "train_csv", None)
    questions_override = args.questions or getattr(args, "questions_csv", None)
    if descriptions_override:
        descriptions = Path(descriptions_override).expanduser().resolve()
        questions = Path(questions_override).expanduser().resolve() if questions_override else None
        return [
            {
                "name": "custom",
                "label": "Custom dataset",
                "descriptions": descriptions,
                "questions": questions,
            }
        ]

    dataset_names = getattr(args, "dataset", None) or args.datasets
    names = parse_csv_names(dataset_names, DATASETS, "dataset")
    resolved: list[dict[str, Any]] = []
    for name in names:
        spec = DATASETS[name]
        descriptions = resolve_dataset_file(repo_root, spec["descriptions"])
        questions = resolve_dataset_file(repo_root, spec["questions"])
        if descriptions is None or not descriptions.is_file():
            raise SystemExit(
                f"Could not find descriptions for dataset {name!r}. "
                "Looked under the repo data/ tree and /kaggle/input."
            )
        resolved.append(
            {
                "name": name,
                "label": spec["label"],
                "descriptions": descriptions,
                "questions": questions,
            }
        )
    return resolved


def apply_smoke_defaults(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    if args.systems is None:
        args.systems = ",".join(SMOKE_SYSTEMS)
    if args.limit is None:
        args.limit = 1
    args.require_real_scores = False
    args.require_cuda = False


def resolve_generated_dir(
    output_dir: Path,
    dataset_name: str,
    system: str,
    results_from: str | None,
) -> Path:
    candidates: list[Path] = []
    if results_from:
        root = Path(results_from).expanduser().resolve()
        candidates.extend(
            [
                root / dataset_name / system,
                root / system,
                root,
            ]
        )
    candidates.append(output_dir / dataset_name / system)
    for candidate in candidates:
        if (candidate / "summary.json").is_file() or any(candidate.glob("*.svg")):
            return candidate
    return output_dir / dataset_name / system


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def enrich_category_breakdown(
    metrics: dict[str, Any],
    details: list[dict[str, Any]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    """Add Round 2 category fields without dropping the existing score schema."""
    by_category = dict(metrics.get("by_category") or {})
    generation_items = {
        str(item.get("id")): item
        for item in (generation.get("items") or [])
        if isinstance(item, dict) and item.get("id") is not None
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in details:
        category = str(item.get("category") or "").strip() or "uncategorized"
        grouped.setdefault(category, []).append(item)

    enriched: dict[str, Any] = {}
    categories = list(CATEGORY_ORDER) + [name for name in grouped if name not in CATEGORY_ORDER]
    categories.extend(name for name in by_category if name not in categories)
    for category in categories:
        stats = dict(by_category.get(category) or {})
        items = grouped.get(category) or []
        if not stats and not items:
            continue
        svg_bytes: list[float] = []
        gen_seconds: list[float] = []
        fallback_count = 0
        for item in items:
            item_id = str(item.get("id") or "")
            generated = generation_items.get(item_id) or {}
            raw_bytes = item.get("svg_bytes", generated.get("bytes"))
            if isinstance(raw_bytes, (int, float)):
                svg_bytes.append(float(raw_bytes))
            elapsed = item.get("elapsed_seconds", generated.get("elapsed_seconds"))
            if isinstance(elapsed, (int, float)):
                gen_seconds.append(float(elapsed))
            if generated.get("fallback"):
                fallback_count += 1
        stats.setdefault("count", len(items))
        stats.setdefault("fail_count", 0)
        stats.setdefault("mean_final", 0.0)
        stats["mean_vqa_adj"] = stats.get("mean_vqa_adjusted", stats.get("mean_vqa_adj"))
        stats["mean_ocr_pen"] = stats.get("mean_ocr_penalty", stats.get("mean_ocr_pen"))
        stats["mean_svg_bytes"] = _mean(svg_bytes)
        stats["mean_gen_s"] = _mean(gen_seconds)
        stats["fallback_count"] = fallback_count
        enriched[category] = stats
    metrics = dict(metrics)
    metrics["by_category"] = enriched
    return metrics


def _ocr_penalty_of(item: dict[str, Any]) -> float | None:
    raw = item.get("ocr_penalty", item.get("ocr_pen"))
    if isinstance(raw, (int, float)):
        return float(raw)
    return None


def _ocr_text_of(item: dict[str, Any]) -> str:
    for key in ("ocr_text", "detected_text", "text"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def recover_ocr_diagnostics(
    item: dict[str, Any],
    weights_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fill OCR text / character counts when the penalty shows detected glyphs."""
    enriched = dict(item)
    penalty = _ocr_penalty_of(enriched)
    chars = enriched.get("ocr_chars", enriched.get("detected_chars"))
    text = _ocr_text_of(enriched)
    if penalty is None or penalty >= 1.0:
        if chars is not None:
            enriched["ocr_chars"] = chars
        return enriched

    if not text:
        png_candidates: list[Path] = []
        svg_path = enriched.get("svg_path")
        if svg_path:
            svg = Path(str(svg_path))
            png_candidates.extend([svg.with_suffix(".png"), svg.parent / f"{svg.stem}.png"])
        apply_preprocess = bool(enriched.get("apply_preprocess"))
        for png in png_candidates:
            if not png.is_file():
                continue
            try:
                from PIL import Image
                from picgen.eval.ocr import detect_text
                from picgen.eval.preprocess import preprocess_image

                image = Image.open(png)
                if apply_preprocess:
                    image = preprocess_image(image)
                detection = detect_text(image, weights_dir=weights_dir)
            except Exception:
                continue
            detected = detection.get("text") or ""
            if detected:
                text = str(detected)
            if chars is None and detection.get("detected_chars") is not None:
                chars = detection.get("detected_chars")
            if text:
                break

    if chars is not None:
        try:
            enriched["ocr_chars"] = int(chars)
        except (TypeError, ValueError):
            enriched["ocr_chars"] = chars
    enriched["ocr_text"] = text
    return enriched


def enrich_ocr_diagnostics(
    details: list[dict[str, Any]],
    weights_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    return [recover_ocr_diagnostics(item, weights_dir=weights_dir) for item in details]


def persist_item_diagnostics(eval_dir: Path, details: list[dict[str, Any]]) -> None:
    """Rewrite per-item JSON so OCR text / counts are available after scoring."""
    if not details:
        return
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    items_dir = eval_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    for item in details:
        item_id = item.get("id")
        if item_id is None:
            continue
        (items_dir / f"{item_id}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")


def bottom_scoring_prompts(details: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(
        details,
        key=lambda item: (
            float(item.get("final") or 0.0),
            str(item.get("id") or ""),
        ),
    )
    worst: list[dict[str, Any]] = []
    for item in ranked[: max(0, int(limit))]:
        payload = {
            "id": item.get("id"),
            "category": item.get("category") or "",
            "final": item.get("final"),
            "vqa_adj": item.get("vqa_adjusted", item.get("vqa_adj")),
            "aesthetic": item.get("aesthetic"),
            "ocr_pen": item.get("ocr_penalty", item.get("ocr_pen")),
            "svg_bytes": item.get("svg_bytes"),
            "description": item.get("description") or "",
        }
        penalty = _ocr_penalty_of(item)
        if penalty is not None and penalty < 1.0:
            if item.get("ocr_chars") is not None:
                payload["ocr_chars"] = item.get("ocr_chars")
            text = _ocr_text_of(item)
            if text:
                payload["ocr_text"] = text
            elif item.get("ocr_chars") is not None:
                payload["ocr_text"] = ""
        worst.append(payload)
    return worst


def generation_fallback_count(generation: dict[str, Any], system: str) -> int:
    if isinstance(generation.get("fallback_count"), int):
        return int(generation["fallback_count"])
    items = generation.get("items") or []
    if system == "default_svg":
        return 0
    return sum(1 for item in items if isinstance(item, dict) and item.get("fallback"))


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    configure_eval_logging()
    enable_offline_mode()
    os.environ.setdefault("PICGEN_OFFLINE", "1")
    apply_smoke_defaults(args)

    repo_root = resolve_repo_root()
    weights_dir = resolve_weights_dir(args.weights_dir, repo_root)
    output_dir = resolve_output_dir(args.output, repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PICGEN_WEIGHTS"] = str(weights_dir)

    gpu = describe_gpu()
    print_gpu_report(gpu)
    if args.require_cuda and not gpu.get("cuda_available"):
        raise SystemExit("CUDA is required for this run but is unavailable.")

    requested = parse_csv_names(args.systems, DEFAULT_SYSTEMS, "system") if args.systems else list(DEFAULT_SYSTEMS)
    skip_generate = bool(args.skip_generate or getattr(args, "results_from", None))
    if skip_generate:
        systems, skipped = list(requested), {}
    else:
        systems, skipped = available_systems(weights_dir, requested)
    if not systems:
        raise SystemExit("No runnable systems. default_svg and template should always be available.")

    datasets = resolve_run_datasets(args, repo_root)
    report: dict[str, Any] = {
        "datasets_requested": [item["name"] for item in datasets],
        "systems": systems,
        "skipped_systems": skipped,
        "vectorizer": args.vectorizer,
        "candidates": args.candidates,
        "ocr_guard": bool(args.ocr_guard),
        "metric_opt": bool(args.metric_opt),
        "metric_opt_raster_enhance": bool(getattr(args, "metric_opt_raster_enhance", False)),
        "preprocess": bool(args.preprocess),
        "preprocess_aware_rerank": bool(getattr(args, "preprocess_aware_rerank", True)),
        "dual_vectorizer": bool(getattr(args, "dual_vectorizer", False)),
        "hybrid_llm_svg": bool(getattr(args, "hybrid_llm_svg", False)),
        "paligemma_rerank": bool(getattr(args, "paligemma_rerank", False)),
        "aesthetic_weight": getattr(args, "aesthetic_weight", None),
        "alignment_weight": getattr(args, "alignment_weight", None),
        "ocr_weight": getattr(args, "ocr_weight", None),
        "time_budget_s": getattr(args, "time_budget_s", None),
        "early_stop_score": getattr(args, "early_stop_score", None),
        "steps": getattr(args, "steps", None),
        "guidance_scale": getattr(args, "guidance_scale", None),
        "weights_dir": str(weights_dir),
        "output_dir": str(output_dir),
        "limit": args.limit,
        "smoke": bool(args.smoke),
        "dry_run": bool(args.dry_run),
        "skip_generate": bool(args.skip_generate or getattr(args, "results_from", None)),
        "skip_score": bool(getattr(args, "skip_score", False)),
        "score_both_preprocess": bool(getattr(args, "score_both_preprocess", False)),
        "timeout": float(args.timeout),
        "gpu": gpu,
        "repo_root": str(repo_root),
        "kaggle": is_kaggle(),
        "datasets": {},
        "score_sources": {"vqa": [], "ocr": [], "aesthetic": []},
        "real_scores": False,
    }

    print(f"Repo root: {repo_root}")
    print(f"PICGEN_WEIGHTS: {weights_dir}")
    print(f"Output: {output_dir}")
    print(f"Systems: {', '.join(systems)}")
    if skipped:
        for name, reason in skipped.items():
            print(f"Skipping {name}: {reason}")

    if args.dry_run:
        for dataset in datasets:
            print(
                f"Dataset {dataset['name']}: descriptions={dataset['descriptions']} "
                f"questions={dataset['questions']}"
            )
        markdown_path = output_dir / "kaggle_eval_report.md"
        json_path = output_dir / "kaggle_eval_report.json"
        report["markdown_path"] = str(markdown_path)
        report["json_path"] = str(json_path)
        markdown_path.write_text(render_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Dry run wrote {markdown_path}")
        print(f"Dry run wrote {json_path}")
        return report

    skip_score = bool(getattr(args, "skip_score", False))
    merged_sources: dict[str, set[str]] = {"vqa": set(), "ocr": set(), "aesthetic": set()}
    for dataset in datasets:
        rows = load_descriptions(dataset["descriptions"])
        if args.limit is not None:
            rows = rows[: max(0, int(args.limit))]
        subset_csv = write_subset_csv(rows, output_dir / "inputs" / f"{dataset['name']}.csv")
        questions_path = dataset["questions"] if dataset["questions"] and Path(dataset["questions"]).exists() else None
        resolved_questions = resolve_questions_path(questions_path, dataset["descriptions"])
        questions_by_id = load_questions(resolved_questions) if resolved_questions else {}

        generated: dict[str, dict[str, Any]] = {}
        for system in systems:
            results_dir = resolve_generated_dir(
                output_dir,
                dataset["name"],
                system,
                getattr(args, "results_from", None),
            )
            try:
                if skip_generate and (
                    (results_dir / "summary.json").exists() or any(results_dir.glob("*.svg"))
                ):
                    if (results_dir / "summary.json").exists():
                        generation = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
                    else:
                        generation = _generation_summary(system, [], 0.0)
                elif system == "default_svg":
                    generation = generate_default_svg(rows, output_dir / dataset["name"] / system)
                    results_dir = output_dir / dataset["name"] / system
                else:
                    generation = generate_system_svg(
                        rows,
                        output_dir / dataset["name"] / system,
                        system=system,
                        args=args,
                        weights_dir=weights_dir,
                        questions_by_id=questions_by_id,
                    )
                    results_dir = output_dir / dataset["name"] / system
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep remaining backends running
                print(f"Generation failed for {system}: {exc}")
                generation = _generation_summary(system, [], 0.0)
                generation["error"] = str(exc)
                generation["status"] = "FAILED"
                results_dir = output_dir / dataset["name"] / system
            generated[system] = {"generation": generation, "results_dir": results_dir}
            release_generation_memory()
            # Keep the shared PaliGemma singleton loaded between generation
            # rerank and official scoring so Kaggle does not cold-load 10B twice.
            if not skip_score and not bool(getattr(args, "paligemma_rerank", False)):
                release_between_backends()

        # Drop generation models before loading PaliGemma 2 10B + CLIP.
        release_generation_memory()

        systems_payload: dict[str, Any] = {}
        if not skip_score:
            try:
                # Touch the shared loader so OCR and VQA reuse one GPU-aware instance.
                load_paligemma(str(weights_dir))
            except Exception as exc:  # noqa: BLE001 - scoring can still fall back
                print(f"PaliGemma preload failed: {exc}")
        try:
            for system in systems:
                generation = generated[system]["generation"]
                results_dir = generated[system]["results_dir"]
                fallback_count = generation_fallback_count(generation, system)
                payload: dict[str, Any] = {
                    "generation": {
                        key: generation.get(key)
                        for key in (
                            "system",
                            "count",
                            "total_elapsed_seconds",
                            "mean_elapsed_seconds",
                            "max_elapsed_seconds",
                            "resolved_backend",
                            "fallback_count",
                            "status",
                            "error",
                        )
                    },
                    "fallback_count": fallback_count,
                    "metrics": {},
                    "bottom5": [],
                    "worst5": [],
                    "items": [],
                    "status": generation.get("status") or "OK",
                    "rerank": generation.get("rerank") or aggregate_rerank_stats(generation.get("items") or []),
                    "paligemma_rerank_loaded_count": generation.get("paligemma_rerank_loaded_count"),
                    "clip_rerank_loaded_count": generation.get("clip_rerank_loaded_count"),
                    "ocr_sources": generation.get("ocr_sources") or [],
                    "perturbed_count": generation.get("perturbed_count"),
                }
                if skip_score:
                    systems_payload[system] = payload
                    release_generation_memory()
                    continue
                try:
                    score_both = bool(getattr(args, "score_both_preprocess", False))
                    preprocess_modes = (False, True) if score_both else (bool(args.preprocess),)
                    last_metrics: dict[str, Any] = {}
                    last_details: list[dict[str, Any]] = []
                    last_worst: list[dict[str, Any]] = []
                    last_hits = 0
                    last_total = 0
                    last_rerank: dict[str, Any] = {}
                    for apply_preprocess in preprocess_modes:
                        suffix = "preon" if apply_preprocess else "preoff"
                        eval_dir = output_dir / dataset["name"] / (
                            f"{system}_eval_{suffix}" if score_both else f"{system}_eval"
                        )
                        scored = score_results_dir(
                            results_dir=results_dir,
                            descriptions_csv=subset_csv,
                            questions_path=resolved_questions,
                            output_dir=eval_dir,
                            weights_dir=str(weights_dir),
                            apply_preprocess=bool(apply_preprocess),
                        )
                        details = enrich_ocr_diagnostics(list(scored.get("items") or []), weights_dir=weights_dir)
                        details = merge_generation_rerank_into_details(details, generation)
                        persist_item_diagnostics(eval_dir, details)
                        rerank_aggregate = aggregate_rerank_stats(details)
                        persist_rerank_summary(eval_dir, rerank_aggregate)
                        persist_rerank_summary(results_dir, rerank_aggregate)
                        metrics = enrich_category_breakdown(compact_metrics(scored), details, generation)
                        hits, total = count_ocr_hits(details)
                        metrics["ocr_hit_count"] = hits
                        metrics["ocr_hit_total"] = total
                        metrics["ocr_hits"] = f"{hits}/{total}"
                        worst = bottom_scoring_prompts(details, limit=5)
                        if score_both:
                            payload[f"metrics_{suffix}"] = metrics
                            payload[f"items_{suffix}"] = details
                            payload[f"ocr_hits_{suffix}"] = f"{hits}/{total}"
                            payload[f"bottom5_{suffix}"] = worst
                        last_metrics = metrics
                        last_details = details
                        last_worst = worst
                        last_hits = hits
                        last_total = total
                        last_rerank = rerank_aggregate
                        sources = metrics.get("score_sources") or {}
                        for key in merged_sources:
                            for value in sources.get(key) or []:
                                if value:
                                    merged_sources[key].add(str(value))
                    if score_both:
                        default_eval = output_dir / dataset["name"] / f"{system}_eval"
                        on_eval = output_dir / dataset["name"] / f"{system}_eval_preon"
                        if on_eval.is_dir():
                            default_eval.mkdir(parents=True, exist_ok=True)
                            for child in on_eval.iterdir():
                                target = default_eval / child.name
                                if child.is_dir():
                                    if target.exists():
                                        shutil.rmtree(target)
                                    shutil.copytree(child, target)
                                else:
                                    shutil.copy2(child, target)
                    payload["metrics"] = last_metrics
                    payload["bottom5"] = last_worst
                    payload["worst5"] = last_worst
                    payload["items"] = last_details
                    payload["ocr_hits"] = f"{last_hits}/{last_total}"
                    payload["ocr_hit_count"] = last_hits
                    payload["ocr_hit_total"] = last_total
                    payload["rerank"] = last_rerank
                    payload["paligemma_rerank_loaded_count"] = last_rerank.get("paligemma_rerank_loaded_count")
                    payload["clip_rerank_loaded_count"] = last_rerank.get("clip_rerank_loaded_count")
                    payload["ocr_sources"] = last_rerank.get("ocr_sources") or []
                    payload["perturbed_count"] = last_rerank.get("perturbed_count")
                except Exception as exc:  # noqa: BLE001 - record failure, keep the report
                    print(f"Scoring failed for {system}: {exc}")
                    payload["status"] = "FAILED"
                    payload["error"] = str(exc)
                systems_payload[system] = payload
                gc.collect()
                _empty_cuda_cache()
        finally:
            if not skip_score:
                release_scoring_memory()
            release_between_backends()

        report["datasets"][dataset["name"]] = {
            "label": dataset["label"],
            "descriptions": str(dataset["descriptions"]),
            "questions": str(resolved_questions) if resolved_questions else None,
            "count": len(rows),
            "systems": systems_payload,
            "score_sources": collect_score_sources(systems_payload),
            "fallback_count": sum(
                int((payload or {}).get("fallback_count") or 0) for payload in systems_payload.values()
            ),
        }

    report["score_sources"] = {key: sorted(values) for key, values in merged_sources.items()}
    report["real_scores"] = real_scores_ok(report["score_sources"]) if not skip_score else False
    report["fallback_count"] = sum(
        int((dataset or {}).get("fallback_count") or 0) for dataset in (report.get("datasets") or {}).values()
    )
    rerank_items: list[dict[str, Any]] = []
    ocr_hit_count = 0
    ocr_hit_total = 0
    for dataset in (report.get("datasets") or {}).values():
        for payload in (dataset.get("systems") or {}).values():
            items = payload.get("items") or []
            rerank_items.extend(item for item in items if isinstance(item, dict))
            hits, total = count_ocr_hits(items)
            ocr_hit_count += hits
            ocr_hit_total += total
            if items and not payload.get("ocr_hits"):
                payload["ocr_hits"] = f"{hits}/{total}"
                payload["ocr_hit_count"] = hits
                payload["ocr_hit_total"] = total
    report["rerank"] = aggregate_rerank_stats(rerank_items)
    report["paligemma_rerank_loaded_count"] = report["rerank"]["paligemma_rerank_loaded_count"]
    report["clip_rerank_loaded_count"] = report["rerank"]["clip_rerank_loaded_count"]
    report["ocr_sources"] = report["rerank"]["ocr_sources"]
    report["perturbed_count"] = report["rerank"]["perturbed_count"]
    report["ocr_hit_count"] = ocr_hit_count
    report["ocr_hit_total"] = ocr_hit_total
    report["ocr_hits"] = f"{ocr_hit_count}/{ocr_hit_total}"
    persist_rerank_summary(output_dir, report["rerank"])

    markdown_path = output_dir / "kaggle_eval_report.md"
    json_path = output_dir / "kaggle_eval_report.json"
    report["markdown_path"] = str(markdown_path)
    report["json_path"] = str(json_path)
    markdown = render_markdown(report)
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    print(markdown)
    print(f"Wrote {markdown_path}")
    print(f"Wrote {json_path}")
    print("score_sources:")
    print(f"  vqa: {report['score_sources'].get('vqa')}")
    print(f"  ocr: {report['score_sources'].get('ocr')}")
    print(f"  aesthetic: {report['score_sources'].get('aesthetic')}")

    if args.require_real_scores and not skip_score and not report["real_scores"]:
        raise SystemExit(
            "Real score sources were required. Expected "
            "vqa: ['paligemma'], ocr: ['paligemma'], aesthetic: ['clip']. "
            f"Got {report['score_sources']}"
        )
    return report


def main(argv: list[str] | None = None) -> None:
    configure_eval_logging()
    args = parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
