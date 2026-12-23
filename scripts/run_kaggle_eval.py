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
import json
import os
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
from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model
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
}

DIFFUSION_SYSTEMS = {
    "sd-turbo": ("sd-turbo", "sd_turbo", "stabilityai-sd-turbo"),
    "sdxl-turbo": ("sdxl-turbo", "sdxl_turbo", "stabilityai-sdxl-turbo"),
    "SSD-1B": ("SSD-1B", "ssd-1b", "ssd_1b", "segmind-SSD-1B", "segmind-ssd-1b"),
}

DEFAULT_SYSTEMS = ("default_svg", "template", "sd-turbo", "sdxl-turbo", "SSD-1B")
SMOKE_SYSTEMS = ("default_svg", "template")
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

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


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
        help="Comma-separated dataset names: official,val",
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
        "--preprocess",
        action="store_true",
        help="Score with official-style image preprocessing",
    )
    parser.add_argument("--weights-dir", default=None, help="Local weights root (PICGEN_WEIGHTS)")
    parser.add_argument("--output", default=None, help="Directory for the Markdown/JSON report")
    parser.add_argument("--timeout", type=float, default=240.0)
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
    return parser.parse_args(argv)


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
                "svg_path": str(svg_path),
                "bytes": len(DEFAULT_SVG.encode("utf-8")),
                "elapsed_seconds": round(elapsed, 6),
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
    }
    if system == "template":
        model = Model(backend="template", **model_kwargs)
    else:
        snapshot = find_named_snapshot(weights_dir, system)
        if snapshot is None:
            raise FileNotFoundError(f"Diffusion snapshot for {system} not found under {weights_dir}")
        model_kwargs["weights_dir"] = str(snapshot)
        if args.ocr_guard:
            model_kwargs["ocr_guard"] = True
        if args.metric_opt:
            model_kwargs["metric_opt"] = True
        model = Model(backend="diffusion", **model_kwargs)

    items: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in rows:
        item_started = time.perf_counter()
        item_questions = questions_by_id.get(row["id"]) or questions_by_id.get("") or None
        svg = model.predict(row["description"], questions=item_questions)
        elapsed = time.perf_counter() - item_started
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
                "svg_path": str(svg_path),
                "bytes": len(svg.encode("utf-8")),
                "elapsed_seconds": round(elapsed, 6),
            }
        )
    summary = _generation_summary(system, items, time.perf_counter() - started)
    summary["resolved_backend"] = model.backend_name
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _generation_summary(name: str, items: list[dict[str, Any]], total_seconds: float) -> dict[str, Any]:
    elapsed = [float(item["elapsed_seconds"]) for item in items]
    return {
        "system": name,
        "count": len(items),
        "total_elapsed_seconds": round(total_seconds, 6),
        "mean_elapsed_seconds": round(sum(elapsed) / len(elapsed), 6) if elapsed else None,
        "max_elapsed_seconds": round(max(elapsed), 6) if elapsed else None,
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
        "mean_final",
        "mean_vqa",
        "mean_aesthetic",
        "mean_ocr_pen",
        "mean_gen_s",
        "eval_s",
    )
    rows: list[tuple[str, ...]] = []
    for name, payload in systems.items():
        metrics = payload["metrics"]
        generation = payload["generation"]
        rows.append(
            (
                name,
                str(metrics.get("count", 0)),
                str(metrics.get("fail_count", 0)),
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
        f"- Preprocess: `{'on' if report.get('preprocess') else 'off'}`",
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
            if not by_category:
                continue
            headers = (
                "category",
                "count",
                "fail",
                "mean_final",
                "mean_vqa",
                "mean_aesthetic",
                "mean_ocr_pen",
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
                        _format_score(stats.get("mean_final")),
                        _format_score(stats.get("mean_vqa")),
                        _format_score(stats.get("mean_aesthetic")),
                        _format_score(stats.get("mean_ocr_penalty")),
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
    return "\n".join(lines).rstrip() + "\n"


def resolve_run_datasets(
    args: argparse.Namespace,
    repo_root: Path,
) -> list[dict[str, Any]]:
    if args.descriptions:
        descriptions = Path(args.descriptions).expanduser().resolve()
        questions = Path(args.questions).expanduser().resolve() if args.questions else None
        return [
            {
                "name": "custom",
                "label": "Custom dataset",
                "descriptions": descriptions,
                "questions": questions,
            }
        ]

    names = parse_csv_names(args.datasets, DATASETS, "dataset")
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


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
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
        "preprocess": bool(args.preprocess),
        "weights_dir": str(weights_dir),
        "output_dir": str(output_dir),
        "limit": args.limit,
        "smoke": bool(args.smoke),
        "dry_run": bool(args.dry_run),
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

    merged_sources: dict[str, set[str]] = {"vqa": set(), "ocr": set(), "aesthetic": set()}
    for dataset in datasets:
        rows = load_descriptions(dataset["descriptions"])
        if args.limit is not None:
            rows = rows[: max(0, int(args.limit))]
        subset_csv = write_subset_csv(rows, output_dir / "inputs" / f"{dataset['name']}.csv")
        questions_path = dataset["questions"] if dataset["questions"] and Path(dataset["questions"]).exists() else None
        resolved_questions = resolve_questions_path(questions_path, dataset["descriptions"])
        questions_by_id = load_questions(resolved_questions) if resolved_questions else {}

        systems_payload: dict[str, Any] = {}
        for system in systems:
            results_dir = output_dir / dataset["name"] / system
            if args.skip_generate and (results_dir / "summary.json").exists():
                generation = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
            elif system == "default_svg":
                generation = generate_default_svg(rows, results_dir)
            else:
                generation = generate_system_svg(
                    rows,
                    results_dir,
                    system=system,
                    args=args,
                    weights_dir=weights_dir,
                    questions_by_id=questions_by_id,
                )
            metrics = compact_metrics(
                score_results_dir(
                    results_dir=results_dir,
                    descriptions_csv=subset_csv,
                    questions_path=resolved_questions,
                    output_dir=output_dir / dataset["name"] / f"{system}_eval",
                    weights_dir=str(weights_dir),
                    apply_preprocess=bool(args.preprocess),
                )
            )
            systems_payload[system] = {
                "generation": {
                    key: generation.get(key)
                    for key in (
                        "system",
                        "count",
                        "total_elapsed_seconds",
                        "mean_elapsed_seconds",
                        "max_elapsed_seconds",
                        "resolved_backend",
                    )
                },
                "metrics": metrics,
            }
            sources = metrics.get("score_sources") or {}
            for key in merged_sources:
                for value in sources.get(key) or []:
                    if value:
                        merged_sources[key].add(str(value))

        report["datasets"][dataset["name"]] = {
            "label": dataset["label"],
            "descriptions": str(dataset["descriptions"]),
            "questions": str(resolved_questions) if resolved_questions else None,
            "count": len(rows),
            "systems": systems_payload,
            "score_sources": collect_score_sources(systems_payload),
        }

    report["score_sources"] = {key: sorted(values) for key, values in merged_sources.items()}
    report["real_scores"] = real_scores_ok(report["score_sources"])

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

    if args.require_real_scores and not report["real_scores"]:
        raise SystemExit(
            "Real score sources were required. Expected "
            "vqa: ['paligemma'], ocr: ['paligemma'], aesthetic: ['clip']. "
            f"Got {report['score_sources']}"
        )
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
