#!/usr/bin/env python3
"""Run a named Phase 9/11 ablation matrix and write Markdown + JSON reports.

Every experiment is recorded, including failed or timed-out configs and the
exact error reason, so later runs can avoid repeating the same dead ends.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.eval.preprocess import DEFAULT_PREPROCESS_CONFIG
from picgen.eval.score import load_descriptions, score_results_dir
from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model
from picgen.postprocess.metric_opt import MetricOptConfig, apply_metric_opt
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg

DEFAULT_MARKDOWN = ROOT / "outputs" / "eval" / "ablation_report.md"
SCORE_KEYS = (
    "mean_final",
    "mean_vqa",
    "mean_aesthetic",
    "mean_ocr_penalty",
)
DATASETS = {
    "official": {
        "label": "Official 15",
        "descriptions": ROOT / "data" / "official" / "train.csv",
        "questions": ROOT / "data" / "official" / "questions.csv",
    },
    "val": {
        "label": "Validation 80",
        "descriptions": ROOT / "data" / "val" / "descriptions.csv",
        "questions": ROOT / "data" / "val" / "questions.csv",
    },
}
COMPARISON_HEADERS = (
    "config",
    "status",
    "backend",
    "vectorizer",
    "candidates",
    "ocr_guard",
    "metric_opt",
    "mean_final",
    "mean_vqa",
    "mean_aesthetic",
    "mean_ocr_penalty",
    "fail_count",
    "mean_bytes",
    "mean_gen_s",
    "score_sources",
)
PRESETS: dict[str, dict[str, Any]] = {
    "default_svg": {
        "name": "default_svg",
        "backend": "default_svg",
        "vectorizer": None,
        "candidates": None,
        "ocr_guard": False,
        "metric_opt": False,
    },
    "template": {
        "name": "template",
        "backend": "template",
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": False,
        "metric_opt": False,
    },
    "template_ocr_guard": {
        "name": "template_ocr_guard",
        "backend": "template",
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": True,
        "metric_opt": False,
    },
    "template_metric_opt": {
        "name": "template_metric_opt",
        "backend": "template",
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": False,
        "metric_opt": True,
    },
    "template_ocr_metric": {
        "name": "template_ocr_metric",
        "backend": "template",
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": True,
        "metric_opt": True,
    },
    "diffusion": {
        "name": "diffusion",
        "backend": "diffusion",
        "vectorizer": "opencv",
        "candidates": DEFAULT_DIFFUSION_CANDIDATES,
        "ocr_guard": False,
        "metric_opt": False,
    },
    "diffusion_vtracer": {
        "name": "diffusion_vtracer",
        "backend": "diffusion",
        "vectorizer": "vtracer",
        "candidates": DEFAULT_DIFFUSION_CANDIDATES,
        "ocr_guard": False,
        "metric_opt": False,
    },
    "diffusion_ocr_guard": {
        "name": "diffusion_ocr_guard",
        "backend": "diffusion",
        "vectorizer": "opencv",
        "candidates": DEFAULT_DIFFUSION_CANDIDATES,
        "ocr_guard": True,
        "metric_opt": False,
    },
    "diffusion_metric_opt": {
        "name": "diffusion_metric_opt",
        "backend": "diffusion",
        "vectorizer": "opencv",
        "candidates": DEFAULT_DIFFUSION_CANDIDATES,
        "ocr_guard": False,
        "metric_opt": True,
    },
    "diffusion_ocr_metric": {
        "name": "diffusion_ocr_metric",
        "backend": "diffusion",
        "vectorizer": "opencv",
        "candidates": DEFAULT_DIFFUSION_CANDIDATES,
        "ocr_guard": True,
        "metric_opt": True,
    },
    "llm": {
        "name": "llm",
        "backend": "llm",
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": False,
        "metric_opt": False,
    },
}
PRESET_GROUPS: dict[str, tuple[str, ...]] = {
    "default": (
        "default_svg",
        "template",
        "template_ocr_guard",
        "template_metric_opt",
    ),
    "phase9": (
        "default_svg",
        "template",
        "diffusion",
        "diffusion_vtracer",
        "llm",
    ),
    "phase11": (
        "template",
        "template_ocr_guard",
        "template_metric_opt",
        "template_ocr_metric",
        "diffusion",
        "diffusion_ocr_guard",
        "diffusion_metric_opt",
        "diffusion_ocr_metric",
    ),
    "full": (
        "default_svg",
        "template",
        "template_ocr_guard",
        "template_metric_opt",
        "template_ocr_metric",
        "diffusion",
        "diffusion_vtracer",
        "diffusion_ocr_guard",
        "diffusion_metric_opt",
        "diffusion_ocr_metric",
        "llm",
    ),
}


class ExperimentTimeout(TimeoutError):
    """Raised when an experiment exceeds its wall-clock budget."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Phase 9/11 ablation matrix on official and/or validation sets. "
            "Failed and timed-out experiments are kept in the report with their error reason."
        )
    )
    parser.add_argument(
        "--configs",
        default="default",
        help=(
            "Preset group (default, phase9, phase11, full), comma-separated preset names, "
            "a JSON list, or a path to a JSON config file"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_MARKDOWN),
        help="Markdown report path, or a directory that will contain ablation_report.md",
    )
    parser.add_argument("--weights-dir", default=None, help="Optional local weights directory")
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-item generation timeout in seconds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_DIFFUSION_CANDIDATES,
        help="Default candidate count when a config does not set candidates",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on items per dataset, useful for smoke tests",
    )
    parser.add_argument(
        "--datasets",
        default="official,val",
        help="Comma-separated dataset names: official,val",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Score with official-style preprocessing",
    )
    return parser.parse_args(argv)


def resolve_report_paths(output: str | Path) -> tuple[Path, Path, Path]:
    path = Path(output)
    if path.suffix.lower() == ".md":
        markdown_path = path
        work_dir = path.parent
    else:
        work_dir = path
        markdown_path = work_dir / "ablation_report.md"
    json_path = markdown_path.with_suffix(".json")
    return markdown_path, json_path, work_dir


def parse_dataset_names(raw: str) -> list[str]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name not in DATASETS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {', '.join(unknown)}")
    if not names:
        raise SystemExit("Provide at least one dataset name")
    return names


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Cannot interpret boolean value: {value!r}")


def normalize_config(raw: Any, default_candidates: int) -> dict[str, Any]:
    if isinstance(raw, str):
        name = raw.strip()
        if name not in PRESETS:
            raise SystemExit(f"Unknown preset: {name}")
        payload = dict(PRESETS[name])
    elif isinstance(raw, dict):
        payload = dict(raw)
    else:
        raise SystemExit(f"Config entries must be preset names or objects, got {type(raw).__name__}")

    name = str(payload.get("name") or payload.get("backend") or "").strip()
    if not name:
        raise SystemExit("Each config needs a name")
    backend = str(payload.get("backend") or name).strip()
    if backend in PRESETS and "backend" not in payload and name in PRESETS:
        backend = str(PRESETS[name]["backend"])

    vectorizer = payload.get("vectorizer", PRESETS.get(name, {}).get("vectorizer", "opencv"))
    candidates = payload.get("candidates", PRESETS.get(name, {}).get("candidates", default_candidates))
    if backend == "default_svg":
        vectorizer = None
        candidates = None
    elif candidates is None:
        candidates = default_candidates

    config = {
        "name": name,
        "backend": backend,
        "vectorizer": None if vectorizer in {None, ""} else str(vectorizer),
        "candidates": None if candidates is None else max(1, int(candidates)),
        "ocr_guard": payload.get("ocr_guard", False),
        "metric_opt": payload.get("metric_opt", False),
        "timeout": payload.get("timeout"),
        "seed": payload.get("seed"),
        "simulate_error": payload.get("simulate_error"),
        "simulate_timeout": payload.get("simulate_timeout"),
    }
    return config


def parse_configs(raw: str, default_candidates: int) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        raise SystemExit("Provide at least one config")

    loaded: Any
    path = Path(text)
    if path.exists() and path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
    elif text[:1] in {"[", "{"}:
        loaded = json.loads(text)
    elif text in PRESET_GROUPS:
        loaded = list(PRESET_GROUPS[text])
    else:
        loaded = [part.strip() for part in text.split(",") if part.strip()]

    if isinstance(loaded, dict):
        if "configs" in loaded:
            loaded = loaded["configs"]
        else:
            loaded = [loaded]
    if not isinstance(loaded, list) or not loaded:
        raise SystemExit("Configs must be a non-empty list")

    configs = [normalize_config(item, default_candidates) for item in loaded]
    names = [item["name"] for item in configs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SystemExit(f"Duplicate config name(s): {', '.join(duplicates)}")
    return configs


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


def _ocr_guard_config(value: Any, weights_dir: str | None) -> OcrGuardConfig | None:
    if value in {None, False, "false", "0", 0, ""}:
        return None
    if isinstance(value, dict):
        payload = dict(value)
        payload.setdefault("enabled", True)
        payload.setdefault("weights_dir", weights_dir)
        return OcrGuardConfig(**payload)
    if _as_bool(value):
        return OcrGuardConfig(enabled=True, weights_dir=weights_dir)
    return None


def _metric_opt_config(value: Any, weights_dir: str | None) -> MetricOptConfig:
    if value in {None, False, "false", "0", 0, ""}:
        return MetricOptConfig(enabled=False, weights_dir=weights_dir)
    if isinstance(value, dict):
        payload = dict(value)
        payload.setdefault("enabled", True)
        payload.setdefault("weights_dir", weights_dir)
        return MetricOptConfig(**payload)
    if _as_bool(value):
        return MetricOptConfig(
            enabled=True,
            ocr_suppression=True,
            aesthetic_cleanup=True,
            weights_dir=weights_dir,
        )
    return MetricOptConfig(enabled=False, weights_dir=weights_dir)


def apply_template_postprocess(
    svg: str,
    ocr_guard: Any,
    metric_opt: Any,
    weights_dir: str | None,
    description: str,
) -> str:
    current = svg
    guard_cfg = _ocr_guard_config(ocr_guard, weights_dir)
    if guard_cfg is not None:
        guarded = apply_ocr_guard(current, guard_cfg)
        if guarded.svg:
            current = guarded.svg
        elif guarded.image is not None:
            current = image_to_svg(guarded.image)
    metric_cfg = _metric_opt_config(metric_opt, weights_dir)
    if metric_cfg.enabled:
        current = apply_metric_opt(current, metric_cfg, description=description).svg
    return ensure_valid_svg(current)


def _generation_summary(name: str, items: list[dict[str, Any]], total_seconds: float) -> dict[str, Any]:
    elapsed = [float(item["elapsed_seconds"]) for item in items]
    byte_values = [int(item["bytes"]) for item in items]
    timeout_count = sum(1 for item in items if item.get("timed_out"))
    return {
        "system": name,
        "count": len(items),
        "total_elapsed_seconds": round(total_seconds, 6),
        "mean_elapsed_seconds": round(sum(elapsed) / len(elapsed), 6) if elapsed else None,
        "max_elapsed_seconds": round(max(elapsed), 6) if elapsed else None,
        "mean_bytes": round(sum(byte_values) / len(byte_values), 3) if byte_values else None,
        "timeout_count": timeout_count,
        "items": items,
    }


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
                "timed_out": False,
            }
        )
    summary = _generation_summary("default_svg", items, time.perf_counter() - started)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def generate_config_svg(
    rows: list[dict[str, str]],
    output_dir: Path,
    config: dict[str, Any],
    timeout_seconds: float,
    weights_dir: str | None,
    seed: int,
) -> tuple[dict[str, Any], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = str(config["backend"])
    vectorizer = config.get("vectorizer") or "opencv"
    candidates = int(config.get("candidates") or 1)
    item_timeout = float(config["timeout"]) if config.get("timeout") is not None else float(timeout_seconds)
    item_seed = int(config["seed"]) if config.get("seed") is not None else int(seed)
    ocr_guard = config.get("ocr_guard", False)
    metric_opt = config.get("metric_opt", False)

    model_kwargs: dict[str, Any] = {
        "backend": backend,
        "timeout_seconds": item_timeout,
        "weights_dir": weights_dir,
        "vectorizer": vectorizer,
        "seed": item_seed,
        "candidates": candidates,
    }
    guard_cfg = _ocr_guard_config(ocr_guard, weights_dir)
    metric_cfg = _metric_opt_config(metric_opt, weights_dir)
    if guard_cfg is not None:
        model_kwargs["ocr_guard"] = guard_cfg
    if metric_cfg.enabled:
        model_kwargs["metric_opt"] = metric_cfg

    model = Model(**model_kwargs)
    resolved_backend = model.backend_name
    apply_local_postprocess = resolved_backend != "diffusion"

    items: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in rows:
        item_started = time.perf_counter()
        svg = model.predict(row["description"])
        if apply_local_postprocess:
            svg = apply_template_postprocess(
                svg,
                ocr_guard=ocr_guard,
                metric_opt=metric_opt,
                weights_dir=weights_dir,
                description=row["description"],
            )
        elapsed = time.perf_counter() - item_started
        timed_out = elapsed >= item_timeout
        svg_path = output_dir / f"{row['id']}.svg"
        svg_path.write_text(svg, encoding="utf-8")
        items.append(
            {
                "id": row["id"],
                "description": row["description"],
                "svg_path": str(svg_path),
                "bytes": len(svg.encode("utf-8")),
                "elapsed_seconds": round(elapsed, 6),
                "timed_out": timed_out,
            }
        )
    summary = _generation_summary(config["name"], items, time.perf_counter() - started)
    summary["requested_backend"] = backend
    summary["resolved_backend"] = resolved_backend
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, resolved_backend


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key != "items"}


def score_delta(candidate: dict[str, Any] | None, baseline: dict[str, Any] | None) -> dict[str, Any] | None:
    if not candidate or not baseline:
        return None
    delta: dict[str, Any] = {}
    for key in SCORE_KEYS:
        left = candidate.get(key)
        right = baseline.get(key)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            delta[key] = round(float(left) - float(right), 6)
        else:
            delta[key] = None
    left_fail = candidate.get("fail_count")
    right_fail = baseline.get("fail_count")
    if isinstance(left_fail, (int, float)) and isinstance(right_fail, (int, float)):
        delta["fail_count"] = int(left_fail) - int(right_fail)
    else:
        delta["fail_count"] = None
    return delta


def _format_score(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "-"


def _format_flag(value: Any) -> str:
    if value in {None, ""}:
        return "-"
    if isinstance(value, dict):
        return "on" if value.get("enabled", True) else "off"
    try:
        return "on" if _as_bool(value) else "off"
    except ValueError:
        return str(value)


def _format_sources(sources: Any) -> str:
    if not isinstance(sources, dict) or not sources:
        return "-"
    parts: list[str] = []
    for key in ("aesthetic", "ocr", "vqa"):
        values = sources.get(key) or []
        if isinstance(values, (list, tuple, set)):
            rendered = ",".join(str(item) for item in values if item)
        else:
            rendered = str(values)
        parts.append(f"{key}:{rendered or '-'}")
    return ";".join(parts)


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def comparison_table(experiments: dict[str, dict[str, Any]]) -> str:
    rows: list[tuple[str, ...]] = []
    for name, payload in experiments.items():
        metrics = payload.get("metrics") or {}
        generation = payload.get("generation") or {}
        rows.append(
            (
                name,
                str(payload.get("status") or "-"),
                str(payload.get("resolved_backend") or "-"),
                str(payload.get("vectorizer") or "-"),
                "-" if payload.get("candidates") is None else str(payload.get("candidates")),
                _format_flag(payload.get("ocr_guard")),
                _format_flag(payload.get("metric_opt")),
                _format_score(metrics.get("mean_final")),
                _format_score(metrics.get("mean_vqa")),
                _format_score(metrics.get("mean_aesthetic")),
                _format_score(metrics.get("mean_ocr_penalty")),
                "-" if metrics.get("fail_count") is None else str(metrics.get("fail_count")),
                _format_score(generation.get("mean_bytes")),
                _format_score(generation.get("mean_elapsed_seconds")),
                _format_sources(metrics.get("score_sources")),
            )
        )
    return _markdown_table(COMPARISON_HEADERS, rows)


def category_table(by_category: dict[str, Any] | None) -> str:
    if not by_category:
        return "_No category breakdown available._"
    headers = (
        "category",
        "count",
        "fail",
        "mean_final",
        "mean_vqa",
        "mean_aesthetic",
        "mean_ocr_pen",
    )
    rows: list[tuple[str, ...]] = []
    for category, stats in by_category.items():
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
    return _markdown_table(headers, rows)


def _eligible(payload: dict[str, Any]) -> bool:
    if payload.get("status") != "ok":
        return False
    metrics = payload.get("metrics") or {}
    fail_count = metrics.get("fail_count")
    if not isinstance(fail_count, (int, float)):
        return False
    return int(fail_count) == 0 and isinstance(metrics.get("mean_final"), (int, float))


def recommend_best(experiments: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eligible = [(name, payload) for name, payload in experiments.items() if _eligible(payload)]
    default_metrics = (experiments.get("default_svg") or {}).get("metrics")
    template_metrics = (experiments.get("template") or {}).get("metrics")
    if not eligible:
        return {
            "config": None,
            "reason": "no non-timeout, 0-fail configuration",
            "mean_final": None,
            "delta_vs_default_svg": None,
            "delta_vs_template": None,
        }

    def _rank(item: tuple[str, dict[str, Any]]) -> tuple[float, float, str]:
        metrics = item[1].get("metrics") or {}
        return (
            float(metrics.get("mean_final") or 0.0),
            float(metrics.get("mean_vqa") or 0.0),
            item[0],
        )

    best_name, best_payload = max(eligible, key=_rank)
    best_metrics = best_payload.get("metrics") or {}
    return {
        "config": best_name,
        "reason": "highest mean_final among non-timeout, 0-fail configurations",
        "status": best_payload.get("status"),
        "resolved_backend": best_payload.get("resolved_backend"),
        "mean_final": best_metrics.get("mean_final"),
        "fail_count": best_metrics.get("fail_count"),
        "delta_vs_default_svg": score_delta(best_metrics, default_metrics),
        "delta_vs_template": score_delta(best_metrics, template_metrics),
    }


def empty_metrics(count: int) -> dict[str, Any]:
    return {
        "count": count,
        "fail_count": None,
        "mean_final": None,
        "mean_vqa": None,
        "mean_aesthetic": None,
        "mean_ocr_penalty": None,
        "score_sources": None,
        "by_category": {},
    }


def run_experiment(
    config: dict[str, Any],
    rows: list[dict[str, str]],
    results_dir: Path,
    descriptions_csv: Path,
    questions_path: Path | None,
    eval_dir: Path,
    weights_dir: str | None,
    timeout_seconds: float,
    seed: int,
    apply_preprocess: bool,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "name": config["name"],
        "config": config,
        "status": "ok",
        "error": None,
        "error_type": None,
        "resolved_backend": "default_svg" if config["backend"] == "default_svg" else None,
        "vectorizer": config.get("vectorizer"),
        "candidates": config.get("candidates"),
        "ocr_guard": config.get("ocr_guard", False),
        "metric_opt": config.get("metric_opt", False),
        "generation": None,
        "metrics": empty_metrics(len(rows)),
    }
    try:
        if config.get("simulate_timeout"):
            reason = str(config.get("simulate_timeout"))
            if reason.lower() in {"1", "true", "yes", "on"}:
                reason = "simulated timeout"
            raise ExperimentTimeout(reason)
        if config.get("simulate_error"):
            raise RuntimeError(str(config["simulate_error"]))

        if config["backend"] == "default_svg":
            generation = generate_default_svg(rows, results_dir)
            resolved_backend = "default_svg"
        else:
            generation, resolved_backend = generate_config_svg(
                rows,
                results_dir,
                config=config,
                timeout_seconds=timeout_seconds,
                weights_dir=weights_dir,
                seed=seed,
            )
        record["resolved_backend"] = resolved_backend
        record["generation"] = {
            key: generation.get(key)
            for key in (
                "system",
                "count",
                "total_elapsed_seconds",
                "mean_elapsed_seconds",
                "max_elapsed_seconds",
                "mean_bytes",
                "timeout_count",
            )
        }
        metrics = compact_metrics(
            score_results_dir(
                results_dir=results_dir,
                descriptions_csv=descriptions_csv,
                questions_path=questions_path,
                output_dir=eval_dir,
                weights_dir=weights_dir,
                apply_preprocess=apply_preprocess,
            )
        )
        record["metrics"] = metrics
        timeout_count = int(generation.get("timeout_count") or 0)
        if timeout_count:
            record["status"] = "timeout"
            record["error"] = (
                f"{timeout_count} item(s) reached the {timeout_seconds:.3f}s generation timeout"
            )
            record["error_type"] = "TimeoutError"
    except ExperimentTimeout as exc:
        record["status"] = "timeout"
        record["error"] = str(exc) or "timeout"
        record["error_type"] = type(exc).__name__
        (results_dir / "error.json").write_text(
            json.dumps(
                {
                    "status": record["status"],
                    "error": record["error"],
                    "error_type": record["error_type"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001 - every failed experiment must be recorded
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["error_type"] = type(exc).__name__
        record["traceback"] = traceback.format_exc()
        (results_dir / "error.json").write_text(
            json.dumps(
                {
                    "status": record["status"],
                    "error": record["error"],
                    "error_type": record["error_type"],
                    "traceback": record["traceback"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    (results_dir / "experiment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Ablation matrix report",
        "",
        f"- Configs: `{', '.join(report['config_names'])}`",
        f"- Preprocess: `{'on' if report['preprocess'] else 'off'}`",
        f"- Limit per dataset: `{report['limit'] if report['limit'] is not None else 'none'}`",
        f"- Timeout seconds: `{report['timeout']}`",
        "",
        "Scores use the local SVG Image Fidelity proxy. Failed and timed-out experiments stay in the tables with their error reason.",
        "",
    ]
    overall = report.get("recommendation") or {}
    lines.extend(
        [
            "## Recommendation",
            "",
            f"- Dataset used: `{overall.get('dataset') or '-'}`",
            f"- Best config: `{overall.get('config') or 'none'}`",
            f"- Reason: {overall.get('reason') or '-'}",
            f"- mean_final: `{_format_score(overall.get('mean_final'))}`",
            "",
        ]
    )
    for label, delta in (
        ("Delta vs default_svg", overall.get("delta_vs_default_svg")),
        ("Delta vs template", overall.get("delta_vs_template")),
    ):
        lines.append(f"{label}:")
        lines.append("")
        if not delta:
            lines.append("_Baseline unavailable._")
        else:
            delta_rows = [(key, _format_score(delta.get(key))) for key in SCORE_KEYS]
            delta_rows.append(("fail_count", str(delta.get("fail_count"))))
            lines.append(_markdown_table(("metric", "delta"), delta_rows))
        lines.append("")

    for dataset_name, dataset in report["datasets"].items():
        rec = dataset.get("recommendation") or {}
        lines.extend(
            [
                f"## {dataset['label']}",
                "",
                f"- Descriptions: `{dataset['descriptions']}`",
                f"- Questions: `{dataset['questions']}`",
                f"- Items: `{dataset['count']}`",
                f"- Best config: `{rec.get('config') or 'none'}`",
                "",
                "### Overall comparison",
                "",
                comparison_table(dataset["experiments"]),
                "",
            ]
        )
        failed = [
            payload
            for payload in dataset["experiments"].values()
            if payload.get("status") != "ok"
        ]
        lines.extend(["### Failed or timed-out experiments", ""])
        if not failed:
            lines.extend(["_None._", ""])
        else:
            for payload in failed:
                lines.append(
                    f"- `{payload['name']}`: status=`{payload.get('status')}` "
                    f"error=`{payload.get('error') or '-'}`"
                )
            lines.append("")

        lines.extend(
            [
                "### Dataset recommendation",
                "",
                f"- Best config: `{rec.get('config') or 'none'}`",
                f"- mean_final: `{_format_score(rec.get('mean_final'))}`",
                f"- Delta vs default_svg mean_final: `{_format_score((rec.get('delta_vs_default_svg') or {}).get('mean_final'))}`",
                f"- Delta vs template mean_final: `{_format_score((rec.get('delta_vs_template') or {}).get('mean_final'))}`",
                "",
            ]
        )
        for name, payload in dataset["experiments"].items():
            lines.extend(
                [
                    f"### {name} by category",
                    "",
                    category_table((payload.get("metrics") or {}).get("by_category")),
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def pick_overall_recommendation(report: dict[str, Any]) -> dict[str, Any]:
    datasets = report.get("datasets") or {}
    preferred = "val" if "val" in datasets else next(iter(datasets), None)
    if preferred is None:
        return {
            "dataset": None,
            "config": None,
            "reason": "no datasets evaluated",
            "mean_final": None,
            "delta_vs_default_svg": None,
            "delta_vs_template": None,
        }
    recommendation = dict(datasets[preferred].get("recommendation") or {})
    recommendation["dataset"] = preferred
    return recommendation


def run_report(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    markdown_path, json_path, work_dir = resolve_report_paths(args.output)
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = parse_dataset_names(args.datasets)
    configs = parse_configs(args.configs, default_candidates=args.candidates)

    report: dict[str, Any] = {
        "configs": configs,
        "config_names": [item["name"] for item in configs],
        "preprocess": bool(args.preprocess),
        "limit": args.limit,
        "timeout": args.timeout,
        "seed": args.seed,
        "weights_dir": args.weights_dir,
        "preprocess_config": DEFAULT_PREPROCESS_CONFIG.to_dict(),
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
        "datasets": {},
        "failed_experiments": [],
    }

    for dataset_name in dataset_names:
        spec = DATASETS[dataset_name]
        rows = load_descriptions(spec["descriptions"])
        if args.limit is not None:
            rows = rows[: max(0, int(args.limit))]
        subset_csv = write_subset_csv(rows, work_dir / "inputs" / f"{dataset_name}.csv")
        questions_path = spec["questions"] if spec["questions"].exists() else None
        experiments: dict[str, dict[str, Any]] = {}
        for config in configs:
            payload = run_experiment(
                config=config,
                rows=rows,
                results_dir=work_dir / dataset_name / config["name"],
                descriptions_csv=subset_csv,
                questions_path=questions_path,
                eval_dir=work_dir / dataset_name / f"{config['name']}_eval",
                weights_dir=args.weights_dir,
                timeout_seconds=args.timeout,
                seed=args.seed,
                apply_preprocess=bool(args.preprocess),
            )
            experiments[config["name"]] = payload
            if payload.get("status") != "ok":
                report["failed_experiments"].append(
                    {
                        "dataset": dataset_name,
                        "config": config["name"],
                        "status": payload.get("status"),
                        "error": payload.get("error"),
                        "error_type": payload.get("error_type"),
                    }
                )
        report["datasets"][dataset_name] = {
            "label": spec["label"],
            "descriptions": str(spec["descriptions"]),
            "questions": str(questions_path) if questions_path else None,
            "count": len(rows),
            "experiments": experiments,
            "recommendation": recommend_best(experiments),
        }

    report["recommendation"] = pick_overall_recommendation(report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_report(args)
    markdown_path = Path(report["markdown_path"])
    json_path = Path(report["json_path"])
    print(f"Wrote {markdown_path}")
    print(f"Wrote {json_path}")
    recommendation = report.get("recommendation") or {}
    print(
        "Recommendation: "
        f"dataset={recommendation.get('dataset')}  "
        f"config={recommendation.get('config')}  "
        f"mean_final={_format_score(recommendation.get('mean_final'))}"
    )
    for item in report.get("failed_experiments") or []:
        print(
            f"Recorded {item['status']} experiment {item['dataset']}/{item['config']}: {item['error']}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
