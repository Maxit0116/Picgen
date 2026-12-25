"""Per-item and directory scoring for the local SVG Image Fidelity proxy."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from picgen.eval.aesthetic import missing_aesthetic_models, score_aesthetic
from picgen.eval.ocr import detect_text, missing_ocr_models
from picgen.eval.preprocess import preprocess_image
from picgen.eval.vqa import load_questions, resolve_questions_path, score_vqa
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png

BETA = 2.0
RENDER_SIZE = 384


def _zero_item(
    item_id: str,
    description: str,
    reason: str,
    elapsed_seconds: float | None = None,
    apply_preprocess: bool = False,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "description": description,
        "constraints_ok": False,
        "aesthetic": 0.0,
        "ocr_penalty": 0.0,
        "ocr_chars": 0,
        "vqa": 0.0,
        "vqa_adjusted": 0.0,
        "final": 0.0,
        "aesthetic_source": "none",
        "ocr_source": "none",
        "vqa_source": "none",
        "fail_reason": reason,
        "elapsed_seconds": elapsed_seconds,
        "svg_bytes": 0,
        "apply_preprocess": bool(apply_preprocess),
    }


def harmonic_mean_vqa_aesthetic(vqa: float, aesthetic: float, beta: float = BETA) -> float:
    """Weighted harmonic mean that favors VQA when beta=2."""
    if vqa <= 0.0 or aesthetic <= 0.0:
        return 0.0
    numerator = (1.0 + beta**2) * vqa * aesthetic
    denominator = (beta**2) * aesthetic + vqa
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def score_item(
    svg_code: str,
    description: str = "",
    questions: list[dict[str, Any]] | None = None,
    item_id: str = "",
    weights_dir: str | Path | None = None,
    elapsed_seconds: float | None = None,
    constraints: SVGConstraints | None = None,
    apply_preprocess: bool = False,
) -> dict[str, Any]:
    """Score one SVG. Invalid or unreadable SVG returns zeros."""
    enable_offline_mode()
    checker = constraints or SVGConstraints()
    svg_text = "" if svg_code is None else str(svg_code)
    preprocess_enabled = bool(apply_preprocess)
    if not checker.is_valid(svg_text):
        result = _zero_item(
            item_id,
            description,
            "invalid_svg",
            elapsed_seconds,
            apply_preprocess=preprocess_enabled,
        )
        result["svg_bytes"] = len(svg_text.encode("utf-8"))
        return result

    try:
        image = svg_to_png(
            svg_text,
            width=RENDER_SIZE,
            height=RENDER_SIZE,
            validate=False,
        )
    except Exception as exc:  # noqa: BLE001 - render failures score as zeros
        result = _zero_item(
            item_id,
            description,
            f"render_failed:{exc}",
            elapsed_seconds,
            apply_preprocess=preprocess_enabled,
        )
        result["constraints_ok"] = True
        result["svg_bytes"] = len(svg_text.encode("utf-8"))
        return result

    if preprocess_enabled:
        try:
            image = preprocess_image(image)
        except Exception as exc:  # noqa: BLE001 - preprocess failures score as zeros
            result = _zero_item(
                item_id,
                description,
                f"preprocess_failed:{exc}",
                elapsed_seconds,
                apply_preprocess=True,
            )
            result["constraints_ok"] = True
            result["svg_bytes"] = len(svg_text.encode("utf-8"))
            return result

    aesthetic = score_aesthetic(image, weights_dir=weights_dir)
    ocr = detect_text(image, weights_dir=weights_dir)
    vqa = score_vqa(
        image,
        questions,
        description=description,
        item_id=item_id,
        weights_dir=weights_dir,
    )
    vqa_adjusted = float(vqa["score"]) * float(ocr["penalty"])
    final = harmonic_mean_vqa_aesthetic(vqa_adjusted, float(aesthetic["score"]), beta=BETA)
    return {
        "id": item_id,
        "description": description,
        "constraints_ok": True,
        "aesthetic": round(float(aesthetic["score"]), 6),
        "ocr_penalty": round(float(ocr["penalty"]), 6),
        "ocr_chars": int(ocr["detected_chars"]),
        "ocr_text": str(ocr.get("text") or ""),
        "vqa": round(float(vqa["score"]), 6),
        "vqa_adjusted": round(vqa_adjusted, 6),
        "final": round(final, 6),
        "aesthetic_source": aesthetic["source"],
        "ocr_source": ocr["source"],
        "vqa_source": vqa["source"],
        "vqa_questions": vqa["questions"],
        "used_fallback_questions": vqa["used_fallback_questions"],
        "fail_reason": None,
        "elapsed_seconds": elapsed_seconds,
        "svg_bytes": len(svg_text.encode("utf-8")),
        "apply_preprocess": preprocess_enabled,
        "missing_models": sorted(
            set(aesthetic.get("missing_models") or [])
            | set(ocr.get("missing_models") or [])
            | set(vqa.get("missing_models") or [])
        ),
    }


def load_descriptions(path: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            item_id = str(row.get("id") or f"row{index:04d}")
            description = str(row.get("description") or row.get("prompt") or "")
            rows.append(
                {
                    "id": item_id,
                    "description": description,
                    "category": str(row.get("category") or ""),
                }
            )
    return rows


def _load_sidecar_elapsed(results_dir: Path) -> dict[str, float]:
    elapsed: dict[str, float] = {}
    candidates = [
        results_dir / "summary.json",
        results_dir / "infer_summary.json",
        results_dir / "elapsed.json",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        items = payload.get("items") if isinstance(payload, dict) else payload
        if isinstance(payload, dict) and not items:
            # Mapping of id -> seconds.
            for key, value in payload.items():
                if isinstance(value, (int, float)):
                    elapsed[str(key)] = float(value)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_id = str(item.get("id") or "")
                seconds = item.get("elapsed_seconds", item.get("elapsed"))
                if item_id and isinstance(seconds, (int, float)):
                    elapsed[item_id] = float(seconds)
        if elapsed:
            return elapsed

    for sidecar in results_dir.glob("*.json"):
        if sidecar.name in {"summary.json", "metrics.json", "details.json"}:
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("elapsed_seconds"), (int, float)):
            elapsed[sidecar.stem] = float(payload["elapsed_seconds"])
    return elapsed


def probe_missing_models(weights_dir: str | Path | None = None) -> list[str]:
    missing = set(missing_aesthetic_models(weights_dir))
    missing.update(missing_ocr_models(weights_dir))
    return sorted(missing)


def _item_failed(item: dict[str, Any]) -> bool:
    return (not item.get("constraints_ok")) or bool(item.get("fail_reason"))


def _mean_score(items: list[dict[str, Any]], key: str) -> float:
    if not items:
        return 0.0
    return round(sum(float(item.get(key) or 0.0) for item in items) / len(items), 6)


def summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate count, failures, and mean scores for a list of scored items."""
    return {
        "count": len(items),
        "fail_count": sum(1 for item in items if _item_failed(item)),
        "mean_final": _mean_score(items, "final"),
        "mean_aesthetic": _mean_score(items, "aesthetic"),
        "mean_ocr_penalty": _mean_score(items, "ocr_penalty"),
        "mean_vqa": _mean_score(items, "vqa"),
        "mean_vqa_adjusted": _mean_score(items, "vqa_adjusted"),
    }


def summarize_by_category(details: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group scored items by category and compute per-category means."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in details:
        category = str(item.get("category") or "").strip() or "uncategorized"
        grouped.setdefault(category, []).append(item)
    return {category: summarize_group(grouped[category]) for category in sorted(grouped)}


def score_results_dir(
    results_dir: str | Path,
    descriptions_csv: str | Path,
    questions_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    weights_dir: str | Path | None = None,
    apply_preprocess: bool = False,
) -> dict[str, Any]:
    enable_offline_mode()
    results_path = Path(results_dir)
    descriptions = load_descriptions(descriptions_csv)
    resolved_questions = resolve_questions_path(questions_path, descriptions_csv)
    questions_by_id = load_questions(resolved_questions) if resolved_questions else {}
    elapsed_by_id = _load_sidecar_elapsed(results_path)
    missing_models = probe_missing_models(weights_dir)
    preprocess_enabled = bool(apply_preprocess)

    details: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in descriptions:
        item_id = row["id"]
        svg_path = results_path / f"{item_id}.svg"
        elapsed = elapsed_by_id.get(item_id)
        if not svg_path.exists():
            missing_item = _zero_item(
                item_id,
                row["description"],
                "missing_svg",
                elapsed,
                apply_preprocess=preprocess_enabled,
            )
            missing_item["category"] = row.get("category") or ""
            details.append(missing_item)
            continue
        svg_code = svg_path.read_text(encoding="utf-8")
        item_questions = questions_by_id.get(item_id) or questions_by_id.get("") or None
        scored = score_item(
            svg_code,
            description=row["description"],
            questions=item_questions,
            item_id=item_id,
            weights_dir=weights_dir,
            elapsed_seconds=elapsed,
            apply_preprocess=preprocess_enabled,
        )
        scored["category"] = row.get("category") or ""
        scored["svg_path"] = str(svg_path)
        details.append(scored)

    overall = summarize_group(details)
    elapsed_values = [item["elapsed_seconds"] for item in details if isinstance(item.get("elapsed_seconds"), (int, float))]
    sources = {
        "aesthetic": sorted({item.get("aesthetic_source") for item in details}),
        "ocr": sorted({item.get("ocr_source") for item in details}),
        "vqa": sorted({item.get("vqa_source") for item in details}),
    }
    metrics = {
        "count": overall["count"],
        "fail_count": overall["fail_count"],
        "mean_final": overall["mean_final"],
        "mean_aesthetic": overall["mean_aesthetic"],
        "mean_ocr_penalty": overall["mean_ocr_penalty"],
        "mean_vqa": overall["mean_vqa"],
        "mean_vqa_adjusted": overall["mean_vqa_adjusted"],
        "mean_elapsed_seconds": round(sum(elapsed_values) / len(elapsed_values), 6) if elapsed_values else None,
        "eval_seconds": round(time.perf_counter() - started, 3),
        "beta": BETA,
        "missing_models": missing_models,
        "score_sources": sources,
        "questions_path": str(resolved_questions) if resolved_questions else None,
        "results_dir": str(results_path),
        "descriptions": str(descriptions_csv),
        "apply_preprocess": preprocess_enabled,
        "by_category": summarize_by_category(details),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (out / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        items_dir = out / "items"
        items_dir.mkdir(parents=True, exist_ok=True)
        for item in details:
            (items_dir / f"{item['id']}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")

    metrics["items"] = details
    return metrics
