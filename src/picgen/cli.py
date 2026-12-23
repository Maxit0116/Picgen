"""Console entry points for inference and evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from picgen.eval.score import probe_missing_models, score_results_dir
from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.render import svg_to_png

QUESTIONS_FILENAMES = ("questions.csv", "questions.parquet", "questions.json")
DEFAULT_DESCRIPTIONS = "data/official/train.csv"


def parse_infer_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SVG from text descriptions.")
    parser.add_argument("--prompt", help="Single description to render")
    parser.add_argument("--input", help="CSV with id,description columns")
    parser.add_argument("--output", default="outputs/infer", help="Output directory")
    parser.add_argument("--backend", default="auto", choices=["auto", "template", "diffusion"])
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument(
        "--weights-dir",
        default=None,
        help="Optional local weights directory. When set, only this directory is searched.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=DEFAULT_DIFFUSION_CANDIDATES)
    return parser.parse_args(argv)


def parse_eval_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SVG results with the local fidelity metric.")
    parser.add_argument("--results", required=True, help="Directory of *.svg files named by id")
    parser.add_argument(
        "--descriptions",
        default=DEFAULT_DESCRIPTIONS,
        help="CSV with id,description,category (cwd-relative by default)",
    )
    parser.add_argument(
        "--questions",
        default=None,
        help="Optional questions CSV/JSON/parquet, or a directory containing questions.csv/parquet",
    )
    parser.add_argument("--output", default="outputs/eval", help="Directory for metrics.json and details")
    parser.add_argument(
        "--weights-dir",
        default=None,
        help=(
            "Optional local weights directory. When set, only this directory is searched. "
            "Set PICGEN_DISABLE_PALIGEMMA=1 to skip PaliGemma OCR/VQA and use proxy scores."
        ),
    )
    return parser.parse_args(argv)


def resolve_questions_arg(path: str | None) -> str | None:
    """Accept questions.csv or questions.parquet, including sibling fallbacks."""
    if not path:
        return None
    candidate = Path(path)
    if candidate.exists() and candidate.is_file():
        return str(candidate)
    if candidate.exists() and candidate.is_dir():
        for name in QUESTIONS_FILENAMES:
            nested = candidate / name
            if nested.exists():
                return str(nested)
        return str(candidate)

    suffix = candidate.suffix.lower()
    alternatives: list[Path] = []
    if suffix == ".parquet":
        alternatives = [candidate.with_suffix(".csv"), candidate.with_suffix(".json")]
    elif suffix == ".csv":
        alternatives = [candidate.with_suffix(".parquet"), candidate.with_suffix(".json")]
    elif suffix == ".json":
        alternatives = [candidate.with_suffix(".csv"), candidate.with_suffix(".parquet")]
    elif suffix == "":
        alternatives = [candidate.with_name(name) for name in QUESTIONS_FILENAMES]
        alternatives.extend(candidate / name for name in QUESTIONS_FILENAMES)

    for alternative in alternatives:
        if alternative.exists():
            print(
                f"Questions file {candidate} not found; using {alternative}",
                file=sys.stderr,
            )
            return str(alternative)
    return str(candidate)


def _format_score(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "-"


def print_category_table(by_category: dict[str, Any] | None) -> None:
    if not by_category:
        print("No category breakdown available.")
        return

    headers = (
        "category",
        "count",
        "fail",
        "mean_final",
        "mean_vqa",
        "mean_vqa_adj",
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
                _format_score(stats.get("mean_vqa_adjusted")),
                _format_score(stats.get("mean_aesthetic")),
                _format_score(stats.get("mean_ocr_penalty")),
            )
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _render(row: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    print("Scores by category")
    print(_render(headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(_render(row))


def _write_one(model: Model, item_id: str, description: str, output_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    svg = model.predict(description)
    elapsed = time.perf_counter() - started
    svg_path = output_dir / f"{item_id}.svg"
    png_path = output_dir / f"{item_id}.png"
    svg_path.write_text(svg, encoding="utf-8")
    svg_to_png(svg, output_path=png_path)
    return {
        "id": item_id,
        "description": description,
        "svg_path": str(svg_path),
        "png_path": str(png_path),
        "bytes": len(svg.encode("utf-8")),
        "elapsed_seconds": round(elapsed, 3),
    }


def run_infer(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Model(
        backend=args.backend,
        timeout_seconds=args.timeout,
        weights_dir=args.weights_dir,
        seed=args.seed,
        candidates=args.candidates,
    )

    rows: list[dict[str, Any]] = []
    if args.prompt:
        rows.append(_write_one(model, "prompt", args.prompt, output_dir))
    elif args.input:
        with Path(args.input).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader):
                item_id = row.get("id") or f"row{index:04d}"
                description = row.get("description") or row.get("prompt") or ""
                rows.append(_write_one(model, item_id, description, output_dir))
    else:
        raise SystemExit("Provide --prompt or --input")

    summary = {
        "count": len(rows),
        "avg_elapsed_seconds": round(
            sum(item["elapsed_seconds"] for item in rows) / max(len(rows), 1), 3
        ),
        "items": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("count", "avg_elapsed_seconds")}, indent=2))
    return summary


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    missing = probe_missing_models(args.weights_dir)
    if missing:
        print(
            "Missing local eval models; scoring constraints plus lightweight proxies: "
            + ", ".join(missing),
            file=sys.stderr,
        )

    questions_path = resolve_questions_arg(args.questions)
    metrics = score_results_dir(
        results_dir=args.results,
        descriptions_csv=args.descriptions,
        questions_path=questions_path,
        output_dir=args.output,
        weights_dir=args.weights_dir,
    )
    summary = {key: metrics[key] for key in metrics if key != "items"}
    print(f"Dataset: {args.descriptions}")
    if summary.get("questions_path"):
        print(f"Questions: {summary['questions_path']}")
    print(
        "Overall: "
        f"count={summary.get('count')}  "
        f"fail={summary.get('fail_count')}  "
        f"mean_final={_format_score(summary.get('mean_final'))}  "
        f"mean_vqa={_format_score(summary.get('mean_vqa'))}  "
        f"mean_aesthetic={_format_score(summary.get('mean_aesthetic'))}  "
        f"mean_ocr_penalty={_format_score(summary.get('mean_ocr_penalty'))}"
    )
    print()
    print_category_table(summary.get("by_category"))
    print()
    print(json.dumps(summary, indent=2))
    return metrics


def main_infer(argv: list[str] | None = None) -> None:
    """Console entry for picgen-infer. Calls package modules directly."""
    run_infer(parse_infer_args(argv))


def main_eval(argv: list[str] | None = None) -> None:
    """Console entry for picgen-eval. Calls package modules directly."""
    run_eval(parse_eval_args(argv))
