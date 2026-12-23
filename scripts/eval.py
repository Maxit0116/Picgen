#!/usr/bin/env python3
"""Score a directory of SVG results with the local fidelity pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.eval.score import probe_missing_models, score_results_dir
from picgen.runtime.offline import enable_offline_mode

QUESTIONS_FILENAMES = ("questions.csv", "questions.parquet", "questions.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SVG results with the local fidelity metric.")
    parser.add_argument("--results", required=True, help="Directory of *.svg files named by id")
    parser.add_argument(
        "--descriptions",
        default=str(ROOT / "data" / "official" / "train.csv"),
        help="CSV with id,description,category",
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
    return parser.parse_args()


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


def main() -> None:
    enable_offline_mode()
    args = parse_args()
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


if __name__ == "__main__":
    main()
