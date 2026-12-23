#!/usr/bin/env python3
"""Compare default SVG and a generation backend on official and validation sets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.eval.preprocess import DEFAULT_PREPROCESS_CONFIG
from picgen.eval.score import load_descriptions, score_results_dir
from picgen.model import Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.fallback import DEFAULT_SVG

DEFAULT_MARKDOWN = ROOT / "outputs" / "eval" / "baseline_report.md"
SCORE_KEYS = (
    "mean_final",
    "mean_vqa",
    "mean_vqa_adjusted",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare default_svg against a generation backend on local eval sets."
    )
    parser.add_argument(
        "--backend",
        default="template",
        choices=["auto", "template", "diffusion"],
        help="Generation backend compared against default_svg",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_MARKDOWN),
        help="Markdown report path, or a directory that will contain baseline_report.md",
    )
    parser.add_argument("--weights-dir", default=None, help="Optional local weights directory")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=2)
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
        help="Score with official-style preprocessing and include on/off comparison data",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Reuse SVG files already written under the report work directory",
    )
    return parser.parse_args()


def resolve_report_paths(output: str | Path) -> tuple[Path, Path, Path]:
    path = Path(output)
    if path.suffix.lower() == ".md":
        markdown_path = path
        work_dir = path.parent
    else:
        work_dir = path
        markdown_path = work_dir / "baseline_report.md"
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


def generate_backend_svg(
    rows: list[dict[str, str]],
    output_dir: Path,
    backend: str,
    timeout_seconds: float,
    weights_dir: str | None,
    seed: int,
    candidates: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = Model(
        backend=backend,
        timeout_seconds=timeout_seconds,
        weights_dir=weights_dir,
        seed=seed,
        candidates=candidates,
    )
    items: list[dict[str, Any]] = []
    started = time.perf_counter()
    for row in rows:
        item_started = time.perf_counter()
        svg = model.predict(row["description"])
        elapsed = time.perf_counter() - item_started
        svg_path = output_dir / f"{row['id']}.svg"
        svg_path.write_text(svg, encoding="utf-8")
        items.append(
            {
                "id": row["id"],
                "description": row["description"],
                "svg_path": str(svg_path),
                "bytes": len(svg.encode("utf-8")),
                "elapsed_seconds": round(elapsed, 6),
            }
        )
    summary = _generation_summary(model.backend_name, items, time.perf_counter() - started)
    summary["requested_backend"] = backend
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


def score_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    for key in SCORE_KEYS:
        left = candidate.get(key)
        right = baseline.get(key)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            delta[key] = round(float(left) - float(right), 6)
        else:
            delta[key] = None
    delta["fail_count"] = int(candidate.get("fail_count") or 0) - int(baseline.get("fail_count") or 0)
    return delta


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


def category_table(by_category: dict[str, Any] | None) -> str:
    if not by_category:
        return "_No category breakdown available._"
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
    return _markdown_table(headers, rows)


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


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Baseline comparison report",
        "",
        f"- Backend: `{report['backend']}`",
        f"- Resolved backend: `{report['resolved_backend']}`",
        f"- Preprocess comparison: `{'on' if report['preprocess'] else 'off'}`",
        f"- Limit per dataset: `{report['limit'] if report['limit'] is not None else 'none'}`",
        "",
        "Scores use the local SVG Image Fidelity proxy. `default_svg` is the solid-color fallback SVG.",
        "",
    ]
    for dataset_name, dataset in report["datasets"].items():
        lines.extend(
            [
                f"## {dataset['label']}",
                "",
                f"- Descriptions: `{dataset['descriptions']}`",
                f"- Questions: `{dataset['questions']}`",
                f"- Items: `{dataset['count']}`",
                "",
            ]
        )
        for mode_name, mode in dataset["modes"].items():
            preprocess_flag = "on" if mode["apply_preprocess"] else "off"
            lines.extend(
                [
                    f"### Preprocess {preprocess_flag}",
                    "",
                    overall_table(mode["systems"]),
                    "",
                    "Delta (`backend - default_svg`):",
                    "",
                    _markdown_table(
                        ("metric", "delta"),
                        [
                            *((key, _format_score(mode["delta"].get(key))) for key in SCORE_KEYS),
                            ("fail_count", str(mode["delta"].get("fail_count", 0))),
                        ],
                    ),
                    "",
                ]
            )
            for system_name, payload in mode["systems"].items():
                generation = payload["generation"]
                lines.extend(
                    [
                        f"#### {system_name} by category",
                        "",
                        (
                            f"Generation: count={generation.get('count')}  "
                            f"mean={_format_score(generation.get('mean_elapsed_seconds'))}s  "
                            f"max={_format_score(generation.get('max_elapsed_seconds'))}s  "
                            f"total={_format_score(generation.get('total_elapsed_seconds'))}s"
                        ),
                        "",
                        category_table(payload["metrics"].get("by_category")),
                        "",
                    ]
                )
        if report["preprocess"] and "off" in dataset["modes"] and "on" in dataset["modes"]:
            lines.extend(
                [
                    "### Preprocess on vs off",
                    "",
                    _markdown_table(
                        ("system", "mean_final_off", "mean_final_on", "delta_on_minus_off"),
                        [
                            (
                                system_name,
                                _format_score(dataset["modes"]["off"]["systems"][system_name]["metrics"].get("mean_final")),
                                _format_score(dataset["modes"]["on"]["systems"][system_name]["metrics"].get("mean_final")),
                                _format_score(
                                    dataset["modes"]["on"]["systems"][system_name]["metrics"].get("mean_final", 0.0)
                                    - dataset["modes"]["off"]["systems"][system_name]["metrics"].get("mean_final", 0.0)
                                ),
                            )
                            for system_name in dataset["modes"]["off"]["systems"]
                        ],
                    ),
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def evaluate_mode(
    results_dir: Path,
    descriptions_csv: Path,
    questions_path: Path | None,
    output_dir: Path,
    weights_dir: str | None,
    apply_preprocess: bool,
) -> dict[str, Any]:
    metrics = score_results_dir(
        results_dir=results_dir,
        descriptions_csv=descriptions_csv,
        questions_path=questions_path,
        output_dir=output_dir,
        weights_dir=weights_dir,
        apply_preprocess=apply_preprocess,
    )
    return compact_metrics(metrics)


def run_report(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    markdown_path, json_path, work_dir = resolve_report_paths(args.output)
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = parse_dataset_names(args.datasets)
    preprocess_modes = [False, True] if args.preprocess else [False]

    probe_model = Model(
        backend=args.backend,
        timeout_seconds=args.timeout,
        weights_dir=args.weights_dir,
        seed=args.seed,
        candidates=args.candidates,
    )
    resolved_backend = probe_model.backend_name

    report: dict[str, Any] = {
        "backend": args.backend,
        "resolved_backend": resolved_backend,
        "preprocess": bool(args.preprocess),
        "limit": args.limit,
        "preprocess_config": DEFAULT_PREPROCESS_CONFIG.to_dict(),
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
        "datasets": {},
    }

    for dataset_name in dataset_names:
        spec = DATASETS[dataset_name]
        rows = load_descriptions(spec["descriptions"])
        if args.limit is not None:
            rows = rows[: max(0, int(args.limit))]
        subset_csv = write_subset_csv(rows, work_dir / "inputs" / f"{dataset_name}.csv")
        questions_path = spec["questions"] if spec["questions"].exists() else None

        systems_svg = {
            "default_svg": work_dir / dataset_name / "default_svg",
            args.backend: work_dir / dataset_name / args.backend,
        }
        generation: dict[str, dict[str, Any]] = {}
        if args.skip_generate:
            for system_name, results_dir in systems_svg.items():
                summary_path = results_dir / "summary.json"
                if summary_path.exists():
                    generation[system_name] = json.loads(summary_path.read_text(encoding="utf-8"))
                else:
                    generation[system_name] = {
                        "system": system_name,
                        "count": len(rows),
                        "total_elapsed_seconds": None,
                        "mean_elapsed_seconds": None,
                        "max_elapsed_seconds": None,
                        "items": [],
                    }
        else:
            generation["default_svg"] = generate_default_svg(rows, systems_svg["default_svg"])
            generation[args.backend] = generate_backend_svg(
                rows,
                systems_svg[args.backend],
                backend=args.backend,
                timeout_seconds=args.timeout,
                weights_dir=args.weights_dir,
                seed=args.seed,
                candidates=args.candidates,
            )

        modes: dict[str, Any] = {}
        for apply_preprocess in preprocess_modes:
            mode_name = "on" if apply_preprocess else "off"
            systems_payload: dict[str, Any] = {}
            for system_name, results_dir in systems_svg.items():
                metrics = evaluate_mode(
                    results_dir=results_dir,
                    descriptions_csv=subset_csv,
                    questions_path=questions_path,
                    output_dir=work_dir / dataset_name / f"{system_name}_eval_{mode_name}",
                    weights_dir=args.weights_dir,
                    apply_preprocess=apply_preprocess,
                )
                systems_payload[system_name] = {
                    "generation": {
                        key: generation[system_name].get(key)
                        for key in (
                            "system",
                            "count",
                            "total_elapsed_seconds",
                            "mean_elapsed_seconds",
                            "max_elapsed_seconds",
                        )
                    },
                    "metrics": metrics,
                }
            modes[mode_name] = {
                "apply_preprocess": apply_preprocess,
                "systems": systems_payload,
                "delta": score_delta(
                    systems_payload[args.backend]["metrics"],
                    systems_payload["default_svg"]["metrics"],
                ),
            }

        report["datasets"][dataset_name] = {
            "label": spec["label"],
            "descriptions": str(spec["descriptions"]),
            "questions": str(questions_path) if questions_path else None,
            "count": len(rows),
            "modes": modes,
        }

    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    report = run_report(args)
    markdown_path = Path(report["markdown_path"])
    json_path = Path(report["json_path"])
    print(f"Wrote {markdown_path}")
    print(f"Wrote {json_path}")
    for dataset_name, dataset in report["datasets"].items():
        mode = dataset["modes"]["on" if report["preprocess"] else "off"]
        backend_metrics = mode["systems"][args.backend]["metrics"]
        baseline_metrics = mode["systems"]["default_svg"]["metrics"]
        print(
            f"{dataset['label']}: "
            f"default_svg={_format_score(baseline_metrics.get('mean_final'))}  "
            f"{args.backend}={_format_score(backend_metrics.get('mean_final'))}  "
            f"delta={_format_score(mode['delta'].get('mean_final'))}"
        )


if __name__ == "__main__":
    main()
