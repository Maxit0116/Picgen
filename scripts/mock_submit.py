#!/usr/bin/env python3
"""Simulate Kaggle package scoring on a local placeholder test set."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from picgen.model import Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local mock submission loop.")
    parser.add_argument("--test", default="data/official/test.csv")
    parser.add_argument("--output", default="outputs/mock_submit")
    parser.add_argument("--backend", default="auto", choices=["auto", "template", "diffusion"])
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--weights-dir", default=None)
    return parser.parse_args()


def main() -> None:
    enable_offline_mode()
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = Model(backend=args.backend, timeout_seconds=args.timeout, weights_dir=args.weights_dir)
    constraints = SVGConstraints()
    rows = []
    started = time.perf_counter()
    with Path(args.test).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            item_started = time.perf_counter()
            svg = model.predict(row["description"])
            constraints.validate_svg(svg)
            svg_path = output_dir / f"{row['id']}.svg"
            png_path = output_dir / f"{row['id']}.png"
            svg_path.write_text(svg, encoding="utf-8")
            svg_to_png(svg, output_path=png_path)
            rows.append(
                {
                    "id": row["id"],
                    "bytes": len(svg.encode("utf-8")),
                    "elapsed_seconds": round(time.perf_counter() - item_started, 3),
                }
            )
    summary = {
        "backend": model.backend_name,
        "count": len(rows),
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        "items": rows,
    }
    (output_dir / "submission_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("backend", "count", "total_elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
