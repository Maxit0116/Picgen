#!/usr/bin/env python3
"""Score a directory of SVG results with the local fidelity pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.eval.score import probe_missing_models, score_results_dir
from picgen.runtime.offline import enable_offline_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SVG results with the local fidelity metric.")
    parser.add_argument("--results", required=True, help="Directory of *.svg files named by id")
    parser.add_argument(
        "--descriptions",
        default=str(ROOT / "data" / "official" / "train.csv"),
        help="CSV with id,description,category",
    )
    parser.add_argument("--questions", default=None, help="Optional questions CSV/JSON/parquet")
    parser.add_argument("--output", default="outputs/eval", help="Directory for metrics.json and details")
    parser.add_argument("--weights-dir", default=None, help="Optional local weights directory")
    return parser.parse_args()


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

    metrics = score_results_dir(
        results_dir=args.results,
        descriptions_csv=args.descriptions,
        questions_path=args.questions,
        output_dir=args.output,
        weights_dir=args.weights_dir,
    )
    summary = {key: metrics[key] for key in metrics if key != "items"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
