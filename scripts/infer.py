#!/usr/bin/env python3
"""Local CLI for single-prompt or batch SVG generation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.render import svg_to_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SVG from text descriptions.")
    parser.add_argument("--prompt", help="Single description to render")
    parser.add_argument("--input", help="CSV with id,description columns")
    parser.add_argument("--output", default="outputs/infer", help="Output directory")
    parser.add_argument("--backend", default="auto", choices=["auto", "template", "diffusion"])
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=DEFAULT_DIFFUSION_CANDIDATES)
    return parser.parse_args()


def _write_one(model: Model, item_id: str, description: str, output_dir: Path) -> dict:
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


def main() -> None:
    enable_offline_mode()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Model(
        backend=args.backend,
        timeout_seconds=args.timeout,
        weights_dir=args.weights_dir,
        seed=args.seed,
        candidates=args.candidates,
    )

    rows: list[dict] = []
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
        "avg_elapsed_seconds": round(sum(item["elapsed_seconds"] for item in rows) / max(len(rows), 1), 3),
        "items": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("count", "avg_elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
