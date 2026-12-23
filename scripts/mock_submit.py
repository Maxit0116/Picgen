#!/usr/bin/env python3
"""Simulate Kaggle package scoring on a local placeholder test set.

Prefers the official ``kaggle_evaluation.test(Model)`` helper when that package
is importable. Otherwise runs a local loop that matches the competition
gateway: instantiate ``Model()``, call ``predict(description)``, require a
``str`` SVG, validate constraints, and write ``id,svg`` rows.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.model import Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local mock submission loop that mirrors kaggle_evaluation."
    )
    parser.add_argument("--test", default="data/official/test.csv", help="CSV with id,description")
    parser.add_argument("--output", default="outputs/mock_submit", help="Directory for SVG/PNG/summary")
    parser.add_argument("--backend", default="auto", choices=["auto", "template", "diffusion"])
    parser.add_argument("--candidates", type=int, default=2, help="Diffusion candidates per description")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument(
        "--force-local",
        action="store_true",
        help="Skip kaggle_evaluation even if the helper package is installed",
    )
    return parser.parse_args()


def make_submission_model(
    backend: str,
    timeout_seconds: float,
    weights_dir: str | None,
    candidates: int,
) -> type:
    """Return a no-arg Model class compatible with kaggle_evaluation.test(Model)."""

    class SubmissionModel:
        def __init__(self) -> None:
            self._model = Model(
                backend=backend,
                timeout_seconds=timeout_seconds,
                weights_dir=weights_dir,
                candidates=max(1, int(candidates)),
            )
            self.backend_name = self._model.backend_name

        def predict(self, description: str) -> str:
            return self._model.predict(description)

    SubmissionModel.__name__ = "Model"
    SubmissionModel.__qualname__ = "Model"
    return SubmissionModel


def _probe_kaggle_evaluation():
    try:
        import kaggle_evaluation
    except ImportError:
        return None
    test_fn = getattr(kaggle_evaluation, "test", None)
    if not callable(test_fn):
        print("kaggle_evaluation is importable but has no callable test(); using local mock loop")
        return None
    return kaggle_evaluation


def _prepare_eval_data_dir(test_csv: Path) -> tuple[Path, Path | None]:
    """Official gateway reads ``<data_path>/test.csv``. Copy if the name differs."""
    if test_csv.name == "test.csv":
        return test_csv.parent, None
    tmp = Path(tempfile.mkdtemp(prefix="picgen-mock-eval-"))
    shutil.copy(test_csv, tmp / "test.csv")
    return tmp, tmp


def _call_kaggle_evaluation_test(kaggle_evaluation, model_cls: type, data_path: Path) -> None:
    test_fn = kaggle_evaluation.test
    kwargs = {}
    try:
        signature = inspect.signature(test_fn)
        if "data_path" in signature.parameters:
            kwargs["data_path"] = data_path
    except (TypeError, ValueError):
        kwargs["data_path"] = data_path
    print(f"Calling kaggle_evaluation.test(Model, data_path={data_path})")
    test_fn(model_cls, **kwargs)


def _iter_test_rows(test_csv: Path) -> list[dict[str, str]]:
    with test_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for index, row in enumerate(reader):
            item_id = row.get("id")
            description = row.get("description")
            if item_id is None or description is None:
                values = list(row.values())
                if len(values) < 2:
                    raise SystemExit(f"Row {index} in {test_csv} is missing id/description")
                item_id, description = values[0], values[1]
            rows.append({"id": str(item_id), "description": str(description)})
        return rows


def run_local_mock_loop(
    model_cls: type,
    test_csv: Path,
    output_dir: Path,
    backend: str,
    candidates: int,
) -> dict:
    """Local stand-in for the official SVG gateway inference loop."""
    print("kaggle_evaluation not available; running local mock submission loop")
    print("Creating Model instance...")
    model = model_cls()
    if not hasattr(model, "predict") or not callable(model.predict):
        raise SystemExit("Model does not have method predict.")

    constraints = SVGConstraints()
    rows = []
    submission_rows = []
    started = time.perf_counter()
    print("Running inference tests...")
    for row in _iter_test_rows(test_csv):
        item_started = time.perf_counter()
        svg = model.predict(row["description"])
        if not isinstance(svg, str):
            raise SystemExit(f"Predicted SVG must have str type, got {type(svg)!r} for id={row['id']}")
        constraints.validate_svg(svg)
        svg_path = output_dir / f"{row['id']}.svg"
        png_path = output_dir / f"{row['id']}.png"
        svg_path.write_text(svg, encoding="utf-8")
        svg_to_png(svg, output_path=png_path)
        elapsed = round(time.perf_counter() - item_started, 3)
        rows.append(
            {
                "id": row["id"],
                "bytes": len(svg.encode("utf-8")),
                "elapsed_seconds": elapsed,
            }
        )
        submission_rows.append({"id": row["id"], "svg": svg})
        print(f"  id={row['id']} bytes={rows[-1]['bytes']} elapsed={elapsed:.3f}s")

    submission_path = output_dir / "submission.csv"
    with submission_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "svg"])
        writer.writeheader()
        writer.writerows(submission_rows)

    return {
        "mode": "local",
        "backend": getattr(model, "backend_name", backend),
        "requested_backend": backend,
        "candidates": candidates,
        "count": len(rows),
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        "submission_csv": str(submission_path),
        "items": rows,
    }


def _print_summary(summary: dict) -> None:
    keys = (
        "mode",
        "backend",
        "requested_backend",
        "candidates",
        "count",
        "total_elapsed_seconds",
        "submission_csv",
    )
    printable = {key: summary[key] for key in keys if key in summary}
    print("Mock submission summary:")
    print(json.dumps(printable, indent=2, ensure_ascii=False))


def main() -> None:
    enable_offline_mode()
    args = parse_args()
    test_csv = Path(args.test)
    if not test_csv.is_file():
        candidate = ROOT / args.test
        if candidate.is_file():
            test_csv = candidate
        else:
            raise SystemExit(f"Test CSV not found: {args.test}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = max(1, int(args.candidates))
    model_cls = make_submission_model(
        backend=args.backend,
        timeout_seconds=args.timeout,
        weights_dir=args.weights_dir,
        candidates=candidates,
    )

    helper = None if args.force_local else _probe_kaggle_evaluation()
    cleanup_dir: Path | None = None
    summary: dict
    if helper is not None:
        data_path, cleanup_dir = _prepare_eval_data_dir(test_csv.resolve())
        started = time.perf_counter()
        try:
            _call_kaggle_evaluation_test(helper, model_cls, data_path)
        finally:
            if cleanup_dir is not None:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
        summary = {
            "mode": "kaggle_evaluation",
            "backend": args.backend,
            "requested_backend": args.backend,
            "candidates": candidates,
            "count": len(_iter_test_rows(test_csv)),
            "total_elapsed_seconds": round(time.perf_counter() - started, 3),
            "helper": getattr(helper, "__file__", "kaggle_evaluation"),
        }
    else:
        summary = run_local_mock_loop(
            model_cls=model_cls,
            test_csv=test_csv,
            output_dir=output_dir,
            backend=args.backend,
            candidates=candidates,
        )

    (output_dir / "submission_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _print_summary(summary)


if __name__ == "__main__":
    main()
