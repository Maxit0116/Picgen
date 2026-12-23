"""Console entry points."""

from __future__ import annotations

import runpy
from pathlib import Path


def main_infer() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "infer.py"
    runpy.run_path(str(script), run_name="__main__")


def main_eval() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"
    runpy.run_path(str(script), run_name="__main__")
