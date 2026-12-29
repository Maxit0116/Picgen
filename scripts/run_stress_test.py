#!/usr/bin/env python3
"""Long-loop Model.predict() memory / VRAM stress test.

Runs N consecutive predictions with the Version 7 Kaggle Package config and
records per-prompt telemetry. This script never writes submission.csv or
submission.parquet and never submits to Kaggle.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.model import Model
from picgen.runtime.offline import enable_offline_mode
from picgen.svg.constraints import SVGConstraints

# Exact Version 7 package wrapper defaults.
VERSION7_CONFIG: dict[str, Any] = {
    "backend": "diffusion",
    "timeout_seconds": 240.0,
    "time_budget_s": 50.0,
    "vectorizer": "opencv",
    "paligemma_rerank": False,
    "preprocess_aware_rerank": True,
    "candidates": 4,
}

FORBIDDEN_SUBMISSION_NAMES = {
    "submission.csv",
    "submission.parquet",
}

STRESS_PROMPTS: tuple[str, ...] = (
    "a purple forest at dusk",
    "a lighthouse overlooking the ocean",
    "gray wool coat with a faux fur collar",
    "crimson rectangles forming a chaotic grid",
    "a snowy plain",
    "black and white checkered pants",
    "a starlit night over snow-covered peaks",
    "khaki triangles and azure crescents",
    "a maroon dodecahedron interwoven with teal threads",
    "orange corduroy overalls",
    "",
    "   ",
    "a red circle",
    "日本語の森と夕焼けの灯台",
    "emoji prompt 🌲🌅 with a tiny cabin",
    "special chars: <svg> & \"quotes\" 'apostrophes' / \\ | ~ `",
    "tabs\tand\nnewlines in a lakeside village at dawn",
    (
        "a highly detailed panoramic landscape of a misty alpine valley at sunrise "
        "with layered pine forests, a winding turquoise river, distant snow peaks, "
        "wildflower meadows, wooden fences, and soft atmospheric perspective across "
        "the entire horizon under a pale gold sky with scattered cirrus clouds"
    ),
    (
        "fashion editorial of a tailored navy wool coat with oversized lapels, "
        "brushed silver buttons, a cream silk scarf, leather gloves, and a structured "
        "handbag standing on a rain-slick city sidewalk with reflected neon lights "
        "and long evening shadows stretching across the pavement"
    ),
    "a" * 400,
)

OFFICIAL_PROMPT_FILES: tuple[Path, ...] = (
    ROOT / "data" / "official" / "train.csv",
    ROOT / "data" / "official" / "test.csv",
    ROOT / "data" / "val" / "descriptions.csv",
    ROOT / "data" / "train" / "descriptions.csv",
    ROOT / "data" / "val" / "train.csv",
    ROOT / "data" / "val" / "kaggle_holdout" / "train.csv",
)

_LANDSCAPE_BITS = (
    "misty alpine valley",
    "sunlit desert canyon",
    "frozen coastal cliff",
    "quiet rice terrace",
    "stormy northern fjord",
    "moonlit olive grove",
    "foggy harbor at dawn",
    "wildflower meadow after rain",
)
_OBJECT_BITS = (
    "brass telescope",
    "ceramic teapot",
    "folded paper boat",
    "glass marble",
    "wooden chess knight",
    "copper lantern",
    "linen satchel",
    "silver pocket watch",
)
_ABSTRACT_BITS = (
    "overlapping translucent polygons",
    "spiral of cobalt arcs",
    "fractured gold lattice",
    "nested crimson rings",
    "scattered ivory triangles",
    "warped checkerboard ribbons",
    "floating gradient cubes",
    "interlocking teal crescents",
)
_ANIMAL_BITS = (
    "red fox",
    "snowy owl",
    "harbor seal",
    "monarch butterfly",
    "mountain goat",
    "painted turtle",
    "arctic hare",
    "kingfisher",
)
_ARCH_BITS = (
    "brutalist library",
    "glass greenhouse",
    "stone clock tower",
    "arched railway viaduct",
    "whitewashed chapel",
    "timber boathouse",
    "copper-roof observatory",
    "narrow canal warehouse",
)
_COLORS = (
    "amber",
    "indigo",
    "sage",
    "coral",
    "slate",
    "ivory",
    "ochre",
    "violet",
)
_LONG_PROMPT_TEMPLATE = (
    "a highly detailed cinematic illustration of {subject} in {setting} with layered "
    "foreground texture, mid-ground structure, distant atmospheric perspective, subtle "
    "weather, varied materials, precise color relationships, quiet negative space, "
    "and a coherent composition that remains readable as a compact vector drawing "
    "without lettering, logos, captions, watermarks, or decorative borders while "
    "preserving the main silhouette and the surrounding environment in {color} light "
    "during {moment} with additional descriptive detail about surface wear, reflections, "
    "and the overall mood of the scene for prompt index {index}"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run consecutive Model.predict() calls and record RAM/VRAM/FD telemetry. "
            "Never writes a Kaggle submission file."
        )
    )
    parser.add_argument("--prompts", type=int, default=100, help="Number of consecutive predict() calls")
    parser.add_argument(
        "--output",
        default="outputs/stress_test_report.json",
        help="JSON summary report path (must not be submission.csv or submission.parquet)",
    )
    parser.add_argument(
        "--backend",
        default=VERSION7_CONFIG["backend"],
        choices=["diffusion", "template", "auto"],
        help="Generation backend. Default matches Version 7 (diffusion).",
    )
    parser.add_argument("--weights-dir", default=None, help="Optional local weights root")
    parser.add_argument("--timeout", type=float, default=VERSION7_CONFIG["timeout_seconds"])
    parser.add_argument("--time-budget-s", type=float, default=VERSION7_CONFIG["time_budget_s"])
    parser.add_argument("--candidates", type=int, default=VERSION7_CONFIG["candidates"])
    parser.add_argument("--vectorizer", default=VERSION7_CONFIG["vectorizer"])
    parser.add_argument(
        "--paligemma-rerank",
        action=argparse.BooleanOptionalAction,
        default=VERSION7_CONFIG["paligemma_rerank"],
    )
    parser.add_argument(
        "--preprocess-aware-rerank",
        action=argparse.BooleanOptionalAction,
        default=VERSION7_CONFIG["preprocess_aware_rerank"],
    )
    return parser.parse_args(argv)


def _assert_safe_output_path(path: Path) -> None:
    name = path.name.lower()
    if name in FORBIDDEN_SUBMISSION_NAMES:
        raise SystemExit(
            f"Refusing to write {path}: this stress test never creates a Kaggle submission file."
        )


def _rss_mb() -> float:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes; macOS reports bytes.
        if sys.platform == "darwin":
            return float(usage) / (1024.0 * 1024.0)
        return float(usage) / 1024.0
    except Exception:
        return 0.0


def _fd_count() -> int:
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        try:
            return len(list(fd_dir.iterdir()))
        except OSError:
            return -1
    return -1


def _proc_thread_count() -> int | None:
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("Threads:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1])
    return None


def _tmp_disk_mb() -> dict[str, float]:
    usage = shutil.disk_usage("/tmp")
    return {
        "tmp_total_mb": round(usage.total / (1024.0 * 1024.0), 3),
        "tmp_used_mb": round(usage.used / (1024.0 * 1024.0), 3),
        "tmp_free_mb": round(usage.free / (1024.0 * 1024.0), 3),
    }


def _cuda_mb() -> dict[str, float | None]:
    empty = {
        "cuda_allocated_mb": None,
        "cuda_reserved_mb": None,
        "cuda_max_allocated_mb": None,
        "cuda_max_reserved_mb": None,
    }
    try:
        import torch
    except ImportError:
        return empty
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return empty
    try:
        if not cuda.is_available():
            return empty
        max_reserved = getattr(cuda, "max_memory_reserved", None)
        return {
            "cuda_allocated_mb": round(cuda.memory_allocated() / (1024.0 * 1024.0), 3),
            "cuda_reserved_mb": round(cuda.memory_reserved() / (1024.0 * 1024.0), 3),
            "cuda_max_allocated_mb": round(cuda.max_memory_allocated() / (1024.0 * 1024.0), 3),
            "cuda_max_reserved_mb": (
                round(max_reserved() / (1024.0 * 1024.0), 3) if callable(max_reserved) else None
            ),
        }
    except Exception:
        return empty


def _growth_slope(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(values) / n
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0.0:
        return 0.0
    return float(numerator / denominator)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _csv_prompts(path: Path) -> list[str]:
    if not path.is_file():
        return []
    prompts: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text = (row.get("description") or row.get("prompt") or "").strip()
            if text:
                prompts.append(text)
    return prompts


def _generated_prompt(index: int) -> str:
    family = index % 6
    color = _COLORS[index % len(_COLORS)]
    if family == 0:
        subject = _LANDSCAPE_BITS[index % len(_LANDSCAPE_BITS)]
        return f"{color} light over a {subject} with distant birds #{index}"
    if family == 1:
        subject = _OBJECT_BITS[index % len(_OBJECT_BITS)]
        return f"a {color} {subject} resting on a plain studio surface #{index}"
    if family == 2:
        subject = _ABSTRACT_BITS[index % len(_ABSTRACT_BITS)]
        return f"{subject} in {color} on a quiet field #{index}"
    if family == 3:
        subject = _ANIMAL_BITS[index % len(_ANIMAL_BITS)]
        return f"a {color} {subject} standing beside shallow water #{index}"
    if family == 4:
        subject = _ARCH_BITS[index % len(_ARCH_BITS)]
        return f"a {color} {subject} under a wide evening sky #{index}"
    subject = _LANDSCAPE_BITS[index % len(_LANDSCAPE_BITS)]
    setting = _ARCH_BITS[(index // 3) % len(_ARCH_BITS)]
    moment = ("sunrise", "noon", "dusk", "midnight")[index % 4]
    prompt = _LONG_PROMPT_TEMPLATE.format(
        subject=subject,
        setting=setting,
        color=color,
        moment=moment,
        index=index,
    )
    if index % 17 == 0:
        prompt = f"  {prompt}  "
    if index % 19 == 0:
        prompt = f"{prompt} — café / naïve / 東京 / ★"
    return prompt


def build_unique_prompts(count: int) -> list[str]:
    """Return ``count`` distinct prompts covering official, generated, and edge cases."""
    needed = max(1, int(count))
    prompts: list[str] = []
    seen: set[str] = set()

    def _add(prompt: str) -> None:
        if prompt in seen:
            return
        seen.add(prompt)
        prompts.append(prompt)

    for prompt in STRESS_PROMPTS:
        _add(prompt)
    for path in OFFICIAL_PROMPT_FILES:
        for prompt in _csv_prompts(path):
            _add(prompt)

    index = 0
    while len(prompts) < needed:
        _add(_generated_prompt(index))
        index += 1
        if index > needed * 20:
            raise RuntimeError(f"failed to build {needed} unique stress prompts")
    selected = prompts[:needed]
    if len(set(selected)) != len(selected):
        raise RuntimeError("stress prompt generator produced duplicate prompts")
    return selected


def validate_generated_svg(svg: Any, constraints: SVGConstraints | None = None) -> tuple[bool, str]:
    """Validate one predict() result against the full competition SVGConstraints."""
    checker = constraints or SVGConstraints()
    if not isinstance(svg, str):
        return False, "svg is not a string"
    try:
        checker.validate_svg(svg)
    except Exception as exc:  # noqa: BLE001 - record the validator message
        return False, str(exc)
    encoded = svg.encode("utf-8")
    if len(encoded) > checker.max_svg_size:
        return False, "SVG exceeds allowed size"
    return True, ""


def _snapshot() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "rss_mb": round(_rss_mb(), 3),
        "fd_count": _fd_count(),
        "thread_count": threading.active_count(),
        "proc_threads": _proc_thread_count(),
    }
    payload.update(_tmp_disk_mb())
    payload.update(_cuda_mb())
    return payload


def run_stress_test(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    output_path = Path(args.output)
    _assert_safe_output_path(output_path)

    prompts_n = max(1, int(args.prompts))
    prompt_list = build_unique_prompts(prompts_n)
    model_kwargs: dict[str, Any] = {
        "backend": args.backend,
        "timeout_seconds": float(args.timeout),
        "time_budget_s": float(args.time_budget_s),
        "vectorizer": args.vectorizer,
        "paligemma_rerank": bool(args.paligemma_rerank),
        "preprocess_aware_rerank": bool(args.preprocess_aware_rerank),
        "candidates": int(args.candidates),
    }
    if args.weights_dir:
        model_kwargs["weights_dir"] = args.weights_dir

    print(
        "stress config: "
        + ", ".join(f"{key}={value}" for key, value in model_kwargs.items())
        + f", prompts={prompts_n}, unique_prompts={len(set(prompt_list))}"
    )
    init_started = time.perf_counter()
    model = Model(**model_kwargs)
    init_seconds = time.perf_counter() - init_started
    print(f"Model() init finished in {init_seconds:.3f}s backend={model.backend_name}")

    constraints = SVGConstraints()
    rows: list[dict[str, Any]] = []
    fallback_count = 0
    invalid_count = 0
    valid_count = 0
    rss_series: list[float] = []
    thread_series: list[int] = []
    latency_series: list[float] = []

    baseline = _snapshot()
    print(
        "baseline "
        f"rss_mb={baseline['rss_mb']} fd={baseline['fd_count']} "
        f"threads={baseline['thread_count']} proc_threads={baseline['proc_threads']} "
        f"tmp_used_mb={baseline['tmp_used_mb']} "
        f"cuda_allocated_mb={baseline['cuda_allocated_mb']}"
    )

    for index, prompt in enumerate(prompt_list):
        started = time.perf_counter()
        svg = model.predict(prompt)
        latency = time.perf_counter() - started
        valid, invalid_reason = validate_generated_svg(svg, constraints)
        if valid:
            valid_count += 1
        else:
            invalid_count += 1
        fallback = bool(getattr(model, "last_fallback", False))
        if fallback:
            fallback_count += 1
        snap = _snapshot()
        rss_series.append(float(snap["rss_mb"]))
        thread_series.append(int(snap["thread_count"]))
        latency_series.append(latency)
        row = {
            "index": index + 1,
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "prompt_tokens_approx": len(prompt.split()),
            "latency_s": round(latency, 4),
            "svg_bytes": len(svg.encode("utf-8")) if isinstance(svg, str) else 0,
            "svg_valid": valid,
            "svg_invalid_reason": invalid_reason,
            "fallback": fallback,
            "fallback_reason": getattr(model, "last_fallback_reason", ""),
            **snap,
        }
        rows.append(row)
        print(
            f"prompt {index + 1}/{prompts_n}: {latency:.3f}s "
            f"rss_mb={snap['rss_mb']} fd={snap['fd_count']} "
            f"threads={snap['thread_count']} "
            f"cuda_allocated_mb={snap['cuda_allocated_mb']} "
            f"cuda_reserved_mb={snap['cuda_reserved_mb']} "
            f"fallback={fallback} valid={valid} bytes={row['svg_bytes']}"
        )

    rss_slope = _growth_slope(rss_series)
    tmp_end = rows[-1]["tmp_used_mb"] if rows else baseline["tmp_used_mb"]
    summary = {
        "prompts": prompts_n,
        "unique_prompts": len(set(prompt_list)),
        "init_seconds": round(init_seconds, 4),
        "backend": model.backend_name,
        "config": model_kwargs,
        "fallback_count": fallback_count,
        "valid_svg_count": valid_count,
        "invalid_svg_count": invalid_count,
        "latency_s_mean": round(sum(latency_series) / len(latency_series), 4),
        "latency_s_min": round(min(latency_series), 4),
        "latency_s_max": round(max(latency_series), 4),
        "latency_s_p50": round(_percentile(latency_series, 50), 4),
        "latency_s_p95": round(_percentile(latency_series, 95), 4),
        "rss_mb_start": rows[0]["rss_mb"] if rows else baseline["rss_mb"],
        "rss_mb_end": rows[-1]["rss_mb"] if rows else baseline["rss_mb"],
        "rss_mb_growth": round((rows[-1]["rss_mb"] - rows[0]["rss_mb"]) if rows else 0.0, 3),
        "rss_mb_slope_per_prompt": round(rss_slope, 6),
        "fd_count_start": rows[0]["fd_count"] if rows else baseline["fd_count"],
        "fd_count_end": rows[-1]["fd_count"] if rows else baseline["fd_count"],
        "thread_count_start": rows[0]["thread_count"] if rows else baseline["thread_count"],
        "thread_count_end": rows[-1]["thread_count"] if rows else baseline["thread_count"],
        "thread_count_max": max(thread_series) if thread_series else baseline["thread_count"],
        "proc_threads_start": rows[0]["proc_threads"] if rows else baseline["proc_threads"],
        "proc_threads_end": rows[-1]["proc_threads"] if rows else baseline["proc_threads"],
        "tmp_used_mb_start": baseline["tmp_used_mb"],
        "tmp_used_mb_end": tmp_end,
        "tmp_used_mb_delta": round(float(tmp_end) - float(baseline["tmp_used_mb"]), 3),
        "cuda_allocated_mb_end": rows[-1]["cuda_allocated_mb"] if rows else baseline["cuda_allocated_mb"],
        "cuda_reserved_mb_end": rows[-1]["cuda_reserved_mb"] if rows else baseline["cuda_reserved_mb"],
        "cuda_max_allocated_mb_end": (
            rows[-1]["cuda_max_allocated_mb"] if rows else baseline["cuda_max_allocated_mb"]
        ),
        "cuda_max_reserved_mb_end": (
            rows[-1]["cuda_max_reserved_mb"] if rows else baseline["cuda_max_reserved_mb"]
        ),
        "wrote_submission_file": False,
    }
    report = {
        "baseline": baseline,
        "summary": summary,
        "prompts": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("summary:")
    for key, value in summary.items():
        print(f"  {key}={value}")
    print(f"wrote JSON report to {output_path}")

    releaser = getattr(model, "release", None)
    if callable(releaser):
        releaser()
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cwd = Path.cwd()
    before = {
        path.name
        for path in list(cwd.glob("submission.csv")) + list(cwd.glob("submission.parquet"))
    }
    run_stress_test(args)
    after = {
        path.name
        for path in list(cwd.glob("submission.csv")) + list(cwd.glob("submission.parquet"))
    }
    created = after - before
    if created:
        raise SystemExit(f"stress test unexpectedly created submission files: {sorted(created)}")
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir():
        leaked = [
            name
            for name in FORBIDDEN_SUBMISSION_NAMES
            if (kaggle_working / name).exists()
        ]
        if leaked:
            raise SystemExit(f"stress test unexpectedly created {leaked} under /kaggle/working")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
