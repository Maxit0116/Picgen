from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ablation_report.py"

OFFLINE_CONFIGS = [
    "default_svg",
    "template",
    "template_ocr_guard",
    "template_metric_opt",
    {
        "name": "broken_backend",
        "backend": "not_a_real_backend",
        "simulate_error": "simulated ablation failure: missing vectorizer weights",
    },
]


def _run_ablation(tmp_path: Path, extra_args: list[str] | None = None) -> tuple[Path, Path, subprocess.CompletedProcess[str]]:
    markdown_path = tmp_path / "ablation_report.md"
    command = [
        sys.executable,
        str(SCRIPT),
        "--datasets",
        "official,val",
        "--limit",
        "43",
        "--timeout",
        "10",
        "--preprocess",
        "--configs",
        json.dumps(OFFLINE_CONFIGS),
        "--output",
        str(markdown_path),
    ]
    if extra_args:
        command.extend(extra_args)
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    return markdown_path, markdown_path.with_suffix(".json"), completed


def test_cli_help():
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    help_text = completed.stdout
    assert "ablation" in help_text.lower()
    assert "--configs" in help_text
    assert "--preprocess" in help_text
    assert "--limit" in help_text
    assert "--weights-dir" in help_text
    assert "--datasets" in help_text
    assert "--output" in help_text


def test_offline_matrix_records_failures_and_selects_best(tmp_path: Path):
    markdown_path, json_path, completed = _run_ablation(tmp_path)
    assert markdown_path.exists()
    assert json_path.exists()
    assert "Wrote" in completed.stdout
    assert "broken_backend" in completed.stderr
    assert "simulated ablation failure: missing vectorizer weights" in completed.stderr

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Ablation matrix report" in markdown
    assert "Overall comparison" in markdown
    assert "Failed or timed-out experiments" in markdown
    assert "default_svg" in markdown
    assert "template" in markdown
    assert "template_ocr_guard" in markdown
    assert "template_metric_opt" in markdown
    assert "broken_backend" in markdown
    assert "simulated ablation failure: missing vectorizer weights" in markdown
    assert "landscapes" in markdown
    assert "abstract" in markdown
    assert "fashion" in markdown
    assert "animals" in markdown
    assert "by category" in markdown
    assert "Delta vs default_svg" in markdown
    assert "Delta vs template" in markdown

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["preprocess"] is True
    assert report["limit"] == 43
    assert report["config_names"] == [
        "default_svg",
        "template",
        "template_ocr_guard",
        "template_metric_opt",
        "broken_backend",
    ]
    assert set(report["datasets"]) == {"official", "val"}
    assert report["failed_experiments"]
    failed_names = {(item["dataset"], item["config"]) for item in report["failed_experiments"]}
    assert ("official", "broken_backend") in failed_names
    assert ("val", "broken_backend") in failed_names
    for item in report["failed_experiments"]:
        assert item["status"] == "failed"
        assert "simulated ablation failure: missing vectorizer weights" in item["error"]

    recommendation = report["recommendation"]
    assert recommendation["dataset"] == "val"
    assert recommendation["config"] in {
        "default_svg",
        "template",
        "template_ocr_guard",
        "template_metric_opt",
    }
    assert recommendation["config"] != "broken_backend"
    assert recommendation["delta_vs_default_svg"] is not None
    assert recommendation["delta_vs_template"] is not None
    assert "mean_final" in recommendation["delta_vs_default_svg"]
    assert "mean_final" in recommendation["delta_vs_template"]

    official = report["datasets"]["official"]
    val = report["datasets"]["val"]
    assert official["count"] == 15
    assert val["count"] == 43
    assert set(official["experiments"]) == set(report["config_names"])

    broken = official["experiments"]["broken_backend"]
    assert broken["status"] == "failed"
    assert broken["error"] == "RuntimeError: simulated ablation failure: missing vectorizer weights"
    assert broken["metrics"]["mean_final"] is None

    template = official["experiments"]["template"]
    assert template["status"] == "ok"
    assert template["resolved_backend"] == "template"
    assert template["ocr_guard"] is False
    metrics = template["metrics"]
    for key in (
        "mean_final",
        "mean_vqa",
        "mean_aesthetic",
        "mean_ocr_penalty",
        "fail_count",
        "score_sources",
        "by_category",
    ):
        assert key in metrics
    assert metrics["fail_count"] == 0
    assert metrics["apply_preprocess"] is True
    assert set(metrics["by_category"]) >= {"landscapes", "abstract", "fashion"}
    assert template["generation"]["mean_bytes"] is not None
    assert template["generation"]["mean_elapsed_seconds"] is not None

    ocr_cfg = official["experiments"]["template_ocr_guard"]
    metric_cfg = official["experiments"]["template_metric_opt"]
    assert ocr_cfg["ocr_guard"] is True
    assert metric_cfg["metric_opt"] is True
    assert ocr_cfg["status"] == "ok"
    assert metric_cfg["status"] == "ok"

    val_categories = set()
    for payload in val["experiments"].values():
        by_category = (payload.get("metrics") or {}).get("by_category") or {}
        val_categories.update(by_category)
    assert {"landscapes", "abstract", "fashion", "animals"} <= val_categories

    best_name = official["recommendation"]["config"]
    best_score = official["experiments"][best_name]["metrics"]["mean_final"]
    for name, payload in official["experiments"].items():
        if payload["status"] != "ok" or payload["metrics"].get("fail_count") != 0:
            continue
        assert payload["metrics"]["mean_final"] <= best_score
        assert name != "broken_backend"


def test_timeout_experiment_is_recorded(tmp_path: Path):
    markdown_path = tmp_path / "timeout_report.md"
    configs = [
        "default_svg",
        "template",
        {
            "name": "slow_backend",
            "backend": "template",
            "simulate_timeout": "simulated timeout after 0.01s budget",
        },
    ]
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--datasets",
            "official",
            "--limit",
            "2",
            "--timeout",
            "10",
            "--configs",
            json.dumps(configs),
            "--output",
            str(markdown_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    report = json.loads(markdown_path.with_suffix(".json").read_text(encoding="utf-8"))
    slow = report["datasets"]["official"]["experiments"]["slow_backend"]
    assert slow["status"] == "timeout"
    assert slow["error"] == "simulated timeout after 0.01s budget"
    assert report["recommendation"]["config"] in {"default_svg", "template"}
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "simulated timeout after 0.01s budget" in markdown
    assert "slow_backend" in completed.stderr
