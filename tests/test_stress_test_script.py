from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stress_test.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_stress_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stress_prompts_include_long_and_edge_cases():
    module = _load_script()
    prompts = module.STRESS_PROMPTS
    assert any(len(prompt.split()) > 80 or len(prompt) > 300 for prompt in prompts)
    assert "" in prompts
    assert any(any(ord(ch) > 127 for ch in prompt) for prompt in prompts)
    assert module.VERSION7_CONFIG["backend"] == "diffusion"
    assert module.VERSION7_CONFIG["vectorizer"] == "opencv"
    assert module.VERSION7_CONFIG["paligemma_rerank"] is False
    assert module.VERSION7_CONFIG["preprocess_aware_rerank"] is True
    assert module.VERSION7_CONFIG["candidates"] == 4
    assert module.VERSION7_CONFIG["time_budget_s"] == 50.0
    assert module.VERSION7_CONFIG["timeout_seconds"] == 240.0


def test_stress_prompt_generator_builds_500_unique_diverse_prompts():
    module = _load_script()
    prompts = module.build_unique_prompts(500)
    assert len(prompts) == 500
    assert len(set(prompts)) == 500
    joined = "\n".join(prompts)
    assert "a purple forest at dusk" in prompts
    assert any(len(prompt.split()) > 80 for prompt in prompts)
    assert any(any(ord(ch) > 127 for ch in prompt) for prompt in prompts)
    assert any(prompt.strip() == "" for prompt in prompts)
    lowered = joined.lower()
    for needle in ("valley", "fox", "library", "teapot", "polygons", "forest"):
        assert needle in lowered


def test_stress_svg_validator_enforces_full_constraints():
    module = _load_script()
    from picgen.svg.fallback import DEFAULT_SVG

    ok, reason = module.validate_generated_svg(DEFAULT_SVG)
    assert ok is True
    assert reason == ""
    bad, bad_reason = module.validate_generated_svg("<svg><script>alert(1)</script></svg>")
    assert bad is False
    assert bad_reason
    huge = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#000"/>' * 400)
        + "</svg>"
    )
    oversize, oversize_reason = module.validate_generated_svg(huge)
    assert oversize is False
    assert "size" in oversize_reason.lower() or oversize_reason


def test_stress_script_refuses_submission_output_paths(tmp_path):
    module = _load_script()
    for name in ("submission.csv", "submission.parquet"):
        try:
            module._assert_safe_output_path(tmp_path / name)
        except SystemExit as exc:
            assert "never creates a Kaggle submission file" in str(exc)
        else:
            raise AssertionError(f"expected refusal for {name}")


def test_stress_script_runs_with_template_backend(tmp_path, monkeypatch):
    module = _load_script()
    output = tmp_path / "stress_report.json"
    monkeypatch.chdir(tmp_path)
    exit_code = module.main(
        [
            "--prompts",
            "6",
            "--backend",
            "template",
            "--output",
            str(output),
            "--timeout",
            "5",
        ]
    )
    assert exit_code == 0
    assert output.is_file()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["prompts"] == 6
    assert report["summary"]["unique_prompts"] == 6
    assert report["summary"]["invalid_svg_count"] == 0
    assert report["summary"]["valid_svg_count"] == 6
    assert report["summary"]["wrote_submission_file"] is False
    assert len(report["prompts"]) == 6
    assert len({row["prompt"] for row in report["prompts"]}) == 6
    assert "rss_mb_slope_per_prompt" in report["summary"]
    assert "fd_count_end" in report["summary"]
    assert "thread_count_end" in report["summary"]
    assert "proc_threads_end" in report["summary"]
    assert "tmp_used_mb_delta" in report["summary"]
    assert "latency_s_p95" in report["summary"]
    assert not (tmp_path / "submission.csv").exists()
    assert not (tmp_path / "submission.parquet").exists()
    from picgen.model import Model
    from picgen.svg.constraints import SVGConstraints

    checker = SVGConstraints()
    model = Model(backend="template", timeout_seconds=5)
    for row in report["prompts"]:
        assert row["svg_valid"] is True
        assert "rss_mb" in row
        assert "latency_s" in row
        assert "fd_count" in row
        assert "tmp_used_mb" in row
        assert "thread_count" in row
        svg = model.predict(row["prompt"])
        checker.validate_svg(svg)
        ok, reason = module.validate_generated_svg(svg)
        assert ok is True, reason
        assert row["svg_bytes"] <= 10000
