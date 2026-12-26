"""Wave 2 integration: Model wiring, hybrid pooling, eval reports, packaging."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from picgen.generate.llm_svg import should_route_to_llm_svg, synthesize_geometric_svg
from picgen.model import Model
from picgen.postprocess.metric_opt import MetricOptConfig
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
HIGH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="64" fill="#336699"/>'
    "</svg>"
)
ABSTRACT_PROMPT = "crimson rectangles forming a chaotic grid"
LANDSCAPE_PROMPT = "a purple forest at dusk"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_kaggle_eval = _load_script("run_kaggle_eval")
package_kaggle = _load_script("package_kaggle")


class RecordingDiffusionBackend:
    last_kwargs: dict = {}

    def __init__(self, weights_dir=None, **kwargs):
        RecordingDiffusionBackend.last_kwargs = {"weights_dir": weights_dir, **kwargs}
        self.weights_dir = weights_dir
        self.kwargs = kwargs
        self.released = False
        self.svg = LOW_SVG

    def generate(self, description: str, questions=None) -> str:
        return self.svg

    def release(self) -> None:
        self.released = True

    def unload(self) -> None:
        self.release()

    def cancel_generation(self) -> None:
        return None

    def best_completed_svg(self) -> str | None:
        return self.svg


def _fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
    final = 0.91 if "eeeeee" in svg_code or svg_code == HIGH_SVG else 0.22
    if svg_code == DEFAULT_SVG:
        final = 0.05
    return {
        "final": final,
        "aesthetic": final,
        "vqa": final,
        "vqa_adjusted": final,
        "ocr_penalty": 1.0,
        "svg_bytes": len(svg_code.encode("utf-8")),
        "apply_preprocess": bool(kwargs.get("apply_preprocess")),
    }


def test_model_predict_signature_stays_backward_compatible():
    model = Model(backend="template", timeout_seconds=5)
    svg = model.predict("a snowy plain")
    SVGConstraints().validate_svg(svg)
    svg_with_questions = model.predict(
        "a snowy plain",
        questions=[{"question": "Is there snow?", "answer": "yes"}],
    )
    SVGConstraints().validate_svg(svg_with_questions)


def test_model_forwards_wave1_kwargs_to_diffusion_backend(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    model = Model(
        backend="diffusion",
        timeout_seconds=5,
        steps=20,
        guidance_scale=6.0,
        preprocess_aware_rerank=False,
        dual_vectorizer=True,
        vectorizers=("opencv", "vtracer"),
        metric_opt=True,
        metric_opt_raster_enhance=True,
        aesthetic_weight=0.4,
        alignment_weight=0.6,
        ocr_weight=0.25,
        time_budget_s=12.5,
        early_stop_score=0.88,
        hybrid_llm_svg=False,
        paligemma_rerank=True,
        candidates=4,
    )
    kwargs = RecordingDiffusionBackend.last_kwargs
    assert kwargs["steps"] == 20
    assert kwargs["guidance_scale"] == 6.0
    assert kwargs["preprocess_aware_rerank"] is False
    assert kwargs["dual_vectorizer"] is True
    assert tuple(kwargs["vectorizers"]) == ("opencv", "vtracer")
    assert kwargs["aesthetic_weight"] == 0.4
    assert kwargs["alignment_weight"] == 0.6
    assert kwargs["ocr_penalty_weight"] == 0.25
    assert kwargs["time_budget_seconds"] == 12.5
    assert kwargs["early_stop_score"] == 0.88
    assert kwargs["candidates"] == 4
    assert kwargs["paligemma_rerank"] is True
    metric_opt = kwargs["metric_opt"]
    assert isinstance(metric_opt, MetricOptConfig)
    assert metric_opt.enabled is True
    assert metric_opt.raster_enhance is True
    assert model.hybrid_llm_svg is False
    SVGConstraints().validate_svg(model.predict(LANDSCAPE_PROMPT))


def test_model_omitted_steps_are_not_forced(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    Model(backend="diffusion", timeout_seconds=5)
    kwargs = RecordingDiffusionBackend.last_kwargs
    assert "steps" not in kwargs
    assert "guidance_scale" not in kwargs
    assert kwargs["preprocess_aware_rerank"] is True
    assert kwargs["dual_vectorizer"] is False


def test_hybrid_llm_svg_only_wins_when_it_scores_higher(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    monkeypatch.setattr("picgen.eval.score.score_item", _fake_score)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)
    monkeypatch.setattr("picgen.model.llm_svg_available", lambda weights_dir=None: True)

    def _available_llm(self, *args, **kwargs):
        self.available = True

    monkeypatch.setattr("picgen.generate.llm_svg.LLMSVGBackend.__init__", _available_llm)

    RecordingDiffusionBackend.last_kwargs = {}
    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True, preprocess_aware_rerank=True)
    assert should_route_to_llm_svg(ABSTRACT_PROMPT)
    geometric = synthesize_geometric_svg(ABSTRACT_PROMPT)
    SVGConstraints().validate_svg(geometric)

    # Diffusion starts low; geometric / LLM candidate can win on score.
    model._backend._inner.svg = LOW_SVG
    monkeypatch.setattr(
        "picgen.generate.llm_svg.LLMSVGBackend.generate",
        lambda self, description, questions=None: HIGH_SVG,
    )
    won = model.predict(ABSTRACT_PROMPT)
    assert won == HIGH_SVG
    assert model.last_hybrid is not None
    assert model.last_hybrid["routed"] is True
    assert model.last_hybrid["selected"] == "llm_svg"

    # A stronger diffusion SVG must not be overridden.
    model._backend._inner.svg = HIGH_SVG
    monkeypatch.setattr(
        "picgen.generate.llm_svg.LLMSVGBackend.generate",
        lambda self, description, questions=None: LOW_SVG,
    )
    kept = model.predict(ABSTRACT_PROMPT)
    assert kept == HIGH_SVG
    assert model.last_hybrid["selected"] == "diffusion"


def test_hybrid_llm_svg_does_not_route_landscape_prompts(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    called = {"llm": 0}

    def _boom(self, description, questions=None):
        called["llm"] += 1
        return HIGH_SVG

    monkeypatch.setattr("picgen.generate.llm_svg.LLMSVGBackend.generate", _boom)
    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True)
    model._backend._inner.svg = LOW_SVG
    svg = model.predict(LANDSCAPE_PROMPT)
    assert svg == LOW_SVG
    assert called["llm"] == 0
    assert model.last_hybrid["routed"] is False


def test_model_release_unloads_backends_and_is_idempotent(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True)
    inner = model._backend._inner
    model.release()
    assert inner.released is True
    model.unload()
    model.release()

    template = Model(backend="template", timeout_seconds=5)
    template.release()
    SVGConstraints().validate_svg(template.predict("a snowy plain"))


def test_run_kaggle_eval_cli_accepts_wave2_flags():
    args = run_kaggle_eval.parse_args(
        [
            "--dataset",
            "holdout",
            "--systems",
            "default_svg,template",
            "--preprocess-aware-rerank",
            "--dual-vectorizer",
            "--metric-opt",
            "--metric-opt-raster-enhance",
            "--hybrid-llm-svg",
            "--aesthetic-weight",
            "0.4",
            "--alignment-weight",
            "0.6",
            "--time-budget-s",
            "30",
            "--early-stop-score",
            "0.9",
            "--train-csv",
            "data/val/kaggle_holdout/train.csv",
            "--questions-csv",
            "data/val/kaggle_holdout/questions.csv",
            "--skip-score",
            "--results-from",
            "/tmp/svgs",
        ]
    )
    assert args.dataset == "holdout"
    assert args.preprocess_aware_rerank is True
    assert args.dual_vectorizer is True
    assert args.metric_opt_raster_enhance is True
    assert args.hybrid_llm_svg is True
    assert args.aesthetic_weight == 0.4
    assert args.alignment_weight == 0.6
    assert args.time_budget_s == 30.0
    assert args.early_stop_score == 0.9
    assert args.train_csv.endswith("train.csv")
    assert args.skip_score is True

    off = run_kaggle_eval.parse_args(["--no-preprocess-aware-rerank"])
    assert off.preprocess_aware_rerank is False
    assert off.paligemma_rerank is False

    pg = run_kaggle_eval.parse_args(["--paligemma-rerank", "--no-paligemma-rerank"])
    assert pg.paligemma_rerank is False
    pg_on = run_kaggle_eval.parse_args(["--paligemma-rerank"])
    assert pg_on.paligemma_rerank is True

    # Existing flags stay valid.
    legacy = run_kaggle_eval.parse_args(["--datasets", "official,val", "--ocr-guard", "--preprocess"])
    assert legacy.datasets == "official,val"
    assert legacy.ocr_guard is True
    assert legacy.preprocess is True


def test_run_kaggle_eval_holdout_dry_run_and_explicit_csv(tmp_path: Path):
    weights = tmp_path / "weights"
    weights.mkdir()
    dry_out = tmp_path / "holdout-dry"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_kaggle_eval.py"),
            "--dry-run",
            "--dataset",
            "holdout",
            "--systems",
            "default_svg,template",
            "--weights-dir",
            str(weights),
            "--output",
            str(dry_out),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    report = json.loads((dry_out / "kaggle_eval_report.json").read_text(encoding="utf-8"))
    assert report["datasets_requested"] == ["holdout"]
    assert "kaggle_holdout" in str(report.get("datasets") or completed.stdout) or "Holdout" in (
        dry_out / "kaggle_eval_report.md"
    ).read_text(encoding="utf-8")
    markdown = (dry_out / "kaggle_eval_report.md").read_text(encoding="utf-8")
    assert "holdout" in markdown.lower() or "Holdout 30" in markdown

    csv_out = tmp_path / "csv-dry"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_kaggle_eval.py"),
            "--dry-run",
            "--train-csv",
            str(ROOT / "data" / "val" / "kaggle_holdout" / "train.csv"),
            "--questions-csv",
            str(ROOT / "data" / "val" / "kaggle_holdout" / "questions.csv"),
            "--systems",
            "template",
            "--weights-dir",
            str(weights),
            "--output",
            str(csv_out),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    csv_report = json.loads((csv_out / "kaggle_eval_report.json").read_text(encoding="utf-8"))
    assert csv_report["datasets_requested"] == ["custom"]


def test_run_kaggle_eval_reports_fallback_count_bottom5_and_categories(tmp_path: Path):
    descriptions = tmp_path / "descriptions.csv"
    questions = tmp_path / "questions.csv"
    descriptions.write_text(
        "id,description,category\n"
        "tiny001,a purple forest at dusk,landscapes\n"
        "tiny002,flat geometric triangles in cobalt and gold,abstract\n"
        "tiny003,gray wool coat with a faux fur collar,fashion\n",
        encoding="utf-8",
    )
    questions.write_text(
        "id,question,choices,answer\n"
        'tiny001,Is the forest purple?,"[""yes"", ""no""]",yes\n'
        'tiny002,Are the shapes triangles?,"[""yes"", ""no""]",yes\n'
        'tiny003,Is the coat gray?,"[""yes"", ""no""]",yes\n',
        encoding="utf-8",
    )
    weights = tmp_path / "isolated-weights"
    weights.mkdir()
    output = tmp_path / "eval"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_kaggle_eval.py"),
            "--descriptions",
            str(descriptions),
            "--questions",
            str(questions),
            "--systems",
            "default_svg,template",
            "--weights-dir",
            str(weights),
            "--output",
            str(output),
            "--timeout",
            "10",
            "--preprocess-aware-rerank",
            "--hybrid-llm-svg",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    report = json.loads((output / "kaggle_eval_report.json").read_text(encoding="utf-8"))
    markdown = (output / "kaggle_eval_report.md").read_text(encoding="utf-8")
    custom = report["datasets"]["custom"]
    assert "fallback_count" in report
    for system_name, payload in custom["systems"].items():
        assert "fallback_count" in payload
        assert "bottom5" in payload
        assert len(payload["bottom5"]) == 3
        first = payload["bottom5"][0]
        for key in ("id", "category", "final", "vqa_adj", "aesthetic", "ocr_pen", "svg_bytes", "description"):
            assert key in first
        by_category = payload["metrics"]["by_category"]
        assert set(by_category) >= {"landscapes", "abstract", "fashion"}
        for stats in by_category.values():
            for key in (
                "mean_final",
                "mean_vqa_adj",
                "mean_aesthetic",
                "mean_ocr_pen",
                "mean_svg_bytes",
                "mean_gen_s",
                "fallback_count",
            ):
                assert key in stats
        if system_name == "default_svg":
            assert payload["fallback_count"] == 0
    assert "fallback" in markdown
    assert "lowest-scoring prompts" in markdown
    assert "mean_vqa_adj" in markdown


def test_package_kaggle_includes_holdout_and_omits_weights_by_default(tmp_path: Path):
    output = tmp_path / "bundle"
    weights = tmp_path / "empty-weights"
    weights.mkdir()
    (weights / "sd-turbo").mkdir()
    (weights / "sd-turbo" / "marker.txt").write_text("weights", encoding="utf-8")
    package_kaggle.main(
        [
            "--output",
            str(output),
            "--weights-dir",
            str(weights),
            "--repo-root",
            str(ROOT),
        ]
    )
    assert (output / "data" / "official" / "train.csv").is_file()
    assert (output / "data" / "val" / "kaggle_holdout" / "train.csv").is_file()
    assert (output / "data" / "val" / "kaggle_holdout" / "questions.csv").is_file()
    assert not (output / "weights").exists()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    files = manifest.get("files") or []
    assert any(path.endswith("data/val/kaggle_holdout/train.csv") for path in files)
    assert any(path.endswith("data/val/kaggle_holdout/questions.csv") for path in files)
    assert not any(path.startswith("weights/") for path in files)

    with_weights = tmp_path / "bundle-weights"
    package_kaggle.main(
        [
            "--output",
            str(with_weights),
            "--weights-dir",
            str(weights),
            "--repo-root",
            str(ROOT),
            "--include-weights",
        ]
    )
    assert (with_weights / "weights" / "sd-turbo" / "marker.txt").is_file()


def test_round1_notebook_mentions_eval_matrix_and_no_submission():
    notebook = json.loads((ROOT / "notebooks" / "kaggle_full_eval.ipynb").read_text(encoding="utf-8"))
    text = package_kaggle.notebook_source_text(notebook)
    assert "paligemma2-10b-mix-448" in text
    assert "sd-turbo-r10-c4-pg" in text
    assert "sd-turbo-r10-c6-pg" in text
    assert "sd-turbo-r10-c8-pg" in text
    assert "--paligemma-rerank" in text
    assert "--require-real-scores" in text
    assert "kaggle_holdout" in text or "--dataset\", \"holdout\"" in text or '"holdout"' in text
    assert "picgen_full_eval_summary.md" in text
    assert "picgen_full_eval_summary.csv" in text
    assert "--score-both-preprocess" in text
    assert "--paligemma-rerank" in text
    assert "never submits" in text.lower() or "Competition submission: none" in text
    assert "--require-real-scores" in text
