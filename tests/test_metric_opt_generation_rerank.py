"""Generation-time CLIP / heuristic rerank helpers."""

from __future__ import annotations

from picgen.postprocess.metric_opt import (
    blend_rerank_views,
    inspect_metric_opt_ocr,
    score_generation_candidate,
    score_generation_view,
)

CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f2c14e"/>'
    '<circle cx="192" cy="192" r="80" fill="#2f5d50"/>'
    "</svg>"
)
def test_generation_view_never_loads_paligemma(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("generation-time rerank must not load PaliGemma")

    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.ocr.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.vqa.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.ocr._load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.vqa._load_paligemma", _boom)

    metrics = score_generation_view(CLEAN_SVG, description="a green circle on yellow")
    assert metrics["constraints_ok"] is True
    assert metrics["rerank_backend"] == "clip_heuristic"
    assert metrics["ocr_source"] == "heuristic"
    assert metrics["vqa_source"] in {"clip", "proxy"}
    assert 0.0 <= metrics["final"] <= 1.0


def test_inspect_metric_opt_ocr_uses_heuristic_only(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("metric opt OCR inspection must stay on the CPU heuristic")

    monkeypatch.setattr("picgen.eval.ocr.detect_text", _boom)
    report = inspect_metric_opt_ocr(CLEAN_SVG)
    assert report["source"] == "heuristic"
    assert "penalty" in report


def test_blend_rerank_views_averages_quality_and_keeps_worst_ocr():
    raw = {
        "aesthetic": 0.80,
        "vqa": 0.70,
        "ocr_penalty": 0.40,
        "ocr_chars": 12,
        "ocr_source": "heuristic",
        "final": 0.60,
        "apply_preprocess": False,
    }
    preprocessed = {
        "aesthetic": 0.60,
        "vqa": 0.90,
        "ocr_penalty": 1.0,
        "ocr_chars": 0,
        "ocr_source": "heuristic",
        "final": 0.75,
        "apply_preprocess": True,
    }
    blended = blend_rerank_views(raw, preprocessed)
    assert blended["aesthetic"] == 0.70
    assert blended["vqa"] == 0.80
    assert blended["ocr_penalty"] == 0.40
    assert blended["ocr_chars"] == 12
    assert blended["dual_view"] is True
    assert blended["apply_preprocess"] is True
    assert blended["vqa_adjusted"] == 0.32


def test_dual_view_generation_score_records_both_views():
    metrics = score_generation_candidate(
        CLEAN_SVG,
        description="a green circle on yellow",
        preprocess_aware_rerank=True,
    )
    assert metrics["dual_view"] is True
    assert metrics["raw_view"]["apply_preprocess"] is False
    assert metrics["preprocessed_view"]["apply_preprocess"] is True
    assert metrics["ocr_penalty"] == min(
        float(metrics["raw_view"]["ocr_penalty"]),
        float(metrics["preprocessed_view"]["ocr_penalty"]),
    )
