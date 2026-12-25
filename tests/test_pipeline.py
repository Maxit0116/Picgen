"""Round 5 two-stage dual-view PaliGemma candidate rerank."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from picgen.eval.aesthetic import find_clip_dir
from picgen.eval.ocr import find_paligemma_dir
from picgen.generate.pipeline import (
    DiffusionSvgBackend,
    dual_view_ocr_clean,
    dual_view_selection_score,
    ocr_metrics_are_dirty,
    paligemma_rank_key,
    resolve_scorer_weights_dir,
)
from picgen.runtime.offline import candidate_weight_roots

LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
HIGH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)
PERTURBED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4f1ea"/>'
    '<circle cx="192" cy="192" r="48" fill="#224466"/>'
    "</svg>"
)


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        if int(self.seed) % 2 == 0:
            return [Image.new("RGB", (32, 32), "#111111")]
        return [Image.new("RGB", (32, 32), "#eeeeee")]


def _install(monkeypatch, fake=None):
    backend = fake or FakeDiffusion()
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: backend)
    return backend


def test_ocr_dirty_helpers_flag_hallucinations_on_either_view():
    assert ocr_metrics_are_dirty({"ocr_chars": 5, "ocr_penalty": 1.0})
    assert ocr_metrics_are_dirty({"ocr_chars": 0, "ocr_penalty": 0.98})
    assert not ocr_metrics_are_dirty({"ocr_chars": 4, "ocr_penalty": 1.0})
    assert dual_view_ocr_clean(
        {"ocr_chars": 0, "ocr_penalty": 1.0},
        {"ocr_chars": 2, "ocr_penalty": 1.0},
    )
    assert not dual_view_ocr_clean(
        {"ocr_chars": 0, "ocr_penalty": 1.0},
        {"ocr_chars": 9, "ocr_penalty": 0.2},
    )
    assert paligemma_rank_key(True, 0.4) > paligemma_rank_key(False, 0.99)


def test_default_pipeline_keeps_paligemma_rerank_off(monkeypatch):
    _install(monkeypatch)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)

    def _boom(*_args, **_kwargs):
        raise AssertionError("default generation must not load PaliGemma 2 10B")

    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", _boom)
    backend = DiffusionSvgBackend(candidates=1)
    assert backend.paligemma_rerank is False
    assert backend.generate("a blue circle") == HIGH_SVG


def test_dual_view_ocr_rejection_prefers_clean_candidate(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: LOW_SVG if image.getpixel((0, 0))[0] < 128 else HIGH_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        if svg_code == LOW_SVG:
            # High Stage-2 quality, but PaliGemma hallucinates text on the raw view.
            return {
                "final": 0.93,
                "aesthetic": 0.93,
                "vqa": 0.93,
                "vqa_adjusted": 0.20,
                "ocr_penalty": 0.20,
                "ocr_chars": 14,
                "svg_bytes": len(svg_code.encode("utf-8")),
                "apply_preprocess": preprocess,
            }
        return {
            "final": 0.71,
            "aesthetic": 0.71,
            "vqa": 0.71,
            "vqa_adjusted": 0.71,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": preprocess,
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        paligemma_rerank=True,
        preprocess_aware_rerank=False,
    )
    svg = backend.generate("vector art with OCR hallucinations")
    assert svg == HIGH_SVG
    winner = max(backend.last_rerank_stats, key=lambda item: item["score"])
    assert winner["ocr_clean"] is True
    dirty = [item for item in backend.last_rerank_stats if item.get("ocr_clean") is False]
    assert dirty
    assert dirty[0]["score"] < winner["score"]


def test_ocr_hallucination_on_preprocessed_view_is_also_rejected(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: LOW_SVG if image.getpixel((0, 0))[0] < 128 else HIGH_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        if svg_code == LOW_SVG:
            chars = 11 if preprocess else 0
            penalty = 0.25 if preprocess else 1.0
            quality = 0.95
        else:
            chars = 0
            penalty = 1.0
            quality = 0.66
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": penalty,
            "ocr_chars": chars,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": preprocess,
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=2, paligemma_rerank=True, preprocess_aware_rerank=False)
    assert backend.generate("preprocessed OCR hallucination") == HIGH_SVG


def test_perturbation_fallback_recovers_ocr_clean_svg(monkeypatch):
    _install(monkeypatch)

    def fake_vectorize(image, n_colors=6, **_kwargs):
        if int(n_colors) == 8:
            return PERTURBED_SVG
        return LOW_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        clean = svg_code == PERTURBED_SVG
        quality = 0.80 if clean else 0.90
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0 if clean else 0.15,
            "ocr_chars": 0 if clean else 12,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=False)
    svg = backend.generate("all candidates hallucinate OCR")
    assert svg == PERTURBED_SVG
    assert any(item.get("perturbed") for item in backend.last_rerank_stats)
    assert any(item.get("ocr_clean") for item in backend.last_rerank_stats)


def test_paligemma_rerank_scores_both_views_even_when_preprocess_aware_is_off(monkeypatch):
    _install(monkeypatch)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)
    seen: list[bool] = []

    def fake_score(svg_code: str, **kwargs):
        seen.append(bool(kwargs.get("apply_preprocess")))
        return {
            "final": 0.8,
            "aesthetic": 0.8,
            "vqa": 0.8,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=False)
    assert backend.generate("dual view even with raw stage1") == HIGH_SVG
    assert seen == [False, True]


LOPSIDED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    '<circle cx="80" cy="80" r="30" fill="#aa3333"/>'
    "</svg>"
)
BALANCED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)


def _write_fake_paligemma(root: Path) -> Path:
    model_dir = root / "paligemma2-10b-mix-448"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-paligemma")
    return model_dir


def _write_fake_clip(root: Path) -> Path:
    model_dir = root / "clip-vit-large-patch14"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-clip")
    return model_dir


def test_resolve_scorer_weights_dir_never_returns_sd_turbo_snapshot(tmp_path: Path):
    snapshot = tmp_path / "weights" / "sd-turbo"
    snapshot.mkdir(parents=True)
    fake = FakeDiffusion()
    fake.weights_dir = None
    fake.weights_root = snapshot
    resolved = resolve_scorer_weights_dir(fake)
    assert resolved != str(snapshot)
    assert resolved == str(snapshot.parent)


def test_round5_snapshot_weights_root_finds_sibling_clip_and_paligemma(
    tmp_path: Path, monkeypatch
):
    weights = tmp_path / "weights"
    snapshot = weights / "sd-turbo"
    snapshot.mkdir(parents=True)
    clip_dir = _write_fake_clip(weights)
    paligemma_home = tmp_path / "paligemma-home"
    paligemma_home.mkdir()
    paligemma_dir = _write_fake_paligemma(paligemma_home)
    monkeypatch.setenv("PICGEN_WEIGHTS", str(paligemma_home))

    fake = FakeDiffusion(candidates=1)
    fake.weights_dir = None
    fake.weights_root = snapshot
    _install(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)

    seen: dict[str, object] = {}

    def tracking_find_paligemma(weights_dir=None):
        found = find_paligemma_dir(weights_dir)
        seen["paligemma_weights_dir"] = weights_dir
        seen["paligemma_dir"] = found
        return found

    def tracking_find_clip(weights_dir=None):
        found = find_clip_dir(weights_dir)
        seen["clip_weights_dir"] = weights_dir
        seen["clip_dir"] = found
        return found

    monkeypatch.setattr("picgen.eval.ocr.find_paligemma_dir", tracking_find_paligemma)
    monkeypatch.setattr("picgen.eval.aesthetic.find_clip_dir", tracking_find_clip)

    def fake_score(svg_code: str, **kwargs):
        weights_dir = kwargs.get("weights_dir")
        seen["score_weights_dir"] = weights_dir
        seen["clip_dir"] = find_clip_dir(weights_dir)
        seen["paligemma_dir"] = find_paligemma_dir(weights_dir)
        return {
            "final": 0.8,
            "aesthetic": 0.8,
            "vqa": 0.8,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "ocr_source": "heuristic",
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    roots = [path.resolve() for path in candidate_weight_roots(snapshot)]
    assert weights.resolve() in roots
    assert find_clip_dir(snapshot) == clip_dir.resolve()
    assert find_paligemma_dir(snapshot) == paligemma_dir.resolve()

    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=False)
    backend.diffusion = fake
    assert backend.generate("round 5 sibling weights") == HIGH_SVG
    scorer_dir = resolve_scorer_weights_dir(fake)
    assert scorer_dir != str(snapshot)
    assert Path(seen["clip_dir"]).resolve() == clip_dir.resolve()
    assert Path(seen["paligemma_dir"]).resolve() == paligemma_dir.resolve()
    assert find_clip_dir(scorer_dir) == clip_dir.resolve()
    assert find_paligemma_dir(scorer_dir) == paligemma_dir.resolve()


def test_last_rerank_stats_records_summary_fields(monkeypatch):
    _install(monkeypatch)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)

    def fake_score(svg_code: str, **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        quality = 0.64 if preprocess else 0.70
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "ocr_source": "heuristic",
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": preprocess,
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=False)
    assert backend.generate("record rerank stats") == HIGH_SVG
    summary = backend.last_rerank_summary
    for key in (
        "paligemma_rerank_enabled",
        "paligemma_loaded",
        "clip_loaded",
        "ocr_source",
        "selected_candidate_index",
        "selected_perturbed",
        "candidates_total",
        "candidates_clean",
        "selected_ocr_raw_chars",
        "selected_ocr_pre_chars",
        "selected_final_off",
        "selected_final_on",
    ):
        assert key in summary
        assert backend.last_rerank_stats[key] == summary[key]
    assert summary["paligemma_rerank_enabled"] is True
    assert summary["paligemma_loaded"] is False
    assert summary["clip_loaded"] is False
    assert summary["ocr_source"] == "heuristic"
    assert summary["selected_candidate_index"] == 0
    assert summary["selected_perturbed"] is False
    assert summary["candidates_total"] == 1
    assert summary["candidates_clean"] == 1
    assert summary["selected_ocr_raw_chars"] == 0
    assert summary["selected_ocr_pre_chars"] == 0
    assert summary["selected_final_off"] == 0.70
    assert summary["selected_final_on"] == 0.64


def test_require_paligemma_rerank_raises_when_model_unavailable(monkeypatch):
    _install(monkeypatch)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)
    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", lambda *_args, **_kwargs: None)

    def fake_score(svg_code: str, **kwargs):
        return {
            "final": 0.5,
            "aesthetic": 0.5,
            "vqa": 0.5,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(
        candidates=1,
        paligemma_rerank=True,
        require_paligemma_rerank=True,
        preprocess_aware_rerank=False,
    )
    with pytest.raises(RuntimeError, match="searched roots"):
        backend.generate("must load real paligemma")


def test_stage2_dual_view_ranking_prefers_balanced_off_on_scores(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: LOPSIDED_SVG if image.getpixel((0, 0))[0] < 128 else BALANCED_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        if svg_code == LOPSIDED_SVG:
            quality = 0.40 if preprocess else 0.95
        else:
            quality = 0.72
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": preprocess,
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    lopsided = dual_view_selection_score({"final": 0.95}, {"final": 0.40})
    balanced = dual_view_selection_score({"final": 0.72}, {"final": 0.72})
    assert balanced > lopsided
    backend = DiffusionSvgBackend(candidates=2, seed=42, paligemma_rerank=True, preprocess_aware_rerank=False)
    assert backend.generate("prefer balanced dual-view scores") == BALANCED_SVG
    assert backend.last_rerank_summary["selected_final_off"] == 0.72
    assert backend.last_rerank_summary["selected_final_on"] == 0.72

