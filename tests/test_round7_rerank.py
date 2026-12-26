"""Round 7 Stage-2 coverage, official-view ranking, and watermark OCR recovery."""

from __future__ import annotations

from PIL import Image

from picgen.generate.pipeline import (
    PALIGEMMA_EVAL_ALL_CANDIDATES_MAX,
    DiffusionSvgBackend,
    ocr_metrics_are_dirty,
    ocr_text_looks_like_watermark,
    official_mean_final,
    paligemma_selection_key,
)


CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)
LATE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4f1ea"/>'
    '<circle cx="192" cy="192" r="48" fill="#224466"/>'
    "</svg>"
)
DIRTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
RECOVERED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f7f1e3"/>'
    '<rect x="40" y="40" width="120" height="80" fill="#c4a46a"/>'
    "</svg>"
)


class SequentialDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates
        self.calls = 0

    def generate_candidates(self, description: str):
        self.calls += 1
        shade = min(250, 20 + 30 * self.calls)
        return [Image.new("RGB", (32, 32), (shade, shade, shade))]


def _install(monkeypatch, fake):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    return fake


def _svg_for_shade(image: Image.Image) -> str:
    shade = image.getpixel((0, 0))[0]
    if shade >= 200:
        return LATE_SVG
    if shade >= 140:
        return CLEAN_SVG
    return DIRTY_SVG


def test_round7_eval_all_constant_covers_c6():
    assert PALIGEMMA_EVAL_ALL_CANDIDATES_MAX >= 8


def test_watermark_ocr_text_is_dirty_even_under_char_limit():
    assert ocr_text_looks_like_watermark("@art")
    assert ocr_text_looks_like_watermark("@art_of_desert")
    assert ocr_text_looks_like_watermark("@the_green_man")
    assert ocr_metrics_are_dirty({"ocr_chars": 4, "ocr_penalty": 1.0, "ocr_text": "@art"})
    assert ocr_metrics_are_dirty({"ocr_chars": 0, "ocr_penalty": 1.0, "probe_failed": True})
    assert not ocr_metrics_are_dirty({"ocr_chars": 0, "ocr_penalty": 1.0, "ocr_text": ""})


def test_c6_paligemma_rerank_scores_every_generated_candidate(monkeypatch):
    fake = SequentialDiffusion(candidates=6, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _svg_for_shade)

    def fake_score(svg_code: str, **kwargs):
        if svg_code == LATE_SVG:
            quality = 0.91
        elif svg_code == CLEAN_SVG:
            quality = 0.80
        else:
            quality = 0.55
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(
        candidates=6,
        seed=42,
        paligemma_rerank=True,
        preprocess_aware_rerank=True,
    )
    svg = backend.generate("score every c6 candidate")
    assert svg == LATE_SVG
    assert fake.calls == 6
    assert backend.last_rerank_summary["candidates_total"] == 6
    assert backend.last_rerank_summary["stage2_evaluated"] == 6
    assert len(backend.last_rerank_stats) == 6


def test_stage2_selects_higher_official_mean_over_balanced_weaker_views(monkeypatch):
    fake = SequentialDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: DIRTY_SVG if image.getpixel((0, 0))[0] < 80 else CLEAN_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        if svg_code == DIRTY_SVG:
            quality = 0.62 if preprocess else 0.90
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
    assert official_mean_final({"final": 0.90}, {"final": 0.62}) > official_mean_final(
        {"final": 0.72}, {"final": 0.72}
    )
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        paligemma_rerank=True,
        preprocess_aware_rerank=True,
    )
    svg = backend.generate("prefer official OFF/ON mean")
    assert svg == DIRTY_SVG
    selected = backend.last_rerank_summary
    assert selected["selected_final_off"] == 0.90
    assert selected["selected_final_on"] == 0.62
    other = [item for item in backend.last_rerank_stats if item.get("final") != selected.get("selected_final_off")]
    assert other
    winner_key = paligemma_selection_key(
        {
            "ocr_clean": True,
            "raw_view": {"final": 0.90},
            "preprocessed_view": {"final": 0.62},
            "metrics": {"aesthetic": 0.90},
            "score": 0.76,
        }
    )
    loser_key = paligemma_selection_key(
        {
            "ocr_clean": True,
            "raw_view": {"final": 0.72},
            "preprocessed_view": {"final": 0.72},
            "metrics": {"aesthetic": 0.72},
            "score": 0.72,
        }
    )
    assert winner_key > loser_key


def test_watermark_handle_candidate_loses_to_clean_svg(monkeypatch):
    fake = SequentialDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: DIRTY_SVG if image.getpixel((0, 0))[0] < 80 else CLEAN_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        dirty = svg_code == DIRTY_SVG
        quality = 0.93 if dirty else 0.70
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 4 if dirty else 0,
            "ocr_text": "@art" if dirty else "",
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=2, paligemma_rerank=True, preprocess_aware_rerank=True)
    assert backend.generate("reject short watermark handle") == CLEAN_SVG
    dirty = [item for item in backend.last_rerank_stats if item.get("ocr_clean") is False]
    assert dirty


def test_overlay_suppression_recovers_when_every_candidate_is_ocr_dirty(monkeypatch):
    fake = SequentialDiffusion(candidates=1, seed=42)
    _install(monkeypatch, fake)

    def fake_vectorize(image, n_colors=6, suppress_overlays=False, **_kwargs):
        shade = image.getpixel((0, 0))[0] if hasattr(image, "getpixel") else 0
        if suppress_overlays or shade != 50:
            return RECOVERED_SVG
        return DIRTY_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)
    monkeypatch.setattr(
        "picgen.generate.pipeline.suppress_text_overlays",
        lambda image, **_kwargs: Image.new("RGB", (32, 32), (210, 210, 210)),
    )

    def fake_score(svg_code: str, **kwargs):
        clean = svg_code == RECOVERED_SVG
        quality = 0.77 if clean else 0.88
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "ocr_penalty": 1.0 if clean else 0.12,
            "ocr_chars": 0 if clean else 14,
            "ocr_text": "" if clean else "@art_of_desert",
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("recover watermarked desert dunes")
    assert svg == RECOVERED_SVG
    assert any(item.get("ocr_clean") for item in backend.last_rerank_stats)
