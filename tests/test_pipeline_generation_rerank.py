"""Pipeline generation-time rerank stays off PaliGemma and scores both views."""

from __future__ import annotations

from PIL import Image

from picgen.generate.pipeline import DiffusionSvgBackend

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


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        return [Image.new("RGB", (32, 32), "#eeeeee")]


def test_default_generation_rerank_does_not_load_paligemma(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: FakeDiffusion(**kwargs))
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)

    def _boom(*_args, **_kwargs):
        raise AssertionError("generation-time candidate rerank must not load 10B PaliGemma")

    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.ocr.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.vqa.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.ocr._load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.vqa._load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.score.detect_text", _boom)
    monkeypatch.setattr("picgen.eval.score.score_vqa", _boom)

    backend = DiffusionSvgBackend(candidates=1, preprocess_aware_rerank=True)
    assert backend.paligemma_rerank is False
    svg = backend.generate("a blue circle on gray")
    assert svg == HIGH_SVG
    stats = backend.last_rerank_stats[-1]
    assert stats["rerank_backend"] == "clip_heuristic"
    assert stats["dual_view"] is True


def test_preprocess_aware_rerank_scores_raw_and_preprocessed_views(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: FakeDiffusion(**kwargs))
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)
    seen: list[bool] = []

    def fake_view(svg, description="", questions=None, item_id="", weights_dir=None, apply_preprocess=False):
        seen.append(bool(apply_preprocess))
        penalty = 0.35 if not apply_preprocess else 1.0
        final = 0.90 if not apply_preprocess else 0.80
        return {
            "final": final,
            "aesthetic": final,
            "vqa": final,
            "vqa_adjusted": final * penalty,
            "ocr_penalty": penalty,
            "ocr_chars": 10 if not apply_preprocess else 0,
            "ocr_source": "heuristic",
            "svg_bytes": len(svg.encode("utf-8")),
            "apply_preprocess": bool(apply_preprocess),
            "rerank_backend": "clip_heuristic",
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_generation_view", fake_view)
    backend = DiffusionSvgBackend(candidates=1, preprocess_aware_rerank=True)
    backend.generate("tiny dark strokes")
    assert seen == [False, True]
    stats = backend.last_rerank_stats[-1]
    assert stats["dual_view"] is True
    assert stats["ocr_penalty"] == 0.35
    assert stats["apply_preprocess"] is True


def test_raw_view_ocr_penalty_can_change_the_winner(monkeypatch):
    class TwoCandidates(FakeDiffusion):
        def generate_candidates(self, description: str):
            if int(self.seed) % 2 == 0:
                return [Image.new("RGB", (32, 32), "#111111")]
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = TwoCandidates(candidates=2, seed=42)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: LOW_SVG if image.getpixel((0, 0))[0] < 128 else HIGH_SVG,
    )

    def fake_view(svg, description="", questions=None, item_id="", weights_dir=None, apply_preprocess=False):
        if svg == LOW_SVG:
            # Official preprocess blurs the raw text-like strokes away.
            penalty = 0.20 if not apply_preprocess else 1.0
            quality = 0.92
        else:
            penalty = 1.0
            quality = 0.70
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "vqa_adjusted": quality * penalty,
            "ocr_penalty": penalty,
            "ocr_chars": 12 if penalty < 1.0 else 0,
            "svg_bytes": len(svg.encode("utf-8")),
            "apply_preprocess": bool(apply_preprocess),
            "rerank_backend": "clip_heuristic",
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_generation_view", fake_view)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        preprocess_aware_rerank=True,
        ocr_penalty_weight=1.0,
    )
    svg = backend.generate("letters hidden by preprocess")
    assert svg == HIGH_SVG


def test_paligemma_rerank_opt_in_uses_full_score_item(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: FakeDiffusion(**kwargs))
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)
    called = {"score_item": 0, "generation": 0}

    def fake_score(svg_code: str, **kwargs):
        called["score_item"] += 1
        return {
            "final": 0.8,
            "aesthetic": 0.8,
            "vqa": 0.8,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    def fake_generation(*_args, **_kwargs):
        called["generation"] += 1
        raise AssertionError("opt-in PaliGemma rerank should use score_item")

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    monkeypatch.setattr("picgen.generate.pipeline.score_generation_view", fake_generation)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("opt in")
    assert svg == HIGH_SVG
    assert called["score_item"] == 2
    assert called["generation"] == 0
