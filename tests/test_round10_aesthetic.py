"""Round 10 abstract aesthetic recovery: compact masses and prettier selection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from picgen.generate.pipeline import (
    ABSTRACT_AESTHETIC_GAP,
    VECTORIZE_ABSTRACT_PROFILES,
    DiffusionSvgBackend,
    candidate_view_aesthetic,
    recover_abstract_aesthetic_winner,
)
from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.to_svg import image_to_svg


CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)
PRETTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4efe4"/>'
    '<polygon points="48,48 168,56 92,176" fill="#c3b091"/>'
    '<circle cx="280" cy="280" r="54" fill="#007fff"/>'
    "</svg>"
)
DENSE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#1b2430"/>'
    '<rect x="40" y="40" width="18" height="18" fill="#8a6a4a"/>'
    '<rect x="80" y="70" width="16" height="16" fill="#cbb89a"/>'
    '<rect x="120" y="110" width="14" height="14" fill="#6e5840"/>'
    "</svg>"
)
RICHER_BUT_UGLIER_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#ddd4c4"/>'
    '<rect x="60" y="60" width="40" height="40" fill="#aa8866"/>'
    "</svg>"
)

_KHAKI = (195, 176, 145)
_AZURE = (0, 127, 255)
_BEIGE = (245, 245, 220)


class TwoShadeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        shade = 80 if int(self.seed) % 2 == 0 else 200
        return [Image.new("RGB", (32, 32), (shade, shade, shade))]


class SolidDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        return [Image.new("RGB", (32, 32), (180, 160, 140))]


def _install(monkeypatch, fake):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    return fake


def _speckled_khaki_azure() -> Image.Image:
    image = Image.new("RGB", (384, 384), _BEIGE)
    draw = ImageDraw.Draw(image)
    draw.polygon([(36, 40), (168, 48), (92, 176)], fill=_KHAKI)
    draw.polygon([(208, 36), (348, 88), (246, 184)], fill=_KHAKI)
    draw.pieslice((206, 214, 362, 370), 200, 40, fill=_AZURE)
    pixels = np.asarray(image).copy()
    rng = np.random.default_rng(11)
    for _ in range(220):
        x = int(rng.integers(8, 376))
        y = int(rng.integers(8, 376))
        pixels[y : y + 3, x : x + 3] = rng.integers(40, 210, size=3, dtype=np.uint8)
    return Image.fromarray(pixels)


def _item(svg: str, final: float, aesthetic: float, *, ocr_clean: bool = True) -> dict:
    view = {"final": final, "aesthetic": aesthetic, "vqa": final, "ocr_penalty": 1.0}
    return {
        "svg": svg,
        "ocr_clean": ocr_clean,
        "score": final,
        "raw_view": dict(view),
        "preprocessed_view": dict(view),
        "metrics": {"aesthetic": aesthetic, "final": final},
        "stage1_score": final,
    }


def test_abstract_profiles_stay_compact():
    assert ABSTRACT_AESTHETIC_GAP >= 0.015
    assert VECTORIZE_ABSTRACT_PROFILES
    assert all(profile.get("compact_masses") is True for profile in VECTORIZE_ABSTRACT_PROFILES)
    assert all(int(profile.get("n_colors", 6)) <= 6 for profile in VECTORIZE_ABSTRACT_PROFILES)


def test_compact_abstract_vectorize_keeps_named_fills_under_budget():
    image = _speckled_khaki_azure()
    svg = image_to_svg(image, compact_masses=True)
    SVGConstraints().validate_svg(svg)
    assert len(svg.encode("utf-8")) <= 10000
    fills = svg.lower()
    assert "c3b091" in fills or "c4b191" in fills or "#c3b091" in fills
    default_svg = image_to_svg(image)
    SVGConstraints().validate_svg(default_svg)
    assert image_to_svg(image, compact_masses=True) == svg


def test_abstract_recovery_keeps_prettier_candidate_with_close_final():
    winner = _item(DENSE_SVG, final=0.76, aesthetic=0.44)
    prettier = _item(PRETTY_SVG, final=0.71, aesthetic=0.51)
    chosen = recover_abstract_aesthetic_winner(
        [winner, prettier],
        winner,
        "khaki triangles and azure crescents",
    )
    assert chosen["svg"] == PRETTY_SVG
    assert candidate_view_aesthetic(chosen) > candidate_view_aesthetic(winner)


def test_abstract_recovery_keeps_vqa_winner_when_prettier_final_collapses():
    winner = _item(DENSE_SVG, final=0.78, aesthetic=0.44)
    pretty_but_weak = _item(PRETTY_SVG, final=0.60, aesthetic=0.53)
    chosen = recover_abstract_aesthetic_winner(
        [winner, pretty_but_weak],
        winner,
        "khaki triangles and azure crescents",
    )
    assert chosen["svg"] == DENSE_SVG


def test_non_abstract_recovery_keeps_final_first_winner():
    winner = _item(DENSE_SVG, final=0.76, aesthetic=0.44)
    prettier = _item(PRETTY_SVG, final=0.71, aesthetic=0.51)
    chosen = recover_abstract_aesthetic_winner(
        [winner, prettier],
        winner,
        "orange corduroy overalls",
    )
    assert chosen["svg"] == DENSE_SVG


def test_abstract_generate_selects_prettier_ocr_clean_candidate(monkeypatch):
    fake = TwoShadeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)

    def fake_vectorize(image, **_kwargs):
        shade = image.getpixel((0, 0))[0]
        return PRETTY_SVG if shade >= 160 else DENSE_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        if svg_code == PRETTY_SVG:
            quality, aesthetic = 0.71, 0.51
        else:
            quality, aesthetic = 0.76, 0.44
        return {
            "final": quality,
            "aesthetic": aesthetic,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=2, seed=42, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("khaki triangles and azure crescents")
    assert svg == PRETTY_SVG


def test_fashion_generate_keeps_higher_final_candidate(monkeypatch):
    fake = TwoShadeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)

    def fake_vectorize(image, **_kwargs):
        shade = image.getpixel((0, 0))[0]
        return PRETTY_SVG if shade >= 160 else DENSE_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        if svg_code == PRETTY_SVG:
            quality, aesthetic = 0.71, 0.51
        else:
            quality, aesthetic = 0.76, 0.44
        return {
            "final": quality,
            "aesthetic": aesthetic,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=2, seed=42, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("orange corduroy overalls")
    assert svg == DENSE_SVG


def test_refinement_rejects_higher_final_when_aesthetic_drops(monkeypatch):
    _install(monkeypatch, SolidDiffusion(candidates=1))

    def fake_vectorize(image, n_colors=6, **_kwargs):
        if int(n_colors) >= 8:
            return RICHER_BUT_UGLIER_SVG
        return CLEAN_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        if svg_code == RICHER_BUT_UGLIER_SVG:
            return {
                "final": 0.82,
                "aesthetic": 0.43,
                "vqa": 0.90,
                "ocr_penalty": 1.0,
                "ocr_chars": 0,
                "svg_bytes": len(svg_code.encode("utf-8")),
                "apply_preprocess": bool(kwargs.get("apply_preprocess")),
            }
        return {
            "final": 0.74,
            "aesthetic": 0.50,
            "vqa": 0.74,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("burgundy corduroy pants with silver buttons")
    assert svg == CLEAN_SVG
    assert backend.last_rerank_summary["refinement_kept"] is False
