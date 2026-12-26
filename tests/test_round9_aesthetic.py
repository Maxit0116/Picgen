"""Round 9 aesthetic recovery: palette detail, budget fill, monotonic refine."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from picgen.generate.pipeline import (
    AESTHETIC_REFINEMENT_MAX_BYTES,
    PALIGEMMA_EVAL_ALL_CANDIDATES_MAX,
    VECTORIZE_AESTHETIC_PROFILES,
    DiffusionSvgBackend,
    paligemma_selection_key,
)
from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.quantize import quantize_image
from picgen.vectorize.to_svg import image_to_svg


CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)
RICH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4efe4"/>'
    '<rect x="48" y="48" width="120" height="160" fill="#8c2034"/>'
    '<rect x="200" y="80" width="96" height="140" fill="#c0c0c0"/>'
    "</svg>"
)
DIRTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
WORSE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#dddddd"/>'
    '<circle cx="192" cy="192" r="40" fill="#224466"/>'
    "</svg>"
)


class SolidDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        return [Image.new("RGB", (32, 32), (180, 160, 140))]


def _sd_corduroy() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 230, 220))
    draw = ImageDraw.Draw(image)
    draw.polygon(
        [(118, 36), (266, 36), (286, 352), (208, 352), (192, 188), (176, 352), (98, 352)],
        fill=(118, 32, 52),
    )
    arr = np.asarray(image).astype(np.float32)
    yy, xx = np.mgrid[0:384, 0:384]
    garment = (arr[:, :, 0] > 90) & (arr[:, :, 0] < 160) & (arr[:, :, 2] < 90)
    ridges = 16 * np.sin(xx / 4.0) + 6 * np.sin(yy / 18.0)
    arr[:, :, 0] = np.where(garment, np.clip(arr[:, :, 0] + ridges, 0, 255), arr[:, :, 0])
    arr[:, :, 1] = np.where(garment, np.clip(arr[:, :, 1] + ridges * 0.35, 0, 255), arr[:, :, 1])
    arr[148:214, 122:168] = (92, 24, 42)
    arr[148:214, 216:262] = (92, 24, 42)
    for y in range(64, 168, 24):
        arr[y : y + 10, 186:200] = (198, 198, 202)
    return Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))


def test_eval_all_candidates_covers_c8():
    assert PALIGEMMA_EVAL_ALL_CANDIDATES_MAX >= 8
    assert len(VECTORIZE_AESTHETIC_PROFILES) >= 3
    assert AESTHETIC_REFINEMENT_MAX_BYTES == 10000


def test_corduroy_palette_keeps_silver_buttons_and_shade_clusters():
    image = _sd_corduroy()
    _labels, palette = quantize_image(image, n_colors=6, working_size=384)
    assert len(palette) >= 5
    silver_like = [
        color
        for color in palette
        if color[0] >= 180 and abs(int(color[0]) - int(color[1])) <= 24
    ]
    assert silver_like
    svg = image_to_svg(image)
    SVGConstraints().validate_svg(svg)
    assert len(svg.encode("utf-8")) <= 10000
    fills = svg.lower()
    assert "c0c0c0" in fills or "cebd" in fills or "cdc" in fills or "#c" in fills


def test_image_to_svg_accepts_refinement_profile_kwargs():
    image = _sd_corduroy()
    svg = image_to_svg(
        image,
        n_colors=8,
        epsilon_ratio=0.0056,
        min_area=28.0,
        smooth=True,
    )
    SVGConstraints().validate_svg(svg)
    assert len(svg.encode("utf-8")) <= 10000
    again = image_to_svg(
        image,
        n_colors=8,
        epsilon_ratio=0.0056,
        min_area=28.0,
        smooth=True,
    )
    assert svg == again


def test_selection_key_keeps_vqa_weighted_final_ahead_of_aesthetic_only():
    high_final = paligemma_selection_key(
        {
            "ocr_clean": True,
            "raw_view": {"final": 0.78},
            "preprocessed_view": {"final": 0.76},
            "metrics": {"aesthetic": 0.49},
            "score": 0.77,
        }
    )
    pretty_but_weaker = paligemma_selection_key(
        {
            "ocr_clean": True,
            "raw_view": {"final": 0.74},
            "preprocessed_view": {"final": 0.73},
            "metrics": {"aesthetic": 0.56},
            "score": 0.735,
        }
    )
    assert high_final > pretty_but_weaker
    tied_final_prettier = paligemma_selection_key(
        {
            "ocr_clean": True,
            "raw_view": {"final": 0.78},
            "preprocessed_view": {"final": 0.76},
            "metrics": {"aesthetic": 0.53},
            "score": 0.77,
        }
    )
    assert tied_final_prettier > high_final


def _install(monkeypatch, fake):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    return fake


def test_refinement_keeps_richer_svg_only_when_dual_view_score_improves(monkeypatch):
    _install(monkeypatch, SolidDiffusion(candidates=1))

    def fake_vectorize(image, n_colors=6, epsilon_ratio=None, **_kwargs):
        if int(n_colors) >= 8:
            return RICH_SVG
        return CLEAN_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        quality = 0.81 if svg_code == RICH_SVG else 0.74
        aesthetic = 0.52 if svg_code == RICH_SVG else 0.47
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
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("burgundy corduroy pants with silver buttons")
    assert svg == RICH_SVG
    assert backend.last_rerank_summary["refinement_kept"] is True
    assert backend.last_rerank_summary["refinement_tried"] >= 1
    assert len(svg.encode("utf-8")) <= 10000


def test_refinement_rejects_ocr_dirty_or_lower_score_variants(monkeypatch):
    _install(monkeypatch, SolidDiffusion(candidates=1))

    def fake_vectorize(image, n_colors=6, **_kwargs):
        if int(n_colors) >= 10:
            return DIRTY_SVG
        if int(n_colors) >= 8:
            return WORSE_SVG
        return CLEAN_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        if svg_code == DIRTY_SVG:
            return {
                "final": 0.90,
                "aesthetic": 0.60,
                "vqa": 0.90,
                "ocr_penalty": 0.2,
                "ocr_chars": 12,
                "ocr_text": "@art_of_pants",
                "svg_bytes": len(svg_code.encode("utf-8")),
                "apply_preprocess": bool(kwargs.get("apply_preprocess")),
            }
        quality = 0.70 if svg_code == WORSE_SVG else 0.76
        return {
            "final": quality,
            "aesthetic": 0.55 if svg_code == WORSE_SVG else 0.48,
            "vqa": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("keep the OCR-clean Stage-2 winner")
    assert svg == CLEAN_SVG
    assert backend.last_rerank_summary["refinement_kept"] is False


def test_refinement_respects_time_budget(monkeypatch):
    _install(monkeypatch, SolidDiffusion(candidates=1))
    calls = {"n": 0}

    def fake_vectorize(image, n_colors=6, **_kwargs):
        calls["n"] += 1
        if int(n_colors) >= 8:
            return RICH_SVG
        return CLEAN_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        quality = 0.82 if svg_code == RICH_SVG else 0.74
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
        candidates=1,
        paligemma_rerank=True,
        preprocess_aware_rerank=True,
        time_budget_seconds=0.0,
    )
    svg = backend.generate("time budget skips aesthetic refinement")
    assert svg == CLEAN_SVG
    assert backend.last_rerank_summary.get("refinement_kept") is False
