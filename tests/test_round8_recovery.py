"""Round 8 prompt restore plus dirty-only OCR recovery extras."""

from __future__ import annotations

from PIL import Image

from picgen.generate.pipeline import (
    OCR_RECOVERY_EXTRA_CANDIDATES,
    DiffusionSvgBackend,
)
from picgen.generate.prompts import build_prompt


CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="70" fill="#336699"/>'
    "</svg>"
)
DIRTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)


class SeededDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, clean_seeds=None, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates
        self.clean_seeds = set(clean_seeds or ())
        self.seeds: list[int] = []

    def generate_candidates(self, description: str):
        self.seeds.append(int(self.seed))
        # Default: seeds 42-45 stay dirty; extra recovery seeds 46+ are clean.
        clean = int(self.seed) in self.clean_seeds or (
            not self.clean_seeds and int(self.seed) >= 46
        )
        shade = 210 if clean else 40
        return [Image.new("RGB", (32, 32), (shade, shade, shade))]


def _install(monkeypatch, fake):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    return fake


def test_round8_landscape_and_abstract_prompts_drop_round7_extras():
    landscape = build_prompt("golden sand dunes under a turquoise noon sky", category="landscapes")
    abstract = build_prompt("sage crescents orbiting a single ochre disk", category="abstract")
    fashion = build_prompt("orange corduroy overalls", category="fashion")
    assert "vivid color contrast" not in landscape
    assert "centered motif" not in abstract
    assert "natural limited palette" in landscape
    assert "balanced negative space" in abstract
    assert "isolated garment only" in fashion
    assert OCR_RECOVERY_EXTRA_CANDIDATES == 2


def test_extra_seeds_recover_when_c4_pool_stays_watermarked(monkeypatch):
    fake = SeededDiffusion(candidates=4, seed=42)
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image, **_kwargs: DIRTY_SVG if image.getpixel((0, 0))[0] < 80 else CLEAN_SVG,
    )
    monkeypatch.setattr(
        "picgen.generate.pipeline.suppress_text_overlays",
        lambda image, **_kwargs: image,
    )

    def fake_score(svg_code: str, **kwargs):
        clean = svg_code == CLEAN_SVG
        quality = 0.74 if clean else 0.88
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
    backend = DiffusionSvgBackend(candidates=4, seed=42, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("golden sand dunes under a turquoise noon sky")
    assert svg == CLEAN_SVG
    assert fake.seeds[:4] == [42, 43, 44, 45]
    assert 46 in fake.seeds
    assert any(item.get("ocr_clean") for item in backend.last_rerank_stats)
    assert backend.last_rerank_summary["selected_candidate_index"] >= 4


def test_extra_seeds_are_skipped_when_an_ocr_clean_candidate_exists(monkeypatch):
    fake = SeededDiffusion(candidates=4, seed=42, clean_seeds={43})
    _install(monkeypatch, fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image, **_kwargs: CLEAN_SVG if image.getpixel((0, 0))[0] >= 80 else DIRTY_SVG,
    )

    def fake_score(svg_code: str, **kwargs):
        clean = svg_code == CLEAN_SVG
        quality = 0.80 if clean else 0.70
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
    backend = DiffusionSvgBackend(candidates=4, seed=42, paligemma_rerank=True, preprocess_aware_rerank=True)
    svg = backend.generate("keep clean c4 winner")
    assert svg == CLEAN_SVG
    assert fake.seeds == [42, 43, 44, 45]
