"""Round 4 generation, prompting, and candidate-selection quality checks."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from picgen.generate.pipeline import (
    DiffusionSvgBackend,
    conservative_view_score,
)
from picgen.generate.prompts import STYLE_SUFFIX, build_negative_prompt, build_prompt
from picgen.generate.text_risk import (
    DEFAULT_TEXT_RISK_PENALTY_STRENGTH,
    apply_text_risk_penalty,
    estimate_generation_text_risk,
)
from picgen.model import Model
from picgen.svg.constraints import SVGConstraints

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_WORD_BUDGET = 55
OFFICIAL_PROMPTS = REPO_ROOT / "data" / "official" / "train.csv"
HOLDOUT_PROMPTS = REPO_ROOT / "data" / "val" / "kaggle_holdout" / "train.csv"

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
SANS_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _font(size: int = 28) -> ImageFont.ImageFont:
    for candidate in SANS_FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _clean_shapes() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 48, 180, 200), fill=(204, 84, 52))
    draw.ellipse((210, 70, 340, 210), fill=(42, 92, 168))
    return image


def _watermarked_image() -> Image.Image:
    image = _clean_shapes()
    draw = ImageDraw.Draw(image)
    draw.text((18, 348), "freepik www.", fill=(20, 20, 20), font=_font(26))
    draw.text((250, 18), "@stock", fill=(30, 30, 30), font=_font(22))
    return image


def _is_watermarked(image: Image.Image) -> bool:
    if image is None or not hasattr(image, "crop"):
        return False
    sample = image.crop((16, 346, 90, 372)).convert("L")
    pixels = sample.get_flattened_data() if hasattr(sample, "get_flattened_data") else sample.getdata()
    return min(pixels) < 80


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        if int(self.seed) % 2 == 0:
            return [_watermarked_image()]
        return [_clean_shapes()]


def _iter_eval_prompts() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in (OFFICIAL_PROMPTS, HOLDOUT_PROMPTS):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def test_positive_prompt_keeps_concise_ocr_terms_without_subject_lock():
    prompt = build_prompt("orange corduroy overalls")
    lowered = prompt.lower()
    assert "orange corduroy overalls" in lowered
    assert "accurate depiction of" not in lowered
    assert "unmarked clean surfaces" not in lowered
    assert "blank corners" not in lowered
    assert "no text" in lowered
    assert "no letters" in lowered
    assert "no watermark" in lowered
    assert "no caption" in lowered
    assert "no text" in STYLE_SUFFIX.lower()
    assert "no watermark" in STYLE_SUFFIX.lower()
    assert "isolated garment only" in lowered
    assert "product shot" in lowered
    assert "empty background" in lowered
    assert len(prompt.split()) <= PROMPT_WORD_BUDGET

    negative = build_negative_prompt().lower()
    assert "freepik" in negative
    assert "watermark" in negative
    assert "username" in negative


def test_official_and_holdout_prompts_stay_within_clip_word_budget():
    rows = _iter_eval_prompts()
    assert len(rows) == 45
    for row in rows:
        description = row["description"]
        category = row.get("category")
        prompt = build_prompt(description, category=category)
        words = prompt.split()
        assert description in prompt
        assert len(words) <= PROMPT_WORD_BUDGET, (
            f"{row.get('id')} prompt has {len(words)} words: {prompt}"
        )
        lowered = prompt.lower()
        assert "accurate depiction of" not in lowered
        assert "unmarked clean surfaces" not in lowered
        routed = (category or "").strip().lower()
        if routed == "fashion" or any(
            token in description.lower()
            for token in ("coat", "pants", "overalls", "scarf", "dress", "jacket")
        ):
            assert "isolated garment only" in lowered
            assert "product shot" in lowered
            assert "empty background" in lowered


def test_landscape_prompt_keeps_named_scene_cues():
    prompt = build_prompt("a starlit night over snow-covered peaks").lower()
    assert "starlit night over snow-covered peaks" in prompt
    assert "wide establishing landscape" in prompt
    assert "clear horizon and layered depth" in prompt
    assert len(prompt.split()) <= PROMPT_WORD_BUDGET


def test_text_risk_flags_corner_watermarks_and_spares_clean_shapes():
    clean = estimate_generation_text_risk(_clean_shapes(), description="orange shapes")
    dirty = estimate_generation_text_risk(_watermarked_image(), description="orange shapes")
    assert clean["risk"] < 0.18
    assert dirty["risk"] > clean["risk"]
    assert dirty["risk"] >= 0.18
    assert apply_text_risk_penalty(0.80, 0.0) == 0.80
    assert apply_text_risk_penalty(0.80, dirty["risk"]) < 0.80
    mild = apply_text_risk_penalty(0.80, 1.0)
    hammer = apply_text_risk_penalty(0.80, 1.0, strength=0.92)
    assert DEFAULT_TEXT_RISK_PENALTY_STRENGTH == 0.35
    assert mild == 0.80 * (1.0 - 0.35)
    assert mild > hammer
    assert apply_text_risk_penalty(0.80, 1.0, strength=0.0) == 0.80


def test_conservative_view_score_prefers_the_weaker_official_view():
    metrics = {
        "final": 0.80,
        "raw_view": {"final": 0.92},
        "preprocessed_view": {"final": 0.51},
    }
    score = conservative_view_score(metrics, 0.80)
    assert score < 0.80
    stable = conservative_view_score(
        {"final": 0.70, "raw_view": {"final": 0.70}, "preprocessed_view": {"final": 0.69}},
        0.70,
    )
    assert stable > score


def _install_watermark_selection_fakes(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: HIGH_SVG if _is_watermarked(image) else LOW_SVG,
    )

    def fake_view(svg, description="", questions=None, item_id="", weights_dir=None, apply_preprocess=False):
        quality = 0.90 if svg == HIGH_SVG else 0.72
        return {
            "final": quality,
            "aesthetic": quality,
            "vqa": quality,
            "vqa_adjusted": quality,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg.encode("utf-8")),
            "apply_preprocess": bool(apply_preprocess),
            "rerank_backend": "clip_heuristic",
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_generation_view", fake_view)

    def fake_risk(image, description="", weights_dir=None, svg=None):
        dirty = _is_watermarked(image) if image is not None else False
        return {"risk": 0.95 if dirty else 0.0, "source": "heuristic"}

    monkeypatch.setattr("picgen.generate.pipeline.estimate_generation_text_risk", fake_risk)
    return fake


def test_baseline_selection_does_not_slash_scores_with_text_risk(monkeypatch):
    _install_watermark_selection_fakes(monkeypatch)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        preprocess_aware_rerank=False,
    )
    assert backend.text_risk_penalty is False
    assert backend.text_risk_penalty_strength == 0.0
    svg = backend.generate("orange rectangle and blue circle")
    SVGConstraints().validate_svg(svg)
    # Higher raw quality wins; the 0.92 watermark hammer is not applied.
    assert svg == HIGH_SVG
    scores = {row["final"]: row["score"] for row in backend.last_rerank_stats}
    assert scores[0.90] == 0.90
    assert scores[0.72] == 0.72
    assert all((row.get("text_risk") or 0.0) == 0.0 for row in backend.last_rerank_stats)
    assert all(row.get("text_risk_source") == "disabled" for row in backend.last_rerank_stats)


def test_opt_in_watermark_penalty_can_reject_dirty_raster(monkeypatch):
    _install_watermark_selection_fakes(monkeypatch)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        preprocess_aware_rerank=True,
        text_risk_penalty=True,
    )
    assert backend.text_risk_penalty is True
    assert backend.text_risk_penalty_strength == DEFAULT_TEXT_RISK_PENALTY_STRENGTH
    svg = backend.generate("orange rectangle and blue circle")
    SVGConstraints().validate_svg(svg)
    assert svg == LOW_SVG
    risks = [row.get("text_risk") or 0.0 for row in backend.last_rerank_stats]
    assert max(risks) > min(risks)
    dirty = next(row for row in backend.last_rerank_stats if (row.get("text_risk") or 0.0) > 0.0)
    assert dirty["score"] < dirty["final"]
    assert dirty["score"] > dirty["final"] * (1.0 - 0.92)


def test_estimate_generation_text_risk_runs_at_most_once_per_candidate(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr(
        "picgen.generate.pipeline.image_to_svg",
        lambda image: HIGH_SVG if _is_watermarked(image) else LOW_SVG,
    )
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_generation_view",
        lambda svg, **kwargs: {
            "final": 0.8,
            "aesthetic": 0.8,
            "vqa": 0.8,
            "vqa_adjusted": 0.8,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
            "rerank_backend": "clip_heuristic",
        },
    )
    calls = {"count": 0}

    def counting_risk(*_args, **_kwargs):
        calls["count"] += 1
        return {"risk": 0.0, "source": "heuristic"}

    monkeypatch.setattr("picgen.generate.pipeline.estimate_generation_text_risk", counting_risk)

    baseline = DiffusionSvgBackend(candidates=2, seed=42, preprocess_aware_rerank=False)
    baseline.generate("orange rectangle and blue circle")
    assert calls["count"] == 0

    opted_in = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        preprocess_aware_rerank=False,
        text_risk_penalty=True,
    )
    opted_in.generate("orange rectangle and blue circle")
    assert calls["count"] == 2


def test_generation_text_risk_never_loads_paligemma(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("generation-time text risk must not load PaliGemma")

    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.ocr.load_paligemma", _boom)
    monkeypatch.setattr("picgen.eval.vqa.load_paligemma", _boom)
    report = estimate_generation_text_risk(_watermarked_image(), description="shapes")
    assert "risk" in report
    assert report["source"] in {"heuristic", "clip_heuristic"}


def test_hybrid_skips_unloaded_llm_instead_of_template_fallback(monkeypatch):
    class RecordingDiffusionBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.weights_dir = weights_dir
            self.svg = LOW_SVG

        def generate(self, description: str, questions=None) -> str:
            return self.svg

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    monkeypatch.setattr("picgen.model.llm_svg_available", lambda weights_dir=None: True)
    called = {"fallback": 0}

    def _fallback(description, category=None):
        called["fallback"] += 1
        return HIGH_SVG

    monkeypatch.setattr("picgen.model.fallback_svg_for_prompt", _fallback)
    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True)
    svg = model.predict("crimson rectangles forming a chaotic grid")
    assert svg == LOW_SVG
    assert called["fallback"] == 0
    assert model.last_hybrid["reason"] == "llm_unavailable"
