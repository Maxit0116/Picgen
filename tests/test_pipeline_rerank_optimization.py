"""CPU tests for preprocess-aligned rerank, dual vectorizers, and metric_opt."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from picgen.eval.ocr import heuristic_detect_chars
from picgen.eval.preprocess import preprocess_image
from picgen.generate.pipeline import (
    DiffusionSvgBackend,
    combine_rerank_score,
    resolve_vectorizers,
)
from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    apply_metric_opt,
    enhance_raster_for_metrics,
)
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard, assess_ocr_risk
from picgen.svg.constraints import SVGConstraints
from picgen.vectorize import image_to_svg

SANS_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
)

LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
HIGH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    "</svg>"
)
VTRACER_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#336699"/>'
    '<circle cx="192" cy="192" r="80" fill="#f2c14e"/>'
    "</svg>"
)
OPENCV_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#884422"/>'
    "</svg>"
)


def check_svg_constraints(svg: str) -> bool:
    return SVGConstraints().is_valid(svg)


def load_sans_font(size: int = 32) -> ImageFont.ImageFont:
    for candidate in SANS_FONT_CANDIDATES:
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _shape_image(color: tuple[int, int, int] = (204, 64, 52)) -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 40, 168, 188), fill=color)
    draw.ellipse((200, 56, 348, 210), fill=(42, 92, 168))
    draw.rectangle((72, 236, 312, 332), fill=(46, 132, 78))
    return image


def _washed_image() -> Image.Image:
    image = Image.new("RGB", (384, 384), (210, 208, 200))
    draw = ImageDraw.Draw(image)
    draw.ellipse((90, 80, 290, 280), fill=(188, 150, 132))
    return image


def _text_image(text: str = "HELLO WORLD") -> Image.Image:
    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).text((30, 160), text, fill="black", font=load_sans_font(32))
    return image


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.seed = seed
        self.candidates = candidates
        self.calls = 0
        self.sleep_after_first = 0.0

    def generate_candidates(self, description: str):
        self.calls += 1
        if self.calls > 1 and self.sleep_after_first:
            time.sleep(self.sleep_after_first)
        if int(self.seed) % 2 == 0:
            return [Image.new("RGB", (32, 32), "#111111")]
        return [Image.new("RGB", (32, 32), "#eeeeee")]


def _fake_image_to_svg(image: Image.Image) -> str:
    pixel = image.getpixel((0, 0))
    return LOW_SVG if pixel[0] < 128 else HIGH_SVG


def _install_fake_backend(monkeypatch, fake: FakeDiffusion | None = None) -> FakeDiffusion:
    backend = fake or FakeDiffusion()
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: backend)
    return backend


def test_resolve_vectorizers_defaults_and_dual_pool():
    assert resolve_vectorizers() == ("opencv",)
    assert resolve_vectorizers(dual_vectorizer=True) == ("opencv", "vtracer")
    assert resolve_vectorizers(["vtracer", "opencv", "vtracer"]) == ("vtracer", "opencv")
    assert resolve_vectorizers(["auto"]) == ("opencv",)


def test_combine_rerank_score_defaults_to_final_and_honors_weights():
    metrics = {
        "final": 0.55,
        "aesthetic": 0.90,
        "vqa": 0.40,
        "vqa_adjusted": 0.40,
    }
    assert combine_rerank_score(metrics) == 0.55
    aesthetic_heavy = combine_rerank_score(metrics, aesthetic_weight=3.0, alignment_weight=1.0)
    alignment_heavy = combine_rerank_score(metrics, aesthetic_weight=1.0, alignment_weight=3.0)
    assert aesthetic_heavy > alignment_heavy
    assert abs(aesthetic_heavy - 0.775) < 1e-9
    fallback = combine_rerank_score({"final": 0.42}, aesthetic_weight=2.0)
    assert fallback == 0.42


def test_preprocess_aware_rerank_passes_official_preprocess_flag(monkeypatch):
    fake = _install_fake_backend(monkeypatch, FakeDiffusion(candidates=1, seed=42))
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    seen: list[dict] = []

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        seen.append({"svg": svg_code, "apply_preprocess": kwargs.get("apply_preprocess", False)})
        return {
            "final": 0.7,
            "aesthetic": 0.6,
            "vqa": 0.8,
            "vqa_adjusted": 0.8,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    aware = DiffusionSvgBackend(candidates=1, preprocess_aware_rerank=True)
    svg = aware.generate("a dark square")
    assert svg == LOW_SVG
    assert seen and seen[-1]["apply_preprocess"] is True
    assert aware.last_rerank_stats[-1]["apply_preprocess"] is True

    seen.clear()
    raw = DiffusionSvgBackend(candidates=1, preprocess_aware_rerank=False)
    raw.generate("a dark square")
    assert seen and seen[-1]["apply_preprocess"] is False
    assert fake.calls >= 1


def test_preprocess_aligned_rerank_can_change_the_winner(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        preprocess = bool(kwargs.get("apply_preprocess"))
        if svg_code == LOW_SVG:
            final = 0.40 if preprocess else 0.91
        else:
            final = 0.88 if preprocess else 0.50
        return {
            "final": final,
            "aesthetic": final,
            "vqa": final,
            "vqa_adjusted": final,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": preprocess,
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    raw = DiffusionSvgBackend(candidates=2, seed=42, preprocess_aware_rerank=False)
    aware = DiffusionSvgBackend(candidates=2, seed=42, preprocess_aware_rerank=True)
    assert raw.generate("two squares") == LOW_SVG
    fake.calls = 0
    fake.seed = 42
    assert aware.generate("two squares") == HIGH_SVG


def test_aesthetic_weighting_prefers_prettier_candidate(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        if svg_code == LOW_SVG:
            return {
                "final": 0.70,
                "aesthetic": 0.35,
                "vqa": 0.92,
                "vqa_adjusted": 0.92,
                "ocr_penalty": 1.0,
                "svg_bytes": len(svg_code.encode("utf-8")),
            }
        return {
            "final": 0.62,
            "aesthetic": 0.93,
            "vqa": 0.48,
            "vqa_adjusted": 0.48,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    aligned = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        aesthetic_weight=0.2,
        alignment_weight=1.8,
        preprocess_aware_rerank=False,
    )
    pretty = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        aesthetic_weight=2.5,
        alignment_weight=0.3,
        preprocess_aware_rerank=False,
    )
    assert aligned.generate("a poster") == LOW_SVG
    fake.calls = 0
    fake.seed = 42
    assert pretty.generate("a poster") == HIGH_SVG


def test_ocr_penalty_weight_downranks_texty_candidate(monkeypatch):
    fake = FakeDiffusion(candidates=2, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        if svg_code == LOW_SVG:
            return {
                "final": 0.90,
                "aesthetic": 0.90,
                "vqa": 0.90,
                "vqa_adjusted": 0.40,
                "ocr_penalty": 0.25,
                "svg_bytes": len(svg_code.encode("utf-8")),
            }
        return {
            "final": 0.70,
            "aesthetic": 0.70,
            "vqa": 0.70,
            "vqa_adjusted": 0.70,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    unweighted = DiffusionSvgBackend(candidates=2, seed=42, preprocess_aware_rerank=False)
    weighted = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        preprocess_aware_rerank=False,
        ocr_penalty_weight=1.0,
    )
    assert unweighted.generate("letters") == LOW_SVG
    fake.calls = 0
    fake.seed = 42
    assert weighted.generate("letters") == HIGH_SVG


def test_dual_vectorizer_pooling_ranks_both_backends(monkeypatch):
    fake = FakeDiffusion(candidates=1, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.vtracer_available", lambda: True)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: OPENCV_SVG)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg_vtracer", lambda image: VTRACER_SVG)

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        final = 0.81 if svg_code == VTRACER_SVG else 0.44
        return {
            "final": final,
            "aesthetic": final,
            "vqa": final,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    pooled = DiffusionSvgBackend(candidates=1, dual_vectorizer=True)
    svg = pooled.generate("a circle")
    assert svg == VTRACER_SVG
    assert check_svg_constraints(svg)
    vectorizers = {item["vectorizer"] for item in pooled.last_rerank_stats}
    assert vectorizers == {"opencv", "vtracer"}
    assert len(pooled._completed) == 2

    explicit = DiffusionSvgBackend(candidates=1, vectorizers=("vtracer", "opencv"))
    fake.calls = 0
    assert explicit.generate("a circle") == VTRACER_SVG


def test_dual_vectorizer_skips_missing_vtracer(monkeypatch):
    fake = FakeDiffusion(candidates=1, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.vtracer_available", lambda: False)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: OPENCV_SVG)
    called = {"vtracer": 0}

    def boom(image):
        called["vtracer"] += 1
        return VTRACER_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg_vtracer", boom)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_item",
        lambda svg_code, **kwargs: {
            "final": 0.5,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "ocr_penalty": 1.0,
        },
    )

    backend = DiffusionSvgBackend(candidates=1, dual_vectorizer=True)
    svg = backend.generate("a square")
    assert svg == OPENCV_SVG
    assert called["vtracer"] == 0
    assert [item["vectorizer"] for item in backend.last_rerank_stats] == ["opencv"]


def test_early_stop_skips_remaining_candidates(monkeypatch):
    fake = FakeDiffusion(candidates=6, seed=43)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_item",
        lambda svg_code, **kwargs: {
            "final": 0.95 if svg_code == HIGH_SVG else 0.20,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "ocr_penalty": 1.0,
        },
    )

    backend = DiffusionSvgBackend(
        candidates=6,
        seed=43,
        early_stop_score=0.90,
        preprocess_aware_rerank=False,
    )
    svg = backend.generate("an easy prompt")
    assert svg == HIGH_SVG
    assert fake.calls == 1
    assert len(backend._completed) == 1


def test_time_budget_keeps_best_finished_candidate(monkeypatch):
    class SlowFirstThenSlower(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.16)
                return [Image.new("RGB", (32, 32), "#111111")]
            time.sleep(0.40)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = SlowFirstThenSlower(candidates=4, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_item",
        lambda svg_code, **kwargs: {
            "final": 0.25 if svg_code == LOW_SVG else 0.90,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "ocr_penalty": 1.0,
        },
    )

    backend = DiffusionSvgBackend(
        candidates=4,
        seed=42,
        time_budget_seconds=0.10,
        preprocess_aware_rerank=False,
    )
    started = time.perf_counter()
    svg = backend.generate("a hard prompt")
    elapsed = time.perf_counter() - started
    assert svg == LOW_SVG
    assert elapsed < 0.40
    assert fake.calls == 1
    assert backend.best_completed_svg() == LOW_SVG


def test_num_candidates_alias_and_default_signature(monkeypatch):
    fake = FakeDiffusion(candidates=1, seed=43)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_item",
        lambda svg_code, **kwargs: {
            "final": 0.8,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "ocr_penalty": 1.0,
        },
    )
    backend = DiffusionSvgBackend(num_candidates=3, seed=43, early_stop_score=0.99)
    assert backend.candidates == 3
    svg = backend.generate("alias")
    assert svg == HIGH_SVG
    default = DiffusionSvgBackend()
    assert default.candidates == 2
    assert default.preprocess_aware_rerank is True
    assert default.dual_vectorizer is False
    assert default.vectorizers == ("opencv",)
    assert default.text_risk_penalty is False
    assert default.text_risk_penalty_strength == 0.0


def test_metric_opt_raster_enhance_is_off_by_default():
    cfg = MetricOptConfig()
    assert cfg.enabled is False
    assert cfg.raster_enhance is False
    source = _shape_image()
    enhanced = enhance_raster_for_metrics(source, cfg)
    assert enhanced.tobytes() == source.convert("RGB").tobytes()
    svg = image_to_svg(source)
    result = apply_metric_opt(svg, cfg, image=source)
    assert result.svg == svg
    assert result.stats["noop"] is True


def test_metric_opt_enhancement_changes_raster_and_survives_preprocess():
    source = _washed_image()
    cfg = MetricOptConfig(enabled=True, raster_enhance=True)
    enhanced = enhance_raster_for_metrics(source, cfg)
    assert enhanced.size == source.size
    assert enhanced.mode == "RGB"
    assert enhanced.tobytes() != source.convert("RGB").tobytes()

    processed = preprocess_image(enhanced)
    assert processed.size == enhanced.size
    assert processed.mode == "RGB"
    assert heuristic_detect_chars(enhanced) == 0
    assert heuristic_detect_chars(processed) == 0

    src_std = float(np.asarray(source.convert("L"), dtype=np.float32).std())
    out_std = float(np.asarray(enhanced.convert("L"), dtype=np.float32).std())
    assert out_std >= src_std


def test_metric_opt_raster_enhance_revectorizes_when_image_is_provided():
    source = _washed_image()
    original_svg = image_to_svg(source)
    result = apply_metric_opt(
        original_svg,
        MetricOptConfig(enabled=True, raster_enhance=True, aesthetic_cleanup=False),
        image=source,
    )
    assert check_svg_constraints(result.svg)
    assert len(result.svg.encode("utf-8")) <= 10000
    assert "raster_enhance" in result.stats["applied"]
    assert result.stats["raster_enhance"] is True


def test_pipeline_applies_raster_enhance_before_vectorize(monkeypatch):
    fake = FakeDiffusion(candidates=1, seed=42)
    _install_fake_backend(monkeypatch, fake)
    seen: dict[str, int] = {"enhance": 0}

    def tracking_enhance(image, config=None):
        seen["enhance"] += 1
        return image.convert("RGB") if hasattr(image, "convert") else image

    monkeypatch.setattr("picgen.generate.pipeline.enhance_raster_for_metrics", tracking_enhance)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_item",
        lambda svg_code, **kwargs: {
            "final": 0.6,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "ocr_penalty": 1.0,
        },
    )

    backend = DiffusionSvgBackend(
        candidates=1,
        metric_opt=MetricOptConfig(enabled=True, raster_enhance=True),
        preprocess_aware_rerank=False,
    )
    svg = backend.generate("enhance me")
    assert svg == LOW_SVG
    assert seen["enhance"] == 1
    assert backend.last_metric_stats
    assert backend.last_metric_stats[0]["raster_enhance"] is False


def test_ocr_guard_stays_conservative_on_clean_shapes_and_catches_text():
    shape_report = assess_ocr_risk(_shape_image())
    text_report = assess_ocr_risk(_text_image())
    washed_report = assess_ocr_risk(_washed_image())
    enhanced = enhance_raster_for_metrics(
        _shape_image(),
        MetricOptConfig(enabled=True, raster_enhance=True),
    )
    enhanced_report = assess_ocr_risk(enhanced)

    assert shape_report["risk"] is False
    assert washed_report["risk"] is False
    assert enhanced_report["risk"] is False
    assert shape_report["conservative"] is True
    assert text_report["risk"] is True
    assert text_report["needs_resample"] is True
    assert heuristic_detect_chars(_text_image()) >= 5

    guarded = apply_ocr_guard(_shape_image(), OcrGuardConfig(strategy="both"))
    assert guarded.changed is False
    assert guarded.report["risk"] is False

    suppressed = apply_ocr_guard(_text_image(), OcrGuardConfig(strategy="suppress"))
    assert suppressed.changed is True
    assert heuristic_detect_chars(suppressed.image) < heuristic_detect_chars(_text_image())


def test_existing_generate_signature_still_accepts_questions(monkeypatch):
    fake = FakeDiffusion(candidates=1, seed=42)
    _install_fake_backend(monkeypatch, fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    seen = []

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **kwargs):
        seen.append(questions)
        return {"final": 0.3, "svg_bytes": len(svg_code.encode("utf-8")), "ocr_penalty": 1.0}

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(candidates=1)
    questions = [{"question": "Is it dark?", "answer": "yes"}]
    svg = backend.generate("a black square", questions=questions)
    assert svg == LOW_SVG
    assert seen
    assert all(item == questions for item in seen)
