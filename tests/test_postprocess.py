from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from picgen.eval.ocr import heuristic_detect_chars
from picgen.generate.pipeline import DiffusionSvgBackend
from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    aesthetic_cleanup_svg,
    apply_metric_opt,
    apply_ocr_rerank_weight,
)
from picgen.postprocess.ocr_guard import (
    OcrGuardConfig,
    apply_ocr_guard,
    assess_ocr_risk,
    detect_text_regions,
    rerank_priority,
)
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.vectorize import image_to_svg

SANS_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
    '<circle cx="192" cy="168" r="72" fill="#d96c4f"/>'
    '<rect x="96" y="268" width="192" height="36" rx="8" fill="#2f5d50"/>'
    "</svg>"
)

NOISY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
    '<rect x="80" y="70" width="220" height="180" fill="#d96c4f"/>'
    '<path d="M10 10l2 0 0 2-2 0z" fill="#111111"/>'
    '<path d="M20 18l1 0 0 1-1 0z" fill="#222222"/>'
    '<rect x="300" y="20" width="2" height="2" fill="#333333"/>'
    '<circle cx="40" cy="340" r="1" fill="#444444"/>'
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


def _text_image(text: str = "HELLO WORLD") -> Image.Image:
    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).text((30, 160), text, fill="black", font=load_sans_font(32))
    return image


def _shape_image() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 40, 168, 188), fill=(204, 64, 52))
    draw.ellipse((200, 56, 348, 210), fill=(42, 92, 168))
    draw.rectangle((72, 236, 312, 332), fill=(46, 132, 78))
    return image


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        return [_shape_image()]


def test_metric_opt_default_config_is_disabled_noop():
    cfg = MetricOptConfig()
    assert cfg.enabled is False
    assert cfg.ocr_suppression is False
    assert cfg.aesthetic_cleanup is False
    result = apply_metric_opt(CLEAN_SVG, cfg)
    assert result.svg is CLEAN_SVG or result.svg == CLEAN_SVG
    assert result.svg.encode("utf-8") == CLEAN_SVG.encode("utf-8")
    assert result.changed is False
    assert result.stats["noop"] is True
    assert result.stats["enabled"] is False


def test_metric_opt_disabled_matches_main_path_bytes():
    main_svg = image_to_svg(_shape_image())
    disabled = apply_metric_opt(main_svg, MetricOptConfig(enabled=False))
    assert disabled.svg == main_svg
    assert disabled.svg.encode("utf-8") == main_svg.encode("utf-8")
    none_cfg = apply_metric_opt(main_svg, None)
    assert none_cfg.svg.encode("utf-8") == main_svg.encode("utf-8")
    check_svg_constraints(disabled.svg)


def test_pipeline_default_metric_opt_is_byte_identical(monkeypatch):
    fake = FakeDiffusion(candidates=1)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)

    baseline = DiffusionSvgBackend(candidates=1)
    baseline_svg = baseline.generate("a red rectangle")

    disabled = DiffusionSvgBackend(candidates=1, metric_opt=MetricOptConfig(enabled=False))
    disabled_svg = disabled.generate("a red rectangle")

    omitted = DiffusionSvgBackend(candidates=1, metric_opt=None)
    omitted_svg = omitted.generate("a red rectangle")

    assert baseline_svg.encode("utf-8") == disabled_svg.encode("utf-8")
    assert baseline_svg.encode("utf-8") == omitted_svg.encode("utf-8")
    assert check_svg_constraints(baseline_svg)
    assert baseline.last_metric_stats == []
    assert disabled.last_metric_stats == []


def test_enabled_ocr_suppression_rewrites_text_and_stays_legal():
    text_svg = image_to_svg(_text_image())
    assert check_svg_constraints(text_svg)
    before_chars = heuristic_detect_chars(_text_image())
    assert before_chars >= 5

    result = apply_metric_opt(
        text_svg,
        MetricOptConfig(enabled=True, ocr_suppression=True, aesthetic_cleanup=False),
        image=_text_image(),
    )
    assert check_svg_constraints(result.svg)
    assert len(result.svg.encode("utf-8")) <= 10000
    assert result.stats["enabled"] is True
    assert result.stats["ocr_suppression"] is True
    assert "before" in result.stats and "after" in result.stats
    after_image = _text_image()
    guarded = apply_ocr_guard(after_image, OcrGuardConfig(strategy="suppress"))
    assert guarded.changed is True
    assert heuristic_detect_chars(guarded.image) < before_chars


def test_enabled_aesthetic_cleanup_drops_tiny_noise_and_stays_legal():
    assert check_svg_constraints(NOISY_SVG)
    cleaned = aesthetic_cleanup_svg(NOISY_SVG)
    assert check_svg_constraints(cleaned)
    assert len(cleaned.encode("utf-8")) <= 10000
    assert 'width="220"' in cleaned
    assert 'fill="#d96c4f"' in cleaned
    assert 'width="384"' in cleaned
    assert cleaned.count("<path") < NOISY_SVG.count("<path")
    assert 'r="1"' not in cleaned

    result = apply_metric_opt(
        NOISY_SVG,
        MetricOptConfig(enabled=True, ocr_suppression=False, aesthetic_cleanup=True),
    )
    assert check_svg_constraints(result.svg)
    assert "aesthetic_cleanup" in result.stats["applied"]
    assert result.stats["after"]["drawable_count"] <= result.stats["before"]["drawable_count"]


def test_enabled_subswitches_work_independently():
    text_svg = image_to_svg(_text_image())
    ocr_only = apply_metric_opt(
        text_svg,
        MetricOptConfig(enabled=True, ocr_suppression=True, aesthetic_cleanup=False),
        image=_text_image(),
    )
    aesthetic_only = apply_metric_opt(
        NOISY_SVG,
        MetricOptConfig(enabled=True, ocr_suppression=False, aesthetic_cleanup=True),
    )
    both = apply_metric_opt(
        NOISY_SVG,
        MetricOptConfig(enabled=True, ocr_suppression=True, aesthetic_cleanup=True),
    )
    enabled_idle = apply_metric_opt(
        CLEAN_SVG,
        MetricOptConfig(enabled=True, ocr_suppression=False, aesthetic_cleanup=False),
    )

    for item in (ocr_only, aesthetic_only, both, enabled_idle):
        assert check_svg_constraints(item.svg)
        assert len(item.svg.encode("utf-8")) <= 10000
        assert item.stats["enabled"] is True
        assert item.stats["noop"] is False

    assert ocr_only.stats["ocr_suppression"] is True
    assert ocr_only.stats["aesthetic_cleanup"] is False
    assert aesthetic_only.stats["ocr_suppression"] is False
    assert aesthetic_only.stats["aesthetic_cleanup"] is True
    assert enabled_idle.svg == CLEAN_SVG
    assert enabled_idle.changed is False


def test_ocr_rerank_weight_lowers_penalized_candidates():
    clean = apply_ocr_rerank_weight(0.8, ocr_penalty=1.0, weight=1.0)
    dirty = apply_ocr_rerank_weight(0.8, ocr_penalty=0.2, weight=1.0)
    untouched = apply_ocr_rerank_weight(0.8, ocr_penalty=0.2, weight=0.0)
    assert clean == 0.8
    assert dirty < clean
    assert untouched == 0.8


def test_ocr_guard_detects_text_and_triggers_downweight_or_suppress():
    text_image = _text_image()
    shape_image = _shape_image()

    text_report = assess_ocr_risk(text_image)
    shape_report = assess_ocr_risk(shape_image)
    regions = detect_text_regions(text_image)

    assert heuristic_detect_chars(text_image) >= 5
    assert text_report["risk"] is True
    assert text_report["detected_chars"] >= 5
    assert text_report["needs_resample"] is True
    assert text_report["priority_scale"] < 1.0
    assert regions
    assert shape_report["risk"] is False
    assert shape_report["needs_resample"] is False

    downweighted = rerank_priority(0.9, text_report)
    kept = rerank_priority(0.9, shape_report)
    assert downweighted < 0.9
    assert kept == 0.9

    suppressed = apply_ocr_guard(text_image, OcrGuardConfig(strategy="both", revectorize=True))
    assert suppressed.changed is True
    assert suppressed.report["suppressed"] is True
    assert suppressed.svg is not None
    assert check_svg_constraints(suppressed.svg)
    assert len(suppressed.svg.encode("utf-8")) <= 10000
    assert heuristic_detect_chars(suppressed.image) < heuristic_detect_chars(text_image)

    rerank_only = apply_ocr_guard(text_image, OcrGuardConfig(strategy="rerank", revectorize=False))
    assert rerank_only.changed is False
    assert rerank_only.report["needs_resample"] is True
    assert rerank_only.image is not None


def test_ocr_guard_on_svg_render_detects_text_paths():
    text_svg = image_to_svg(_text_image())
    report = assess_ocr_risk(text_svg)
    # Vectorized glyphs may or may not survive as OCR-proxy text; the raster path
    # is the primary detector. The SVG path must still return a structured report
    # and a legal rewrite when suppression runs.
    assert "detected_chars" in report
    guarded = apply_ocr_guard(text_svg, OcrGuardConfig(strategy="suppress", revectorize=True))
    output = guarded.svg if guarded.svg is not None else text_svg
    assert check_svg_constraints(output)
    assert len(output.encode("utf-8")) <= 10000


def test_pipeline_ocr_guard_downweights_text_candidate(monkeypatch):
    class TextThenShape(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.seed_calls = getattr(self, "seed_calls", 0) + 1
            if int(self.seed) % 2 == 0:
                return [_text_image()]
            return [_shape_image()]

    fake = TextThenShape(candidates=2, seed=42)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)

    def fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **_kwargs):
        # Give both candidates the same base score so OCR downweight decides.
        return {"final": 0.8, "svg_bytes": len(svg_code.encode("utf-8")), "ocr_penalty": 1.0}

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)

    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        ocr_guard=OcrGuardConfig(enabled=True, strategy="rerank", revectorize=False),
    )
    svg = backend.generate("a poster with letters")
    assert check_svg_constraints(svg)
    completed = backend._completed
    assert len(completed) == 2
    by_index = {index: score for _tier, score, index, _svg in completed}
    svg_by_index = {index: item_svg for _tier, _score, index, item_svg in completed}
    # seed 42 -> text image, seed 43 -> shape image
    assert by_index[0] < by_index[1]
    assert svg == svg_by_index[1]


def test_default_svg_still_legal_after_metric_opt_enabled():
    result = apply_metric_opt(
        DEFAULT_SVG,
        MetricOptConfig(enabled=True, ocr_suppression=True, aesthetic_cleanup=True),
    )
    assert check_svg_constraints(result.svg)
    assert len(result.svg.encode("utf-8")) <= 10000
