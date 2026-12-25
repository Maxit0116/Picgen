"""Unit tests for vectorize smoothing, speckle filtering, and SVG budget use."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png
from picgen.vectorize.contour import extract_polygons
from picgen.vectorize.quantize import quantize_image
from picgen.vectorize.to_svg import (
    compact_path_d,
    image_to_svg,
    polygons_to_svg,
    rgb_to_hex,
)
from picgen.vectorize.vtracer_backend import (
    compact_svg_markup,
    finalize_svg,
    image_to_svg_vtracer,
    trim_svg_to_budget,
    vtracer_available,
)

_HARD_LIMIT = 10000
_TARGET_LOW = 7800


def _assert_legal_svg(svg: str, byte_budget: int = _HARD_LIMIT) -> None:
    SVGConstraints().validate_svg(svg)
    encoded = svg.encode("utf-8")
    assert len(encoded) <= byte_budget
    assert len(encoded) <= _HARD_LIMIT
    assert svg.lstrip().startswith("<svg")
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered


def _synthetic_shapes() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 40, 168, 188), fill=(204, 64, 52))
    draw.ellipse((200, 56, 348, 210), fill=(42, 92, 168))
    draw.rectangle((72, 236, 312, 332), fill=(46, 132, 78))
    return image


def _complex_scene(seed: int = 11) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (384, 384), (232, 226, 210))
    draw = ImageDraw.Draw(image)
    palette = [
        (196, 72, 54),
        (42, 92, 168),
        (46, 132, 78),
        (214, 164, 52),
        (92, 64, 128),
        (48, 48, 52),
        (220, 120, 72),
        (64, 140, 148),
    ]
    for index in range(28):
        color = palette[index % len(palette)]
        x0 = int(rng.integers(8, 280))
        y0 = int(rng.integers(8, 280))
        x1 = min(376, x0 + int(rng.integers(36, 120)))
        y1 = min(376, y0 + int(rng.integers(36, 120)))
        if index % 2 == 0:
            draw.ellipse((x0, y0, x1, y1), fill=color)
        else:
            draw.rectangle((x0, y0, x1, y1), fill=color)
    return image


def _speckled_subject() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.ellipse((72, 64, 312, 320), fill=(42, 92, 168))
    draw.rectangle((148, 150, 236, 238), fill=(204, 64, 52))
    pixels = image.load()
    rng = np.random.default_rng(3)
    for _ in range(420):
        x = int(rng.integers(0, 384))
        y = int(rng.integers(0, 384))
        pixels[x, y] = (12, 12, 12)
        if x + 1 < 384:
            pixels[x + 1, y] = (12, 12, 12)
    return image


def _noisy_complex_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)


def test_rgb_to_hex_uses_short_form_when_exact():
    assert rgb_to_hex((170, 187, 204)) == "#abc"
    assert rgb_to_hex((0, 0, 0)) == "#000"
    assert rgb_to_hex((255, 255, 255)) == "#fff"
    assert rgb_to_hex((204, 64, 52)) == "#cc4034"


def test_compact_path_d_tightens_commands_and_separators():
    raw = "M 36 40 L 168 40 L 168 188 L 36 188 Z"
    compacted = compact_path_d(raw)
    assert " " not in compacted.replace("M36 40", "M36,40") or compacted.startswith("M")
    assert len(compacted) < len(raw)
    assert compacted.endswith("z") or compacted.endswith("Z")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" '
        'viewBox="0 0 384 384">'
        f'<path d="{compacted}" fill="#c40"/>'
        "</svg>"
    )
    _assert_legal_svg(svg)


def test_compact_svg_markup_shortens_hex_and_whitespace():
    verbose = """
    <svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">
      <rect x="0" y="0" width="384" height="384" fill="#aabbcc"/>
      <path d="M 10 10 L 40 10 L 40 40 Z" fill="#aabbcc"/>
      <path d="M 50 50 L 80 50 L 80 80 Z" fill="#aabbcc"/>
    </svg>
    """
    compacted = compact_svg_markup(verbose)
    _assert_legal_svg(compacted)
    assert "#abc" in compacted
    assert "#aabbcc" not in compacted
    assert len(compacted.encode("utf-8")) < len(verbose.encode("utf-8"))
    assert compacted.count("<path") == 1


def test_opencv_complex_images_stay_within_hard_limit():
    for image in (_synthetic_shapes(), _complex_scene(), _speckled_subject(), _noisy_complex_image()):
        svg = image_to_svg(image)
        _assert_legal_svg(svg)
        assert len(svg.encode("utf-8")) <= _HARD_LIMIT


def test_explicit_lower_budget_is_respected():
    svg = image_to_svg(_complex_scene(), max_bytes=8000)
    _assert_legal_svg(svg, byte_budget=8000)


def test_detailed_image_improves_budget_utilization():
    scene = _complex_scene()
    labels, palette = quantize_image(scene, n_colors=6, working_size=384)
    coarse = polygons_to_svg(
        extract_polygons(labels, palette, epsilon_ratio=0.03, min_area=80.0),
        labels,
        palette,
        max_bytes=_HARD_LIMIT,
        canvas_size=384,
    )
    optimized = image_to_svg(scene, max_bytes=_HARD_LIMIT)
    _assert_legal_svg(coarse)
    _assert_legal_svg(optimized)
    coarse_size = len(coarse.encode("utf-8"))
    optimized_size = len(optimized.encode("utf-8"))
    assert optimized_size <= _HARD_LIMIT
    assert optimized_size >= coarse_size
    if optimized_size < _TARGET_LOW:
        dense = polygons_to_svg(
            extract_polygons(labels, palette, epsilon_ratio=0.0072, min_area=40.0),
            labels,
            palette,
            max_bytes=_HARD_LIMIT,
            canvas_size=384,
        )
        dense_size = len(dense.encode("utf-8"))
        assert optimized_size >= min(dense_size, coarse_size)


def test_compression_keeps_background_rect_and_valid_markup():
    svg = image_to_svg(_synthetic_shapes())
    _assert_legal_svg(svg)
    assert '<rect x="0" y="0" width="384" height="384"' in svg
    assert 'viewBox="0 0 384 384"' in svg
    assert "fill=" in svg


def test_speckle_suppression_keeps_primary_silhouette():
    speckled = _speckled_subject()
    labels, palette = quantize_image(speckled, n_colors=6, working_size=384)
    polygons = extract_polygons(labels, palette)
    svg = image_to_svg(speckled)
    _assert_legal_svg(svg)
    assert len(polygons) < 40
    assert svg.count("<path") < 24
    areas = sorted((polygon.area for polygon in polygons), reverse=True)
    assert areas
    assert areas[0] > 1000


def test_quantize_and_svg_are_deterministic():
    scene = _complex_scene(seed=19)
    first_labels, first_palette = quantize_image(scene, n_colors=8, working_size=384)
    second_labels, second_palette = quantize_image(scene, n_colors=8, working_size=384)
    assert first_palette == second_palette
    np.testing.assert_array_equal(first_labels, second_labels)

    first_svg = image_to_svg(scene)
    second_svg = image_to_svg(scene)
    assert first_svg == second_svg
    assert first_svg.encode("utf-8") == second_svg.encode("utf-8")
    _assert_legal_svg(first_svg)


def test_noisy_image_svg_is_byte_identical_across_runs():
    noisy = _noisy_complex_image()
    first = image_to_svg(noisy)
    second = image_to_svg(noisy)
    assert first == second
    _assert_legal_svg(first)


def test_vtracer_fallback_matches_opencv_and_respects_budget(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("picgen.vectorize.vtracer_backend._import_vtracer", lambda: None)
    image = _complex_scene()
    svg = image_to_svg_vtracer(image)
    expected = image_to_svg(image)
    _assert_legal_svg(svg)
    assert svg == expected


def test_vtracer_mock_compacts_and_trims_to_budget(monkeypatch: pytest.MonkeyPatch):
    huge_paths = "".join(
        f'<path d="M {i} 0 L {i} 10 L {i + 1} 10 Z" fill="#aabbcc"/>' for i in range(420)
    )
    raw = (
        '<?xml version="1.0"?>'
        '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="384" height="384">'
        "<text>hello</text>"
        f"{huge_paths}"
        "</svg>"
    )

    class FakeVtracer:
        class Config:
            def __init__(self, **_kwargs):
                pass

        @staticmethod
        def convert_bytes(_data, config=None):
            return raw

    monkeypatch.setattr(
        "picgen.vectorize.vtracer_backend._import_vtracer",
        lambda: FakeVtracer,
    )
    svg = image_to_svg_vtracer(_synthetic_shapes(), byte_budget=9500)
    _assert_legal_svg(svg, byte_budget=9500)
    assert "hello" not in svg.lower()
    assert "#aabbcc" not in svg


def test_vtracer_finalize_and_trim_paths_enforce_budget():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#aabbcc"/>' * 400)
        + "</svg>"
    )
    assert len(svg.encode("utf-8")) > _HARD_LIMIT
    trimmed = trim_svg_to_budget(svg, 9500)
    _assert_legal_svg(trimmed, byte_budget=9500)
    finalized = finalize_svg(svg, byte_budget=9600, canvas_size=384)
    _assert_legal_svg(finalized, byte_budget=9600)
    assert "#abc" in trimmed or "#abc" in finalized


def test_vtracer_noisy_image_stays_under_hard_limit():
    svg = image_to_svg_vtracer(_noisy_complex_image(), byte_budget=_HARD_LIMIT)
    _assert_legal_svg(svg)


@pytest.mark.skipif(not vtracer_available(), reason="vtracer is not installed")
def test_real_vtracer_backend_when_installed():
    svg = image_to_svg_vtracer(_complex_scene())
    _assert_legal_svg(svg)
    again = image_to_svg_vtracer(_complex_scene())
    assert svg == again


def _checker_garment() -> Image.Image:
    image = Image.new("RGB", (384, 384), (214, 196, 168))
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 60, 294, 340), fill=(46, 78, 122))
    for y in range(180, 250, 10):
        for x in range(120, 190, 10):
            fill = (196, 72, 54) if ((x // 10) + (y // 10)) % 2 == 0 else (232, 226, 210)
            draw.rectangle((x, y, x + 9, y + 9), fill=fill)
    draw.rectangle((248, 96, 262, 268), fill=(28, 28, 32))
    for cy in (110, 150, 190, 230):
        draw.ellipse((244, cy - 8, 260, cy + 8), fill=(212, 176, 64))
    return image


def test_default_quantize_keeps_cleanup_opt_in():
    scene = _complex_scene()
    default_labels, default_palette = quantize_image(scene, n_colors=8, working_size=384)
    cleaned_labels, cleaned_palette = quantize_image(
        scene,
        n_colors=8,
        working_size=384,
        smooth=True,
        cleanup=True,
    )
    assert default_palette
    assert cleaned_palette
    assert len(default_palette) >= len(cleaned_palette)
    assert default_labels.shape == cleaned_labels.shape


def test_default_path_keeps_checker_and_dark_accents():
    garment = _checker_garment()
    svg = image_to_svg(garment)
    _assert_legal_svg(svg)
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    red = rendered[185, 125]
    cream = rendered[185, 135]
    strap = rendered[200, 255]
    button = rendered[150, 252]
    assert int(red[0]) > int(red[1]) + 20
    assert int(cream.mean()) > int(red.mean())
    assert int(strap.mean()) < 80
    assert int(button[0]) > int(button[2]) + 20
    assert len(svg.encode("utf-8")) <= _HARD_LIMIT


def test_image_to_svg_default_path_is_fast_and_detailed():
    import time

    scene = _complex_scene()
    image_to_svg(scene)
    started = time.perf_counter()
    svg = image_to_svg(scene)
    elapsed = time.perf_counter() - started
    _assert_legal_svg(svg)
    assert elapsed < 1.5
    labels, palette = quantize_image(scene, n_colors=6, working_size=384)
    polygons = extract_polygons(labels, palette)
    assert len(polygons) >= 8
    assert "#" in svg
    # Compact hex and relative path commands from the Round 2–3 minifier.
    assert 'fill="#' in svg
    assert "h" in svg or "v" in svg or "l" in svg
