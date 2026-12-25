"""Unit tests for cleaner SVG vectorization and text-artifact risk."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.artifacts import (
    estimate_text_artifact_risk,
    estimate_text_artifact_risk_image,
)
from picgen.vectorize.contour import extract_polygons
from picgen.vectorize.quantize import quantize_image
from picgen.vectorize.to_svg import (
    _color_search_order,
    image_to_svg,
    is_dark_squiggle_polygon,
)

_HARD_LIMIT = 10000


def _assert_legal_svg(svg: str, byte_budget: int = _HARD_LIMIT) -> None:
    SVGConstraints().validate_svg(svg)
    encoded = svg.encode("utf-8")
    assert len(encoded) <= byte_budget
    assert len(encoded) <= _HARD_LIMIT
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered
    assert "stroke=" not in lowered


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


def _textured_lagoon() -> Image.Image:
    image = Image.new("RGB", (384, 384), (170, 198, 216))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 200, 384, 384), fill=(52, 128, 124))
    arr = np.asarray(image).astype(np.int16)
    yy, xx = np.mgrid[0:384, 0:384]
    ripples = (18 * np.sin(xx / 7.0) + 12 * np.sin(yy / 5.0 + xx / 19.0)).astype(np.int16)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + ripples, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] + ripples // 2, 0, 255)
    edges = (np.abs(np.sin(yy / 4.5 + np.sin(xx / 13.0))) > 0.92) & (yy > 205)
    arr[edges] = (16, 24, 28)
    return Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))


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


def _signature_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" '
        'viewBox="0 0 384 384">',
        '<rect x="0" y="0" width="384" height="384" fill="#efe8d8"/>',
    ]
    for index, x in enumerate(range(40, 220, 14)):
        y = 180 + (index % 3)
        parts.append(f'<path d="M{x} {y}h8v3h-8z" fill="#1a1a1a"/>')
    parts.append("</svg>")
    return "".join(parts)


def _ripple_band_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" '
        'viewBox="0 0 384 384">',
        '<rect x="0" y="0" width="384" height="384" fill="#348a80"/>',
    ]
    for y in range(220, 340, 10):
        parts.append(f'<path d="M10 {y}h360v4h-360z" fill="#132225"/>')
    parts.append("</svg>")
    return "".join(parts)


def _clean_svg() -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" '
        'viewBox="0 0 384 384">'
        '<rect x="0" y="0" width="384" height="384" fill="#ece6d8"/>'
        '<path d="M36 40h132v148h-132z" fill="#cc4034"/>'
        '<path d="M200 56h148v154h-148z" fill="#2a5ca8"/>'
        "</svg>"
    )


def test_default_color_search_allows_richer_palettes_up_to_ten():
    order = _color_search_order(6)
    assert order[0] == 6
    assert max(order) <= 10
    assert 8 in order
    assert 10 in order
    assert 12 not in order


def test_explicit_richer_palette_remains_available():
    order = _color_search_order(10)
    assert order[0] == 10
    svg = image_to_svg(_synthetic_shapes(), n_colors=10)
    _assert_legal_svg(svg)


def test_default_path_quantizes_at_most_twice_and_never_above_ten(monkeypatch: pytest.MonkeyPatch):
    seen: list[int] = []
    real_quantize = quantize_image

    def _spy(image, n_colors=6, working_size=384, seed=42, **kwargs):
        seen.append(int(n_colors))
        return real_quantize(image, n_colors=n_colors, working_size=working_size, seed=seed, **kwargs)

    monkeypatch.setattr("picgen.vectorize.to_svg.quantize_image", _spy)
    svg = image_to_svg(_complex_scene())
    _assert_legal_svg(svg)
    assert seen
    assert seen[0] == 6
    assert len(seen) <= 2
    assert max(seen) <= 10


def test_generated_svgs_are_fill_only_and_within_budget():
    noisy = np.random.default_rng(7).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    for image in (_synthetic_shapes(), _complex_scene(), _speckled_subject(), _textured_lagoon(), noisy):
        svg = image_to_svg(image)
        _assert_legal_svg(svg)
        assert len(svg.encode("utf-8")) <= _HARD_LIMIT


def test_complex_outputs_stay_within_hard_limit():
    svg = image_to_svg(_textured_lagoon())
    _assert_legal_svg(svg)
    size = len(svg.encode("utf-8"))
    assert size <= _HARD_LIMIT
    assert svg.count("<path") < 80


def test_speckle_and_micro_contour_suppression():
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


def test_opt_in_artifact_filter_drops_dark_squiggle_polygons():
    lagoon = _textured_lagoon()
    labels, palette = quantize_image(lagoon, n_colors=6, working_size=384, smooth=True, cleanup=True)
    polygons = extract_polygons(labels, palette, filter_artifacts=True)
    svg = image_to_svg(lagoon)
    _assert_legal_svg(svg)
    assert not any(is_dark_squiggle_polygon(polygon, 384) for polygon in polygons)
    assert svg.count("<path") < 80


def test_default_lagoon_keeps_traceable_detail_under_budget():
    lagoon = _textured_lagoon()
    labels, palette = quantize_image(lagoon, n_colors=6, working_size=384)
    polygons = extract_polygons(labels, palette)
    svg = image_to_svg(lagoon)
    _assert_legal_svg(svg)
    assert polygons
    assert svg.count("<path") < 80
    assert estimate_text_artifact_risk(svg) <= 1.0


def test_estimate_text_artifact_risk_bounds_and_ranking():
    clean = estimate_text_artifact_risk(_clean_svg())
    signature = estimate_text_artifact_risk(_signature_svg())
    ripples = estimate_text_artifact_risk(_ripple_band_svg())
    empty = estimate_text_artifact_risk("")
    generated = estimate_text_artifact_risk(image_to_svg(_synthetic_shapes()))

    for value in (clean, signature, ripples, empty, generated):
        assert 0.0 <= value <= 1.0

    assert empty == 0.0
    assert clean < 0.25
    assert generated < 0.35
    assert signature > clean
    assert signature >= 0.45
    assert ripples > clean
    assert ripples >= 0.45
    assert estimate_text_artifact_risk(_signature_svg()) == signature


def test_image_artifact_helper_flags_signature_like_marks():
    clean = _synthetic_shapes()
    marked = _synthetic_shapes()
    draw = ImageDraw.Draw(marked)
    for index, x in enumerate(range(48, 220, 16)):
        y = 300 + (index % 2)
        draw.line((x, y, x + 10, y + 6), fill=(12, 12, 12), width=2)
        draw.arc((x, y - 4, x + 12, y + 10), 200, 20, fill=(8, 8, 8))
    clean_risk = estimate_text_artifact_risk_image(clean)
    marked_risk = estimate_text_artifact_risk_image(marked)
    assert 0.0 <= clean_risk <= 1.0
    assert 0.0 <= marked_risk <= 1.0
    assert marked_risk >= clean_risk


def test_public_image_to_svg_signature_stays_compatible():
    svg = image_to_svg(_synthetic_shapes(), 6, 10000, 384)
    _assert_legal_svg(svg)
    targeted = image_to_svg(_complex_scene(), n_colors=6, max_bytes=10000, canvas_size=384, target_bytes=8200)
    _assert_legal_svg(targeted)
