import re
import time

import numpy as np
from PIL import Image, ImageDraw

from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png
from picgen.vectorize import image_to_svg
from picgen.vectorize.quantize import _CLOSE_COLOR_DISTANCE, _merge_close_colors, quantize_image


def _synthetic_shapes() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 40, 168, 188), fill=(204, 64, 52))
    draw.ellipse((200, 56, 348, 210), fill=(42, 92, 168))
    draw.rectangle((72, 236, 312, 332), fill=(46, 132, 78))
    return image


def test_synthetic_geometry_converts_to_valid_svg():
    svg = image_to_svg(_synthetic_shapes())
    SVGConstraints().validate_svg(svg)
    assert svg.startswith("<svg")
    assert 'width="384"' in svg
    assert 'height="384"' in svg
    assert 'viewBox="0 0 384 384"' in svg


def test_output_has_no_text_or_image_elements():
    svg = image_to_svg(_synthetic_shapes())
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered
    SVGConstraints().validate_svg(svg)


def _noisy_complex_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)


def test_noisy_complex_image_stays_under_byte_budget():
    svg = image_to_svg(_noisy_complex_image())
    encoded = svg.encode("utf-8")
    assert len(encoded) <= 10000
    SVGConstraints().validate_svg(svg)
    assert "<text" not in svg.lower()
    assert "<image" not in svg.lower()


def test_image_to_svg_is_byte_identical_across_runs():
    noisy = _noisy_complex_image()
    first = image_to_svg(noisy)
    second = image_to_svg(noisy)
    assert first == second
    assert first.encode("utf-8") == second.encode("utf-8")
    encoded = first.encode("utf-8")
    assert len(encoded) <= 10000
    SVGConstraints().validate_svg(first)
    SVGConstraints().validate_svg(second)
    lowered = first.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered


def test_background_rect_exists():
    svg = image_to_svg(_synthetic_shapes())
    SVGConstraints().validate_svg(svg)
    assert '<rect x="0" y="0" width="384" height="384"' in svg


_KHAKI = (195, 176, 145)  # #c3b091
_BEIGE = (245, 245, 220)
_GREY = (128, 128, 128)
_AZURE = (0, 127, 255)
_TAN = (210, 180, 140)
_FILL_RE = re.compile(r'fill="(#[0-9a-fA-F]{3,6})"')


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return tuple(int(digits[index : index + 2], 16) for index in (0, 2, 4))


def _color_distance(left: tuple[int, int, int], right: tuple[int, int, int]) -> float:
    delta = np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)
    return float(np.sqrt(np.dot(delta, delta)))


def _nearest_distance(color: tuple[int, int, int], palette: list[tuple[int, int, int]]) -> float:
    return min(_color_distance(color, other) for other in palette)


def _svg_fill_rgbs(svg: str) -> list[tuple[int, int, int]]:
    return [_hex_to_rgb(value) for value in _FILL_RE.findall(svg)]


def _named_color_scene() -> Image.Image:
    image = Image.new("RGB", (384, 384), _BEIGE)
    draw = ImageDraw.Draw(image)
    draw.polygon([(36, 40), (168, 48), (92, 176)], fill=_KHAKI)
    draw.polygon([(208, 36), (348, 88), (246, 184)], fill=_KHAKI)
    draw.polygon([(48, 220), (176, 208), (118, 352)], fill=_KHAKI)
    draw.ellipse((214, 214, 354, 354), fill=_AZURE)
    draw.ellipse((246, 246, 326, 326), fill=_BEIGE)
    draw.rectangle((168, 168, 214, 214), fill=_GREY)
    draw.rectangle((18, 182, 78, 214), fill=_TAN)
    return image


def test_close_color_distance_keeps_khaki_and_tan_apart():
    assert _CLOSE_COLOR_DISTANCE <= 10.0
    image = _named_color_scene()
    labels, palette = quantize_image(image, n_colors=6, working_size=384)
    merged_labels, merged_palette = _merge_close_colors(labels, palette, max_distance=20.0)
    assert _nearest_distance(_KHAKI, merged_palette) <= 2.0
    assert _nearest_distance(_TAN, merged_palette) <= 2.0
    tight_labels, tight_palette = _merge_close_colors(labels, palette)
    assert tight_palette == merged_palette
    np.testing.assert_array_equal(tight_labels, merged_labels)
    cleaned_labels, cleaned_palette = quantize_image(
        image,
        n_colors=6,
        working_size=384,
        cleanup=True,
    )
    assert cleaned_labels.shape == labels.shape
    assert _nearest_distance(_KHAKI, cleaned_palette) <= 8.0
    assert _nearest_distance(_TAN, cleaned_palette) <= 8.0
    assert _nearest_distance(_BEIGE, cleaned_palette) <= 8.0
    assert _nearest_distance(_GREY, cleaned_palette) <= 8.0
    assert _nearest_distance(_AZURE, cleaned_palette) <= 8.0


def test_named_khaki_scene_preserves_palette_under_budget():
    image = _named_color_scene()
    started = time.perf_counter()
    svg = image_to_svg(image)
    elapsed = time.perf_counter() - started
    encoded = svg.encode("utf-8")
    SVGConstraints().validate_svg(svg)
    assert len(encoded) <= 10000
    assert elapsed < 1.5
    fills = _svg_fill_rgbs(svg)
    assert fills
    assert _nearest_distance(_KHAKI, fills) <= 8.0
    assert _nearest_distance(_BEIGE, fills) <= 8.0
    assert _nearest_distance(_GREY, fills) <= 8.0
    assert _nearest_distance(_AZURE, fills) <= 8.0
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    khaki_pixel = tuple(int(v) for v in rendered[90, 90])
    azure_pixel = tuple(int(v) for v in rendered[230, 284])
    beige_pixel = tuple(int(v) for v in rendered[12, 12])
    grey_pixel = tuple(int(v) for v in rendered[190, 190])
    tan_pixel = tuple(int(v) for v in rendered[198, 48])
    assert _color_distance(khaki_pixel, _KHAKI) <= 12.0
    assert _color_distance(azure_pixel, _AZURE) <= 18.0
    assert _color_distance(beige_pixel, _BEIGE) <= 12.0
    assert _color_distance(grey_pixel, _GREY) <= 12.0
    assert _color_distance(tan_pixel, _TAN) <= 12.0
    assert _color_distance(khaki_pixel, _TAN) > 8.0


def test_image_to_svg_supports_deterministic_palette_and_epsilon_perturbations():
    image = _named_color_scene()
    started = time.perf_counter()
    richer = image_to_svg(image, n_colors=8)
    finer = image_to_svg(image, epsilon_ratio=0.011)
    elapsed = time.perf_counter() - started
    for svg in (richer, finer):
        SVGConstraints().validate_svg(svg)
        assert len(svg.encode("utf-8")) <= 10000
        fills = _svg_fill_rgbs(svg)
        assert _nearest_distance(_KHAKI, fills) <= 8.0
        assert _nearest_distance(_AZURE, fills) <= 8.0
    assert elapsed < 1.5
    assert image_to_svg(image, n_colors=8) == richer
    assert image_to_svg(image, epsilon_ratio=0.011) == finer


def test_noisy_khaki_triangles_keep_named_fill_after_budget_refine():
    rng = np.random.default_rng(3)
    image = _named_color_scene()
    pixels = np.asarray(image).astype(np.int16)
    pixels = np.clip(pixels + rng.integers(-10, 11, size=pixels.shape, dtype=np.int16), 0, 255)
    noisy = Image.fromarray(pixels.astype(np.uint8))
    svg = image_to_svg(noisy)
    SVGConstraints().validate_svg(svg)
    assert len(svg.encode("utf-8")) <= 10000
    fills = _svg_fill_rgbs(svg)
    assert _nearest_distance(_KHAKI, fills) <= 18.0
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    khaki_pixel = tuple(int(v) for v in rendered[90, 90])
    assert _color_distance(khaki_pixel, _KHAKI) <= 24.0
    assert _color_distance(khaki_pixel, _BEIGE) > 24.0
