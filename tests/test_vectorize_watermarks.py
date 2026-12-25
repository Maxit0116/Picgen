"""Watermark helpers and restored default vectorize fidelity."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png
from picgen.vectorize.artifacts import detect_text_overlay_mask, suppress_text_overlays
from picgen.vectorize.to_svg import image_to_svg

_HARD_LIMIT = 10000


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", size)
        except OSError:
            return ImageFont.load_default()


def _assert_legal_svg(svg: str) -> None:
    SVGConstraints().validate_svg(svg)
    encoded = svg.encode("utf-8")
    assert len(encoded) <= _HARD_LIMIT
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered


def _photo_like(seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:384, 0:384]
    land = np.zeros((384, 384, 3), dtype=np.uint8)
    land[:, :, 0] = np.clip(70 + yy // 3, 0, 255)
    land[:, :, 1] = np.clip(110 + xx // 5, 0, 255)
    land[:, :, 2] = np.clip(190 - yy // 4, 0, 255)
    land[230:, :, 0] = np.clip(30 + (xx[230:] % 40), 0, 255)
    land[230:, :, 1] = 95
    land[230:, :, 2] = 48
    for x in range(384):
        peak = 140 + int(40 * np.sin(x / 28.0) + 20 * np.sin(x / 11.0))
        land[peak:230, x] = (90, 88, 92)
    noise = rng.integers(-10, 11, size=land.shape, dtype=np.int16)
    land = np.clip(land.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(land)


def _overlay_text(
    base: Image.Image,
    text: str,
    fill: tuple[int, int, int],
    xy: tuple[int, int],
    size: int,
    alpha: int = 230,
) -> Image.Image:
    canvas = base.convert("RGBA")
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.text(xy, text, fill=fill + (alpha,), font=_font(size))
    return Image.alpha_composite(canvas, layer).convert("RGB")


def _abstract_scene() -> Image.Image:
    image = Image.new("RGB", (384, 384), (40, 90, 80))
    draw = ImageDraw.Draw(image)
    draw.polygon([(40, 40), (180, 60), (150, 200), (30, 180)], fill=(180, 160, 70))
    draw.ellipse((200, 80, 350, 240), fill=(40, 80, 160))
    draw.polygon([(80, 240), (300, 250), (280, 350), (60, 340)], fill=(160, 50, 90))
    return image


def _crescent_row() -> Image.Image:
    image = Image.new("RGB", (384, 384), (20, 70, 80))
    draw = ImageDraw.Draw(image)
    for cx in range(40, 340, 50):
        draw.ellipse((cx, 80, cx + 36, 116), fill=(40, 140, 200))
        draw.ellipse((cx + 10, 80, cx + 46, 116), fill=(20, 70, 80))
    return image


def _lagoon() -> Image.Image:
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
    return Image.fromarray(arr.astype(np.uint8))


def _region_mse(left: Image.Image, right: Image.Image, box: tuple[int, int, int, int]) -> float:
    a = np.asarray(left.crop(box), dtype=np.float32)
    b = np.asarray(right.crop(box), dtype=np.float32)
    return float(np.mean((a - b) ** 2))


def test_detect_text_overlay_mask_flags_watermarks_and_skips_clean_scenes():
    clean = _photo_like()
    marked = _overlay_text(clean, "freepik", (255, 255, 255), (90, 340), 32)
    assert int(detect_text_overlay_mask(clean).max()) == 0
    assert int(detect_text_overlay_mask(marked).max()) == 255
    assert int(detect_text_overlay_mask(_crescent_row()).max()) == 0
    assert int(detect_text_overlay_mask(_abstract_scene()).max()) == 0


def test_suppress_text_overlays_is_noop_on_clean_raster():
    clean = _photo_like()
    cleaned = suppress_text_overlays(clean)
    np.testing.assert_array_equal(cleaned, np.asarray(clean))
    aggressive = suppress_text_overlays(clean, aggressive=True)
    np.testing.assert_array_equal(aggressive, np.asarray(clean))


def test_aggressive_overlay_suppression_catches_faint_handle_and_skips_clean_scenes():
    dunes = Image.new("RGB", (384, 384), (64, 196, 210))
    pixels = np.asarray(dunes).copy()
    yy, xx = np.mgrid[0:384, 0:384]
    sand = yy > 180 + 20 * np.sin(xx / 40.0)
    pixels[sand] = (214, 176, 92)
    base = Image.fromarray(pixels)
    faint = _overlay_text(base, "@art_of_desert", (200, 200, 200), (18, 342), 20, 160)
    assert int(detect_text_overlay_mask(faint).max()) == 0
    assert int(detect_text_overlay_mask(faint, aggressive=True).max()) == 255
    cleaned = suppress_text_overlays(faint, aggressive=True)
    assert not np.array_equal(cleaned, np.asarray(faint))
    assert int(detect_text_overlay_mask(_crescent_row(), aggressive=True).max()) == 0
    assert int(detect_text_overlay_mask(_abstract_scene(), aggressive=True).max()) == 0


def test_default_vectorize_does_not_inpaint_overlays(monkeypatch):
    calls = {"count": 0}
    real_suppress = suppress_text_overlays

    def _spy(image):
        calls["count"] += 1
        return real_suppress(image)

    monkeypatch.setattr("picgen.vectorize.to_svg.suppress_text_overlays", _spy)
    marked = _overlay_text(_photo_like(), "freepik", (255, 255, 255), (90, 340), 32)
    svg = image_to_svg(marked)
    _assert_legal_svg(svg)
    assert calls["count"] == 0


def test_opt_in_overlay_suppression_removes_watermarks():
    base = _photo_like()
    clean_svg = image_to_svg(base, suppress_overlays=True)
    _assert_legal_svg(clean_svg)
    clean_png = svg_to_png(clean_svg)
    box = (80, 335, 230, 380)

    for fill in ((255, 255, 255), (18, 18, 18), (190, 190, 190)):
        marked = _overlay_text(base, "freepik", fill, (90, 340), 32)
        svg = image_to_svg(marked, suppress_overlays=True)
        _assert_legal_svg(svg)
        rendered = svg_to_png(svg)
        marked_mse = _region_mse(rendered, marked, box)
        clean_mse = _region_mse(rendered, clean_png, box)
        assert clean_mse < marked_mse
        assert clean_mse < 900.0


def test_opt_in_handle_www_and_digit_overlays_are_removed():
    base = _abstract_scene()
    cases = (
        ("@the_noodle_man", (250, 250, 250), (18, 348), 22, (10, 340, 300, 382)),
        ("www.stock.com", (20, 20, 20), (70, 168), 28, (60, 160, 280, 210)),
        ("2", (255, 255, 255), (176, 28), 48, (168, 20, 220, 90)),
        ("20", (12, 12, 12), (24, 18), 40, (16, 12, 90, 70)),
    )
    for text, fill, xy, size, box in cases:
        marked = _overlay_text(base, text, fill, xy, size)
        svg = image_to_svg(marked, suppress_overlays=True)
        _assert_legal_svg(svg)
        rendered = svg_to_png(svg)
        clean_png = svg_to_png(image_to_svg(base, suppress_overlays=True))
        assert _region_mse(rendered, clean_png, box) < _region_mse(rendered, marked, box)


def test_repeated_abstract_motifs_are_preserved():
    crescents = _crescent_row()
    svg = image_to_svg(crescents)
    _assert_legal_svg(svg)
    rendered = svg_to_png(svg)
    # Azure crescent bodies should remain chromatic, not be inpainted away.
    sample = np.asarray(rendered)[90:110, 48:70]
    assert float(sample[:, :, 2].mean()) > float(sample[:, :, 0].mean()) + 20.0


def test_lagoon_keeps_large_water_region():
    svg = image_to_svg(_lagoon())
    _assert_legal_svg(svg)
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    water = rendered[250:360, 40:340]
    sky = rendered[20:120, 40:340]
    water_green = float(water[:, :, 1].mean() - water[:, :, 0].mean())
    sky_green = float(sky[:, :, 1].mean() - sky[:, :, 0].mean())
    assert water_green > sky_green + 15.0
    assert float(water[:, :, 1].mean()) > 80.0
    assert svg.count("<path") < 80


def test_complex_scene_keeps_distinct_subject_colors():
    rng = np.random.default_rng(11)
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
    svg = image_to_svg(image)
    _assert_legal_svg(svg)
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    # Green and purple subject colors should not collapse into a single blue.
    greenish = np.mean((rendered[:, :, 1] > rendered[:, :, 0] + 20) & (rendered[:, :, 1] > rendered[:, :, 2] + 10))
    assert greenish > 0.01


def test_lagoon_keeps_water_and_sky_separation():
    svg = image_to_svg(_lagoon())
    _assert_legal_svg(svg)
    rendered = np.asarray(svg_to_png(svg), dtype=np.float32)
    water = rendered[250:360, 40:340]
    sky = rendered[20:120, 40:340]
    water_green = float(water[:, :, 1].mean() - water[:, :, 0].mean())
    sky_green = float(sky[:, :, 1].mean() - sky[:, :, 0].mean())
    assert water_green > sky_green + 15.0
    assert float(water[:, :, 1].mean()) > 80.0


def test_opt_in_isolated_at_sign_is_removed():
    base = _abstract_scene()
    marked = _overlay_text(base, "@", (18, 18, 18), (36, 28), 40)
    assert int(detect_text_overlay_mask(marked).max()) == 255
    svg = image_to_svg(marked, suppress_overlays=True)
    _assert_legal_svg(svg)
    rendered = svg_to_png(svg)
    clean_png = svg_to_png(image_to_svg(base, suppress_overlays=True))
    box = (28, 20, 90, 84)
    assert _region_mse(rendered, clean_png, box) < _region_mse(rendered, marked, box)


def test_portrait_eyes_are_not_inpainted():
    face = Image.new("RGB", (384, 384), (210, 170, 140))
    draw = ImageDraw.Draw(face)
    draw.ellipse((90, 80, 294, 320), fill=(224, 186, 156))
    draw.ellipse((130, 150, 168, 188), fill=(30, 24, 22))
    draw.ellipse((216, 150, 254, 188), fill=(30, 24, 22))
    assert int(detect_text_overlay_mask(face).max()) == 0
    rendered = np.asarray(svg_to_png(image_to_svg(face)), dtype=np.int16)
    assert float(rendered[160:180, 140:160].mean()) < 60.0
    assert float(rendered[160:180, 226:246].mean()) < 60.0


def test_compact_star_highlights_survive_vectorize():
    image = Image.new("RGB", (384, 384), (8, 12, 28))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 210), (90, 150), (170, 200), (250, 120), (384, 190), (384, 384), (0, 384)], fill=(210, 214, 220))
    pixels = np.asarray(image).copy()
    rng = np.random.default_rng(2)
    coords = []
    for _ in range(24):
        x = int(rng.integers(12, 360))
        y = int(rng.integers(12, 130))
        pixels[y : y + 2, x : x + 2] = (240, 240, 230)
        coords.append((x, y))
    svg = image_to_svg(Image.fromarray(pixels))
    _assert_legal_svg(svg)
    rendered = np.asarray(svg_to_png(svg), dtype=np.int16)
    kept = 0
    for x, y in coords:
        patch = rendered[max(0, y - 2) : y + 5, max(0, x - 2) : x + 5]
        if patch.size and int(patch.min(axis=2).max()) > 180:
            kept += 1
    assert kept >= 12


def test_watermark_cleanup_stays_deterministic_and_under_budget():
    marked = _overlay_text(_photo_like(), "freepik", (255, 255, 255), (110, 170), 40, 180)
    first = image_to_svg(marked)
    second = image_to_svg(marked)
    assert first == second
    _assert_legal_svg(first)
