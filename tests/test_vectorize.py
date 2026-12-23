import numpy as np
from PIL import Image, ImageDraw

from picgen.svg.constraints import SVGConstraints
from picgen.vectorize import image_to_svg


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


def test_noisy_complex_image_stays_under_byte_budget():
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    svg = image_to_svg(noisy)
    encoded = svg.encode("utf-8")
    assert len(encoded) <= 10000
    SVGConstraints().validate_svg(svg)
    assert "<text" not in svg.lower()
    assert "<image" not in svg.lower()


def test_background_rect_exists():
    svg = image_to_svg(_synthetic_shapes())
    SVGConstraints().validate_svg(svg)
    assert '<rect x="0" y="0" width="384" height="384"' in svg
