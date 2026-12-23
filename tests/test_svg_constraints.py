from pathlib import Path

import pytest

from picgen.svg.constraints import SVGConstraints, ValidationError
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.render import svg_to_png
from picgen.svg.sanitize import ensure_valid_svg, sanitize_svg

VALID_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect x="8" y="8" width="112" height="112" fill="#f2c14e"/>
  <circle cx="64" cy="64" r="28" fill="#2f5d50"/>
</svg>
""".strip()


def test_default_svg_is_valid():
    SVGConstraints().validate_svg(DEFAULT_SVG)


def test_valid_svg_passes():
    SVGConstraints().validate_svg(VALID_SVG)


def test_empty_svg_fails():
    with pytest.raises(ValidationError):
        SVGConstraints().validate_svg("   ")


def test_oversize_svg_fails():
    huge = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#000"/>' * 400)
        + "</svg>"
    )
    assert len(huge.encode("utf-8")) > 10000
    with pytest.raises(ValidationError, match="size"):
        SVGConstraints().validate_svg(huge)


def test_text_element_fails():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
        '<text x="4" y="20">hello</text></svg>'
    )
    with pytest.raises(ValidationError, match="text"):
        SVGConstraints().validate_svg(svg)


def test_image_element_fails():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
        '<image href="#x" width="10" height="10"/></svg>'
    )
    with pytest.raises(ValidationError, match="image"):
        SVGConstraints().validate_svg(svg)


def test_external_href_fails():
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
      <defs>
        <linearGradient id="g" href="https://example.com/g"/>
      </defs>
    </svg>
    """
    with pytest.raises(ValidationError, match="href"):
        SVGConstraints().validate_svg(svg)


def test_embedded_data_fails():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
        '<rect x="0" y="0" width="10" height="10" fill="data:image/png;base64,aaaa"/>'
        "</svg>"
    )
    with pytest.raises(ValidationError):
        SVGConstraints().validate_svg(svg)


def test_style_element_fails():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'
        "<style>rect{fill:red}</style>"
        '<rect x="0" y="0" width="10" height="10"/>'
        "</svg>"
    )
    with pytest.raises(ValidationError, match="style"):
        SVGConstraints().validate_svg(svg)


def test_sanitize_removes_text_and_keeps_shapes():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
        '<rect x="0" y="0" width="64" height="64" fill="#fff"/>'
        '<text x="4" y="20">hello</text>'
        "</svg>"
    )
    cleaned = sanitize_svg(svg)
    SVGConstraints().validate_svg(cleaned)
    assert "<text" not in cleaned
    assert "<rect" in cleaned


def test_ensure_valid_falls_back_for_garbage():
    assert ensure_valid_svg("not svg at all") == DEFAULT_SVG


def test_render_png_size(tmp_path: Path):
    out = tmp_path / "preview.png"
    image = svg_to_png(VALID_SVG, output_path=out, width=384, height=384)
    assert image.size == (384, 384)
    assert out.exists()
    assert out.stat().st_size > 0
