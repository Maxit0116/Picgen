"""Render SVG strings to PNG bytes or files."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cairosvg
from PIL import Image

from picgen.svg.sanitize import ensure_valid_svg


def svg_to_png_bytes(
    svg_code: str,
    width: int = 384,
    height: int = 384,
    validate: bool = True,
) -> bytes:
    payload = ensure_valid_svg(svg_code) if validate else svg_code
    return cairosvg.svg2png(
        bytestring=payload.encode("utf-8"),
        output_width=width,
        output_height=height,
    )


def svg_to_png(
    svg_code: str,
    output_path: str | Path | None = None,
    width: int = 384,
    height: int = 384,
    validate: bool = True,
) -> Image.Image:
    png_bytes = svg_to_png_bytes(svg_code, width=width, height=height, validate=validate)
    with Image.open(BytesIO(png_bytes)) as opened:
        opened.load()
        image = opened.convert("RGB")
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
    return image
