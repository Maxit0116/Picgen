"""Turn quantized polygons into a compact, budgeted SVG document."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.contour import Polygon, extract_polygons
from picgen.vectorize.quantize import RGB, ImageLike, quantize_image

_DEFAULT_CANVAS = 384
_DEFAULT_MAX_BYTES = 9500


def rgb_to_hex(color: RGB) -> str:
    r, g, b = color
    return f"#{r:02x}{g:02x}{b:02x}"


def _fmt_delta(dx: int, dy: int) -> str:
    if dy < 0:
        return f"{dx}{dy}"
    return f"{dx} {dy}"


def _encode_ring(points: Sequence[tuple[int, int]]) -> str:
    x0, y0 = points[0]
    parts = [f"M{x0} {y0}"]
    prev_x, prev_y = x0, y0
    for x, y in points[1:]:
        dx, dy = x - prev_x, y - prev_y
        if dx == 0 and dy == 0:
            continue
        parts.append("l" + _fmt_delta(dx, dy))
        prev_x, prev_y = x, y
    parts.append("z")
    return "".join(parts)


def polygon_to_element(polygon: Polygon) -> str:
    rings = (polygon.points, *polygon.holes)
    d = "".join(_encode_ring(ring) for ring in rings if len(ring) >= 3)
    fill = rgb_to_hex(polygon.color)
    if polygon.holes:
        return f'<path d="{d}" fill="{fill}" fill-rule="evenodd"/>'
    return f'<path d="{d}" fill="{fill}"/>'


def background_color(labels: np.ndarray, palette: Sequence[RGB]) -> RGB:
    """Pick a background from border majority, then overall dominant color."""
    height, width = labels.shape
    border = np.concatenate(
        [labels[0, :], labels[-1, :], labels[1:-1, 0], labels[1:-1, -1]],
    )
    counts = np.bincount(border.ravel(), minlength=len(palette))
    if counts.size == 0 or int(counts.max()) == 0:
        counts = np.bincount(labels.ravel(), minlength=len(palette))
    index = int(np.argmax(counts))
    return palette[index]


def shape_score(polygon: Polygon, canvas_size: int) -> float:
    canvas_area = float(canvas_size * canvas_size)
    area_norm = max(0.0, polygon.area) / canvas_area
    cx = cy = canvas_size / 2.0
    dist = math.hypot(polygon.centroid[0] - cx, polygon.centroid[1] - cy)
    max_dist = math.hypot(cx, cy) or 1.0
    centrality = 1.0 - min(1.0, dist / max_dist)
    vertex_count = len(polygon.points) + sum(len(hole) for hole in polygon.holes)
    simplicity = 1.0 / math.sqrt(max(3, vertex_count))
    return area_norm * (0.40 + 0.60 * centrality) * (0.35 + 0.65 * simplicity)


def _is_full_canvas_background(polygon: Polygon, bg: RGB, canvas_size: int) -> bool:
    if polygon.color != bg:
        return False
    xs = [p[0] for p in polygon.points]
    ys = [p[1] for p in polygon.points]
    covers_canvas = (
        min(xs) <= 2
        and min(ys) <= 2
        and max(xs) >= canvas_size - 3
        and max(ys) >= canvas_size - 3
    )
    return covers_canvas


def _svg_document(canvas_size: int, bg: RGB, elements: Sequence[str]) -> str:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_size}" '
        f'height="{canvas_size}" viewBox="0 0 {canvas_size} {canvas_size}">'
    )
    background = (
        f'<rect x="0" y="0" width="{canvas_size}" height="{canvas_size}" '
        f'fill="{rgb_to_hex(bg)}"/>'
    )
    return header + background + "".join(elements) + "</svg>"


def polygons_to_svg(
    polygons: Sequence[Polygon],
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
) -> str:
    """Assemble a compact SVG, adding scored shapes until the byte budget is full."""
    if canvas_size <= 0:
        raise ValueError("canvas_size must be positive")
    budget = max(1, min(int(max_bytes), 10000))
    bg = background_color(labels, palette) if palette else (244, 239, 230)

    ranked = sorted(polygons, key=lambda poly: shape_score(poly, canvas_size), reverse=True)
    selected: list[str] = []
    footer_len = len("</svg>".encode("utf-8"))
    used = len(_svg_document(canvas_size, bg, []).encode("utf-8"))

    for polygon in ranked:
        if _is_full_canvas_background(polygon, bg, canvas_size):
            continue
        element = polygon_to_element(polygon)
        cost = len(element.encode("utf-8"))
        if used + cost > budget:
            continue
        selected.append(element)
        used += cost
        if used + footer_len > budget:
            break

    svg = _svg_document(canvas_size, bg, selected)
    constraints = SVGConstraints()
    if constraints.is_valid(svg) and len(svg.encode("utf-8")) <= budget:
        return svg

    # Drop lowest-priority shapes until the document is legal.
    while selected:
        selected.pop()
        svg = _svg_document(canvas_size, bg, selected)
        if constraints.is_valid(svg) and len(svg.encode("utf-8")) <= budget:
            return svg
    return _svg_document(canvas_size, bg, [])


def image_to_svg(
    image: ImageLike,
    n_colors: int = 6,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
) -> str:
    """Convert a raster image into a constraint-valid SVG string."""
    labels, palette = quantize_image(image, n_colors=n_colors, working_size=canvas_size)
    polygons = extract_polygons(labels, palette)
    return polygons_to_svg(
        polygons,
        labels,
        palette,
        max_bytes=max_bytes,
        canvas_size=canvas_size,
    )
