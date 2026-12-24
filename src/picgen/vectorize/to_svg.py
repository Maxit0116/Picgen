"""Turn quantized polygons into a compact, budgeted SVG document."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.contour import Polygon, extract_polygons
from picgen.vectorize.quantize import RGB, ImageLike, quantize_image

_DEFAULT_CANVAS = 384
_HARD_MAX_BYTES = 10000
_DEFAULT_MAX_BYTES = 10000
_TARGET_BYTES = 9700
_TARGET_LOW_BYTES = 9400
_TARGET_HIGH_BYTES = 9800
_EPSILON_FINE = 0.0024
_EPSILON_COARSE = 0.032
_SEARCH_STEPS = 5
_MAX_SEARCH_COLORS = 16
_PATH_TOKEN_RE = re.compile(
    r"([MmZzLlHhVvCcSsQqTtAa])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)
_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")


def rgb_to_hex(color: RGB) -> str:
    r, g, b = (int(color[0]), int(color[1]), int(color[2]))
    if r % 17 == 0 and g % 17 == 0 and b % 17 == 0:
        return f"#{r // 17:x}{g // 17:x}{b // 17:x}"
    return f"#{r:02x}{g:02x}{b:02x}"


def compact_hex_color(value: str) -> str:
    """Shorten ``#rrggbb`` to ``#rgb`` when the compact form is exact."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    match = _COLOR_RE.fullmatch(text)
    if match is None:
        return text
    digits = match.group(1).lower()
    if len(digits) == 3:
        return f"#{digits}"
    if digits[0] == digits[1] and digits[2] == digits[3] and digits[4] == digits[5]:
        return f"#{digits[0]}{digits[2]}{digits[4]}"
    return f"#{digits}"


def _fmt_number(value: float) -> str:
    number = float(value)
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    text = f"{number:.3f}".rstrip("0").rstrip(".")
    if text in {"-0", "-0.0"}:
        return "0"
    return text


def _append_number(parts: list[str], value: float, *, leading: bool) -> None:
    text = _fmt_number(value)
    if leading or text.startswith("-"):
        parts.append(text)
        return
    parts.append(" " + text)


def _encode_ring(points: Sequence[tuple[int, int]]) -> str:
    cleaned: list[tuple[int, int]] = []
    for point in points:
        xy = (int(point[0]), int(point[1]))
        if not cleaned or cleaned[-1] != xy:
            cleaned.append(xy)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) < 3:
        return ""

    x0, y0 = cleaned[0]
    parts = ["M"]
    _append_number(parts, x0, leading=True)
    _append_number(parts, y0, leading=False)
    prev_x, prev_y = x0, y0
    last_cmd = ""
    for x, y in cleaned[1:]:
        dx, dy = x - prev_x, y - prev_y
        if dx == 0 and dy == 0:
            continue
        if dy == 0:
            cmd, args = "h", (dx,)
        elif dx == 0:
            cmd, args = "v", (dy,)
        else:
            cmd, args = "l", (dx, dy)
        omit = cmd == last_cmd
        if not omit:
            parts.append(cmd)
        for index, arg in enumerate(args):
            _append_number(parts, arg, leading=(not omit and index == 0))
        last_cmd = cmd
        prev_x, prev_y = x, y
    parts.append("z")
    return "".join(parts)


def compact_path_d(path_d: str) -> str:
    """Rewrite a path ``d`` attribute with tighter separators and commands."""
    if not isinstance(path_d, str) or not path_d.strip():
        return ""

    tokens: list[str] = []
    for command, number in _PATH_TOKEN_RE.findall(path_d):
        tokens.append(command or number)
    if not tokens:
        return path_d.strip()

    parts: list[str] = []
    index = 0
    last_cmd = ""
    arity = {
        "M": 2,
        "L": 2,
        "T": 2,
        "H": 1,
        "V": 1,
        "C": 6,
        "S": 4,
        "Q": 4,
        "A": 7,
        "Z": 0,
    }

    while index < len(tokens):
        token = tokens[index]
        if token.isalpha():
            cmd = token
            index += 1
        elif last_cmd:
            cmd = "L" if last_cmd == "M" else "l" if last_cmd == "m" else last_cmd
        else:
            return path_d.strip()

        upper = cmd.upper()
        if upper == "Z":
            parts.append("z" if cmd.islower() else "Z")
            last_cmd = cmd
            continue

        count = arity.get(upper)
        if count is None:
            return path_d.strip()

        first_group = True
        while index < len(tokens) and not tokens[index].isalpha():
            values: list[float] = []
            for _ in range(count):
                if index >= len(tokens) or tokens[index].isalpha():
                    return path_d.strip()
                values.append(float(tokens[index]))
                index += 1
            emit_cmd = cmd if first_group or cmd in {"M", "m"} else ""
            if first_group and last_cmd == cmd and cmd not in {"M", "m"}:
                emit_cmd = ""
            if emit_cmd:
                parts.append(emit_cmd)
            for arg_index, value in enumerate(values):
                _append_number(
                    parts,
                    value,
                    leading=bool(emit_cmd) and arg_index == 0,
                )
            first_group = False
            last_cmd = cmd
            if cmd == "M":
                cmd = "L"
                last_cmd = "M"
            elif cmd == "m":
                cmd = "l"
                last_cmd = "m"
        if first_group:
            return path_d.strip()

    compacted = "".join(parts)
    return compacted or path_d.strip()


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


def _polygon_path_data(polygon: Polygon) -> str:
    rings = (polygon.points, *polygon.holes)
    return "".join(_encode_ring(ring) for ring in rings if len(ring) >= 3)


def _elements_from_polygons(polygons: Sequence[Polygon]) -> list[str]:
    """Merge consecutive same-fill paths so repeated paint attributes disappear."""
    elements: list[str] = []
    current_fill = ""
    current_rule = ""
    current_paths: list[str] = []

    def flush() -> None:
        if not current_paths:
            return
        d = "".join(current_paths)
        if current_rule:
            elements.append(f'<path d="{d}" fill="{current_fill}" fill-rule="{current_rule}"/>')
        else:
            elements.append(f'<path d="{d}" fill="{current_fill}"/>')

    for polygon in polygons:
        path_d = _polygon_path_data(polygon)
        if not path_d:
            continue
        fill = rgb_to_hex(polygon.color)
        rule = "evenodd" if polygon.holes else ""
        if current_paths and fill == current_fill and rule == current_rule:
            current_paths.append(path_d)
            continue
        flush()
        current_fill = fill
        current_rule = rule
        current_paths = [path_d]
    flush()
    return elements


def _hard_budget(max_bytes: int) -> int:
    return max(1, min(int(max_bytes), _HARD_MAX_BYTES))


def _budget_window(
    max_bytes: int,
    target_bytes: int | None = None,
) -> tuple[int, int, int]:
    hard = _hard_budget(max_bytes)
    if target_bytes is None:
        if hard >= _TARGET_HIGH_BYTES:
            return hard, _TARGET_LOW_BYTES, _TARGET_BYTES
        target = max(1, min(hard, int(round(hard * 0.97))))
        low = max(1, min(target, int(round(hard * 0.94))))
        return hard, low, target
    target = max(1, min(int(target_bytes), hard))
    low = max(1, min(target, int(round(target * 0.97))))
    return hard, low, target


def _svg_size(svg: str) -> int:
    return len(svg.encode("utf-8"))


def _is_better_candidate(
    size: int,
    best_size: int | None,
    *,
    low: int,
    target: int,
    hard: int,
) -> bool:
    if size > hard:
        return False
    if best_size is None:
        return True
    size_in_window = low <= size <= hard
    best_in_window = low <= best_size <= hard
    if size_in_window != best_in_window:
        return size_in_window
    if not size_in_window:
        return size > best_size
    size_delta = abs(size - target)
    best_delta = abs(best_size - target)
    if size_delta != best_delta:
        return size_delta < best_delta
    return size > best_size


def _path_element(path_d: str, fill: str, rule: str) -> str:
    if rule:
        return f'<path d="{path_d}" fill="{fill}" fill-rule="{rule}"/>'
    return f'<path d="{path_d}" fill="{fill}"/>'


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
    budget = _hard_budget(max_bytes)
    bg = background_color(labels, palette) if palette else (244, 239, 230)

    ranked = sorted(polygons, key=lambda poly: shape_score(poly, canvas_size), reverse=True)
    selected: list[Polygon] = []
    groups: list[tuple[str, str, list[str]]] = []
    used = _svg_size(_svg_document(canvas_size, bg, []))
    constraints = SVGConstraints()

    def _render() -> str:
        elements = [
            _path_element("".join(paths), fill, rule) for fill, rule, paths in groups
        ]
        return _svg_document(canvas_size, bg, elements)

    for polygon in ranked:
        if _is_full_canvas_background(polygon, bg, canvas_size):
            continue
        path_d = _polygon_path_data(polygon)
        if not path_d:
            continue
        fill = rgb_to_hex(polygon.color)
        rule = "evenodd" if polygon.holes else ""
        if groups and groups[-1][0] == fill and groups[-1][1] == rule:
            cost = len(path_d.encode("utf-8"))
            if used + cost > budget:
                continue
            groups[-1][2].append(path_d)
            used += cost
        else:
            element = _path_element(path_d, fill, rule)
            cost = len(element.encode("utf-8"))
            if used + cost > budget:
                continue
            groups.append((fill, rule, [path_d]))
            used += cost
        selected.append(polygon)

    svg = _render()
    if constraints.is_valid(svg) and _svg_size(svg) <= budget:
        return svg

    while selected:
        selected.pop()
        svg = _svg_document(canvas_size, bg, _elements_from_polygons(selected))
        if constraints.is_valid(svg) and _svg_size(svg) <= budget:
            return svg
    return _svg_document(canvas_size, bg, [])


def _color_search_order(n_colors: int) -> list[int]:
    base = max(1, int(n_colors))
    order = [base]
    richer = min(_MAX_SEARCH_COLORS, base + 4)
    if richer not in order:
        order.append(richer)
    if base > 2:
        poorer = max(2, base - 2)
        if poorer not in order:
            order.append(poorer)
    mid = min(_MAX_SEARCH_COLORS, base + 2)
    if mid not in order:
        order.append(mid)
    return order


def _search_svg_for_palette(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    budget: int,
    canvas_size: int,
    low: int,
    target: int,
) -> tuple[str, int]:
    pack_budget = min(budget, _TARGET_HIGH_BYTES) if budget >= _TARGET_HIGH_BYTES else budget
    best_svg = polygons_to_svg(
        extract_polygons(labels, palette, epsilon_ratio=_EPSILON_COARSE),
        labels,
        palette,
        max_bytes=pack_budget,
        canvas_size=canvas_size,
    )
    best_size = _svg_size(best_svg)

    fine_polygons = extract_polygons(labels, palette, epsilon_ratio=_EPSILON_FINE)
    fine_svg = polygons_to_svg(
        fine_polygons,
        labels,
        palette,
        max_bytes=pack_budget,
        canvas_size=canvas_size,
    )
    fine_size = _svg_size(fine_svg)
    if _is_better_candidate(fine_size, best_size, low=low, target=target, hard=budget):
        best_svg, best_size = fine_svg, fine_size
    if low <= best_size <= budget and abs(best_size - target) <= 120:
        return best_svg, best_size

    lo = _EPSILON_FINE
    hi = _EPSILON_COARSE
    for _ in range(_SEARCH_STEPS):
        mid = (lo + hi) / 2.0
        polygons = extract_polygons(labels, palette, epsilon_ratio=mid)
        svg = polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=pack_budget,
            canvas_size=canvas_size,
        )
        size = _svg_size(svg)
        if _is_better_candidate(size, best_size, low=low, target=target, hard=budget):
            best_svg, best_size = svg, size
        if size > pack_budget or size > target:
            lo = mid
        elif size < low:
            hi = mid
        else:
            hi = mid
        if low <= best_size <= budget and abs(best_size - target) <= 80:
            break

    if best_size < low:
        dense = extract_polygons(
            labels,
            palette,
            min_area=max(8.0, float(labels.size) * 0.00028),
            epsilon_ratio=_EPSILON_FINE,
        )
        dense_svg = polygons_to_svg(
            dense,
            labels,
            palette,
            max_bytes=pack_budget,
            canvas_size=canvas_size,
        )
        dense_size = _svg_size(dense_svg)
        if _is_better_candidate(dense_size, best_size, low=low, target=target, hard=budget):
            best_svg, best_size = dense_svg, dense_size

    return best_svg, best_size


def image_to_svg(
    image: ImageLike,
    n_colors: int = 6,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
    *,
    target_bytes: int | None = None,
) -> str:
    """Convert a raster image into a constraint-valid SVG string."""
    budget, low, target = _budget_window(max_bytes, target_bytes)
    best_svg: str | None = None
    best_size: int | None = None

    for colors in _color_search_order(n_colors):
        labels, palette = quantize_image(image, n_colors=colors, working_size=canvas_size)
        svg, size = _search_svg_for_palette(
            labels,
            palette,
            budget=budget,
            canvas_size=canvas_size,
            low=low,
            target=target,
        )
        if _is_better_candidate(size, best_size, low=low, target=target, hard=budget):
            best_svg, best_size = svg, size
        if best_size is not None and low <= best_size <= budget:
            break

    if best_svg is None:
        labels, palette = quantize_image(image, n_colors=n_colors, working_size=canvas_size)
        polygons = extract_polygons(labels, palette)
        best_svg = polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=budget,
            canvas_size=canvas_size,
        )

    encoded = best_svg.encode("utf-8")
    if len(encoded) <= budget and SVGConstraints().is_valid(best_svg):
        return best_svg

    labels, palette = quantize_image(image, n_colors=max(1, n_colors), working_size=canvas_size)
    fallback = polygons_to_svg(
        extract_polygons(labels, palette, epsilon_ratio=_EPSILON_COARSE),
        labels,
        palette,
        max_bytes=budget,
        canvas_size=canvas_size,
    )
    if len(fallback.encode("utf-8")) <= budget:
        return fallback
    return polygons_to_svg([], labels, palette, max_bytes=budget, canvas_size=canvas_size)
