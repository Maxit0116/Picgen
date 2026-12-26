"""Turn quantized polygons into a compact, budgeted SVG document."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from picgen.svg.constraints import SVGConstraints
from picgen.vectorize.artifacts import (
    estimate_text_artifact_risk,
    is_dark_color,
    suppress_text_overlays,
)
from picgen.vectorize.contour import Polygon, extract_polygons
from picgen.vectorize.quantize import RGB, ImageLike, quantize_image

_DEFAULT_CANVAS = 384
_HARD_MAX_BYTES = 10000
_DEFAULT_MAX_BYTES = 10000
_TARGET_BYTES = 9000
_TARGET_LOW_BYTES = 8500
_TARGET_HIGH_BYTES = 9800
_EPSILON_DEFAULT = 0.008
_EPSILON_FINE = 0.0056
_EPSILON_MID = 0.011
_EPSILON_COARSE = 0.028
_MAX_SEARCH_COLORS = 10
_MODEST_REFINE_COLORS = 8
_MICRO_FRAGMENT_AREA = 56.0
_COMPACT_MIN_AREA = 80.0
_COMPACT_FRAGMENT_AREA = 96.0
_COMPACT_EPSILON = 0.011
_PRIMARY_COLOR_DISTANCE = 12.0
_PRIMARY_FILL_DISTANCE = 18.0
_PRIMARY_COLOR_FRACTION = 0.02
_STRUCTURAL_AREA_RATIO = 0.0048
_SQUIGGLE_AREA_RATIO = 0.012
_FIDELITY_SIMILAR = 0.018
_STROKE_ATTR_RE = re.compile(
    r'\s+stroke(?:-width|-linecap|-linejoin|-miterlimit|-dasharray|-dashoffset|-opacity)?="[^"]*"',
    re.IGNORECASE,
)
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


def strip_stroke_attributes(svg: str) -> str:
    """Drop stroke attributes so polygons stay fill-only clean vector shapes."""
    if not isinstance(svg, str) or "stroke" not in svg.lower():
        return svg
    return _STROKE_ATTR_RE.sub("", svg)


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
        target = max(1, min(hard, int(round(hard * 0.82))))
        low = max(1, min(target, int(round(hard * 0.70))))
        return hard, low, target
    target = max(1, min(int(target_bytes), hard))
    low = max(1, min(target, int(round(target * 0.85))))
    return hard, low, target


def _soft_pack_limit(budget: int) -> int:
    if budget >= _TARGET_HIGH_BYTES:
        return min(budget, _TARGET_HIGH_BYTES)
    return budget


def _svg_size(svg: str) -> int:
    return len(svg.encode("utf-8"))


def _size_window_score(size: int, *, low: int, target: int, high: int, hard: int) -> float:
    if size > hard:
        return -1.0
    if low <= size <= high:
        return 1.0 - min(1.0, abs(size - target) / max(1.0, float(high - low)))
    if size < low:
        return 0.35 * (size / max(1.0, float(low)))
    overflow = size - high
    span = max(1.0, float(hard - high))
    return max(0.0, 0.55 - 0.55 * (overflow / span))


def _path_element(path_d: str, fill: str, rule: str) -> str:
    if rule:
        return f'<path d="{path_d}" fill="{fill}" fill-rule="{rule}"/>'
    return f'<path d="{path_d}" fill="{fill}"/>'


def _polygon_bbox(polygon: Polygon) -> tuple[int, int, int, int]:
    xs = [point[0] for point in polygon.points]
    ys = [point[1] for point in polygon.points]
    return min(xs), min(ys), max(xs), max(ys)


def is_dark_squiggle_polygon(polygon: Polygon, canvas_size: int) -> bool:
    """Return True for small dark thin fragments that resemble signatures."""
    if not polygon.points or not is_dark_color(polygon.color):
        return False
    canvas_area = float(max(1, canvas_size * canvas_size))
    if polygon.area >= canvas_area * 0.035:
        return False
    x0, y0, x1, y1 = _polygon_bbox(polygon)
    width = max(1, x1 - x0 + 1)
    height = max(1, y1 - y0 + 1)
    short_side = min(width, height)
    long_side = max(width, height)
    solidity = polygon.area / float(width * height)
    thin = short_side <= 12 and long_side >= 18
    elongated = long_side / float(short_side) >= 3.2
    sparse = solidity < 0.34
    small = polygon.area < canvas_area * _SQUIGGLE_AREA_RATIO
    band = thin and long_side >= 28
    return bool(band or (small and (thin or elongated or sparse)))


def _is_structural_polygon(polygon: Polygon, canvas_size: int) -> bool:
    canvas_area = float(max(1, canvas_size * canvas_size))
    if is_dark_squiggle_polygon(polygon, canvas_size):
        return False
    if polygon.area >= canvas_area * _STRUCTURAL_AREA_RATIO:
        return True
    x0, y0, x1, y1 = _polygon_bbox(polygon)
    width = max(1, x1 - x0 + 1)
    height = max(1, y1 - y0 + 1)
    compact = polygon.area / float(width * height) >= 0.48
    return compact and polygon.area >= canvas_area * 0.0032 and min(width, height) >= 14


def _is_compact_highlight_polygon(polygon: Polygon) -> bool:
    if _luminance_rgb(polygon.color) < 180.0 or polygon.area < 8.0:
        return False
    x0, y0, x1, y1 = _polygon_bbox(polygon)
    width = max(1, x1 - x0 + 1)
    height = max(1, y1 - y0 + 1)
    if width < 3 or height < 3:
        return False
    return (polygon.area / float(width * height)) >= 0.45


def _luminance_rgb(color: RGB) -> float:
    r, g, b = (int(color[0]), int(color[1]), int(color[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _keep_polygon_for_svg(
    polygon: Polygon,
    canvas_size: int,
    *,
    compact_masses: bool = False,
) -> bool:
    """Drop micro-fragments that median/JPEG preprocessing would smear away."""
    if _is_compact_highlight_polygon(polygon):
        return True
    floor = _COMPACT_FRAGMENT_AREA if compact_masses else _MICRO_FRAGMENT_AREA
    if polygon.area >= floor:
        return True
    return _is_structural_polygon(polygon, canvas_size)


def _labels_to_rgb(labels: np.ndarray, palette: Sequence[RGB]) -> np.ndarray:
    lut = np.zeros((max(1, len(palette)), 3), dtype=np.uint8)
    for index, color in enumerate(palette):
        lut[index] = color
    safe = np.clip(labels, 0, max(0, len(palette) - 1))
    return lut[safe]


def _paint_polygons(
    polygons: Sequence[Polygon],
    bg: RGB,
    canvas_size: int,
) -> np.ndarray:
    import cv2

    canvas = np.empty((canvas_size, canvas_size, 3), dtype=np.uint8)
    canvas[:, :] = bg
    for polygon in polygons:
        if len(polygon.points) < 3:
            continue
        mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        outer = np.asarray(polygon.points, dtype=np.int32)
        cv2.fillPoly(mask, [outer], 1)
        for hole in polygon.holes:
            if len(hole) >= 3:
                cv2.fillPoly(mask, [np.asarray(hole, dtype=np.int32)], 0)
        canvas[mask.astype(bool)] = polygon.color
    return canvas


def _as_canvas_rgb(image: ImageLike, canvas_size: int) -> np.ndarray:
    from PIL import Image

    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        rgb = np.ascontiguousarray(array[..., :3], dtype=np.uint8)
    if rgb.shape[0] == canvas_size and rgb.shape[1] == canvas_size:
        return rgb
    resized = Image.fromarray(rgb).resize(
        (canvas_size, canvas_size),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8)


def estimate_svg_fidelity(
    polygons: Sequence[Polygon],
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    canvas_size: int,
    reference: np.ndarray | None = None,
) -> float:
    """Cheap reconstruction score in ``[0.0, 1.0]``.

    When ``reference`` is omitted, fidelity is measured against the quantized
    label map. Search uses the original raster so richer palettes are not
    punished for reconstructing a harder target.
    """
    if not palette:
        return 0.0
    bg = background_color(labels, palette)
    painted = _paint_polygons(polygons, bg, canvas_size)
    target = reference if reference is not None else _labels_to_rgb(labels, palette)
    if painted.shape != target.shape:
        return 0.0
    delta = painted.astype(np.float32) - target.astype(np.float32)
    mse = float(np.mean(delta * delta))
    # Use a tighter scale than 8-bit peak error so real reconstruction gains
    # remain visible to candidate search.
    return float(1.0 / (1.0 + mse / 400.0))


def polygons_to_svg(
    polygons: Sequence[Polygon],
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
    drop_dark_squiggles: bool = False,
    compact_masses: bool = False,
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
        return strip_stroke_attributes(_svg_document(canvas_size, bg, elements))

    for polygon in ranked:
        if _is_full_canvas_background(polygon, bg, canvas_size):
            continue
        if drop_dark_squiggles and is_dark_squiggle_polygon(polygon, canvas_size):
            continue
        if not _keep_polygon_for_svg(polygon, canvas_size, compact_masses=compact_masses):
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
        svg = strip_stroke_attributes(
            _svg_document(canvas_size, bg, _elements_from_polygons(selected))
        )
        if constraints.is_valid(svg) and _svg_size(svg) <= budget:
            return svg
    return _svg_document(canvas_size, bg, [])


def select_polygons_for_svg(
    polygons: Sequence[Polygon],
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
    drop_dark_squiggles: bool = False,
    compact_masses: bool = False,
) -> list[Polygon]:
    """Return the polygons that ``polygons_to_svg`` would keep, in paint order."""
    budget = _hard_budget(max_bytes)
    bg = background_color(labels, palette) if palette else (244, 239, 230)
    ranked = sorted(polygons, key=lambda poly: shape_score(poly, canvas_size), reverse=True)
    selected: list[Polygon] = []
    used = _svg_size(_svg_document(canvas_size, bg, []))
    last_fill = ""
    last_rule = ""
    for polygon in ranked:
        if _is_full_canvas_background(polygon, bg, canvas_size):
            continue
        if drop_dark_squiggles and is_dark_squiggle_polygon(polygon, canvas_size):
            continue
        if not _keep_polygon_for_svg(polygon, canvas_size, compact_masses=compact_masses):
            continue
        path_d = _polygon_path_data(polygon)
        if not path_d:
            continue
        fill = rgb_to_hex(polygon.color)
        rule = "evenodd" if polygon.holes else ""
        if selected and fill == last_fill and rule == last_rule:
            cost = len(path_d.encode("utf-8"))
        else:
            cost = len(_path_element(path_d, fill, rule).encode("utf-8"))
        if used + cost > budget:
            continue
        selected.append(polygon)
        used += cost
        last_fill = fill
        last_rule = rule
    return selected


def _color_search_order(n_colors: int) -> list[int]:
    """Search nearby palettes, allowing a default 6-color request to try 8-10."""
    base = max(1, int(n_colors))
    order = [base]
    expand_cap = base if base > _MAX_SEARCH_COLORS else _MAX_SEARCH_COLORS
    for extra in (2, 4, 1):
        richer = min(expand_cap, base + extra)
        if richer not in order:
            order.append(richer)
    if base > 2:
        poorer = max(2, base - 1)
        if poorer not in order:
            order.append(poorer)
    return order


def _candidate_metrics(
    svg: str,
    polygons: Sequence[Polygon],
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    canvas_size: int,
    budget: int,
    reference: np.ndarray | None = None,
) -> dict[str, float]:
    selected = select_polygons_for_svg(
        polygons,
        labels,
        palette,
        max_bytes=budget,
        canvas_size=canvas_size,
    )
    return {
        "size": float(_svg_size(svg)),
        "fidelity": estimate_svg_fidelity(
            selected,
            labels,
            palette,
            canvas_size=canvas_size,
            reference=reference,
        ),
        "risk": estimate_text_artifact_risk(svg),
    }


def _is_better_search_candidate(
    candidate: dict[str, float],
    best: dict[str, float] | None,
    *,
    low: int,
    target: int,
    hard: int,
) -> bool:
    size = int(candidate["size"])
    if size > hard:
        return False
    if best is None:
        return True
    fidelity_delta = candidate["fidelity"] - best["fidelity"]
    if abs(fidelity_delta) <= _FIDELITY_SIMILAR:
        if candidate["risk"] != best["risk"]:
            return candidate["risk"] < best["risk"]
    elif fidelity_delta > _FIDELITY_SIMILAR:
        # Keep a modest fidelity gain only when it does not buy a much noisier SVG.
        if candidate["risk"] > best["risk"] + 0.22 and fidelity_delta < 0.05:
            return False
        return True
    else:
        if best["risk"] > candidate["risk"] + 0.22 and -fidelity_delta < 0.05:
            return True
        return False

    high = min(hard, _TARGET_HIGH_BYTES) if hard >= _TARGET_HIGH_BYTES else hard
    size_score = _size_window_score(size, low=low, target=target, high=high, hard=hard)
    best_score = _size_window_score(
        int(best["size"]),
        low=low,
        target=target,
        high=high,
        hard=hard,
    )
    if size_score != best_score:
        return size_score > best_score
    return candidate["fidelity"] > best["fidelity"]


def _search_svg_for_palette(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    budget: int,
    canvas_size: int,
    low: int,
    target: int,
    reference: np.ndarray | None = None,
) -> tuple[str, dict[str, float]]:
    pack_budget = budget
    settings = (
        (_EPSILON_COARSE, None),
        (_EPSILON_MID, None),
        (_EPSILON_FINE, None),
    )
    best_svg = ""
    best_metrics: dict[str, float] | None = None

    for epsilon, min_area in settings:
        polygons = extract_polygons(
            labels,
            palette,
            min_area=min_area,
            epsilon_ratio=epsilon,
        )
        svg = polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=pack_budget,
            canvas_size=canvas_size,
        )
        metrics = _candidate_metrics(
            svg,
            polygons,
            labels,
            palette,
            canvas_size=canvas_size,
            budget=pack_budget,
            reference=reference,
        )
        if _is_better_search_candidate(
            metrics,
            best_metrics,
            low=low,
            target=target,
            hard=budget,
        ):
            best_svg, best_metrics = svg, metrics

    if best_metrics is None:
        polygons = extract_polygons(labels, palette, epsilon_ratio=_EPSILON_COARSE)
        best_svg = polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=pack_budget,
            canvas_size=canvas_size,
        )
        best_metrics = _candidate_metrics(
            best_svg,
            polygons,
            labels,
            palette,
            canvas_size=canvas_size,
            budget=pack_budget,
            reference=reference,
        )
    return best_svg, best_metrics


def _render_svg(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    budget: int,
    canvas_size: int,
    epsilon_ratio: float,
    min_area: float | None = None,
    compact_masses: bool = False,
) -> str:
    polygons = extract_polygons(
        labels,
        palette,
        min_area=min_area,
        epsilon_ratio=epsilon_ratio,
    )
    return strip_stroke_attributes(
        polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=budget,
            canvas_size=canvas_size,
            compact_masses=compact_masses,
        )
    )


def _svg_is_legal(svg: str, budget: int) -> bool:
    return bool(svg) and len(svg.encode("utf-8")) <= budget and SVGConstraints().is_valid(svg)


def _hex_to_rgb(value: str) -> RGB | None:
    match = _COLOR_RE.fullmatch(value.strip()) if isinstance(value, str) else None
    if match is None:
        return None
    digits = match.group(1)
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def _svg_fill_colors(svg: str) -> list[RGB]:
    colors: list[RGB] = []
    seen: set[RGB] = set()
    for raw in re.findall(r'fill="(#[0-9a-fA-F]{3,6})"', svg):
        rgb = _hex_to_rgb(raw)
        if rgb is None or rgb in seen:
            continue
        seen.add(rgb)
        colors.append(rgb)
    return colors


def _color_distance(left: RGB, right: RGB) -> float:
    delta = np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)
    return float(np.sqrt(np.dot(delta, delta)))


def _nearest_palette_distance(color: RGB, palette: Sequence[RGB]) -> float:
    if not palette:
        return 1e9
    return min(_color_distance(color, other) for other in palette)


def _primary_palette_colors(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    min_fraction: float = _PRIMARY_COLOR_FRACTION,
) -> list[RGB]:
    if not palette or labels.size == 0:
        return list(palette)
    counts = np.bincount(labels.ravel(), minlength=len(palette))
    floor = max(1, int(round(float(labels.size) * float(min_fraction))))
    primary = [
        palette[index]
        for index, count in enumerate(counts)
        if index < len(palette) and int(count) >= floor
    ]
    return primary or list(palette)


def _palette_preserves_primary(
    primary: Sequence[RGB],
    candidate: Sequence[RGB],
    *,
    max_distance: float = _PRIMARY_COLOR_DISTANCE,
) -> bool:
    if not primary:
        return True
    return all(_nearest_palette_distance(color, candidate) <= max_distance for color in primary)


def _svg_keeps_primary_fills(
    svg: str,
    primary: Sequence[RGB],
    *,
    max_distance: float = _PRIMARY_FILL_DISTANCE,
) -> bool:
    fills = _svg_fill_colors(svg)
    if not primary:
        return True
    if not fills:
        return False
    return all(_nearest_palette_distance(color, fills) <= max_distance for color in primary)


def _render_with_fidelity(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    budget: int,
    canvas_size: int,
    epsilon_ratio: float,
    reference: np.ndarray | None = None,
) -> tuple[str, float]:
    polygons = extract_polygons(labels, palette, epsilon_ratio=epsilon_ratio)
    svg = strip_stroke_attributes(
        polygons_to_svg(
            polygons,
            labels,
            palette,
            max_bytes=budget,
            canvas_size=canvas_size,
        )
    )
    fidelity = estimate_svg_fidelity(
        select_polygons_for_svg(
            polygons,
            labels,
            palette,
            max_bytes=budget,
            canvas_size=canvas_size,
        ),
        labels,
        palette,
        canvas_size=canvas_size,
        reference=reference,
    )
    return svg, fidelity


def image_to_svg(
    image: ImageLike,
    n_colors: int = 6,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    canvas_size: int = _DEFAULT_CANVAS,
    *,
    target_bytes: int | None = None,
    suppress_overlays: bool = False,
    epsilon_ratio: float | None = None,
    min_area: float | None = None,
    smooth: bool = False,
    compact_masses: bool = False,
) -> str:
    """Convert a raster image into a constraint-valid SVG string.

    Default vectorization follows the Round 0 single-pass geometry path and
    keeps Round 2–3 lossless SVG minification. Overlay inpainting is opt-in
    via ``suppress_overlays=True``. At most one fallback pass runs when the
    first SVG is over budget or clearly under-utilizing the byte window.

    Callers may pin ``n_colors``, ``epsilon_ratio``, ``min_area``, or
    ``smooth`` for deterministic perturbation and Stage-2 refinement
    variants. Under-budget refinement keeps the primary palette and only
    tightens geometry, so named fills such as khaki and silver stay compact.
    When the default 6-color pass still leaves the byte window unused, one
    richer 8-color pass may run if it preserves those primary fills.
    ``compact_masses=True`` is the abstract path: coarser geometry, larger
    fragment floors, and no 8-color budget fill, so triangles and crescents
    stay bold color masses instead of speckled 10 KB traces.
    """
    budget, low, _target = _budget_window(max_bytes, target_bytes)
    source: ImageLike = suppress_text_overlays(image) if suppress_overlays else image
    compact = bool(compact_masses)
    labels, palette = quantize_image(
        source,
        n_colors=n_colors,
        working_size=canvas_size,
        smooth=bool(smooth),
        compact_masses=compact,
    )
    if min_area is None and compact:
        min_area = _COMPACT_MIN_AREA
    if epsilon_ratio is None:
        first_epsilon = _COMPACT_EPSILON if compact else _EPSILON_DEFAULT
    else:
        first_epsilon = float(epsilon_ratio)
    svg = _render_svg(
        labels,
        palette,
        budget=budget,
        canvas_size=canvas_size,
        epsilon_ratio=first_epsilon,
        min_area=min_area,
        compact_masses=compact,
    )
    size = _svg_size(svg) if svg else 0
    pinned_epsilon = epsilon_ratio is not None
    pinned_palette = int(n_colors) != 6

    if not _svg_is_legal(svg, budget) or size > budget:
        svg = _render_svg(
            labels,
            palette,
            budget=budget,
            canvas_size=canvas_size,
            epsilon_ratio=_EPSILON_COARSE,
            min_area=min_area,
            compact_masses=compact,
        )
        size = _svg_size(svg) if svg else 0
    elif (not pinned_epsilon) and (not compact) and size < low:
        refined = _render_svg(
            labels,
            palette,
            budget=budget,
            canvas_size=canvas_size,
            epsilon_ratio=_EPSILON_FINE,
            min_area=min_area,
            compact_masses=compact,
        )
        if _svg_is_legal(refined, budget) and _svg_size(refined) > size:
            svg = refined
            size = _svg_size(svg)

    if (
        _svg_is_legal(svg, budget)
        and (not pinned_epsilon)
        and (not pinned_palette)
        and min_area is None
        and (not smooth)
        and (not compact)
        and size < low
    ):
        richer_colors = min(_MODEST_REFINE_COLORS, max(int(n_colors) + 2, int(n_colors)))
        if richer_colors > int(n_colors):
            richer_labels, richer_palette = quantize_image(
                source,
                n_colors=richer_colors,
                working_size=canvas_size,
                smooth=False,
            )
            primary = _primary_palette_colors(labels, palette)
            richer = _render_svg(
                richer_labels,
                richer_palette,
                budget=budget,
                canvas_size=canvas_size,
                epsilon_ratio=_EPSILON_FINE,
            )
            richer_size = _svg_size(richer) if richer else 0
            if (
                _svg_is_legal(richer, budget)
                and richer_size > size
                and richer_size <= budget
                and _palette_preserves_primary(primary, richer_palette)
                and _svg_keeps_primary_fills(richer, primary)
            ):
                svg = richer
                size = richer_size
                labels, palette = richer_labels, richer_palette

    if _svg_is_legal(svg, budget):
        return svg

    fallback = _render_svg(
        labels,
        palette,
        budget=budget,
        canvas_size=canvas_size,
        epsilon_ratio=_EPSILON_COARSE,
        min_area=min_area,
        compact_masses=compact,
    )
    if _svg_is_legal(fallback, budget):
        return fallback
    return polygons_to_svg(
        [],
        labels,
        palette,
        max_bytes=budget,
        canvas_size=canvas_size,
        compact_masses=compact,
    )
