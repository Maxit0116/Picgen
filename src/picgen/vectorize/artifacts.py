"""Detect signature-like and glyph-like artifacts in rasters and SVGs."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from picgen.vectorize.quantize import ImageLike, RGB

_PATH_TOKEN_RE = re.compile(
    r"([MmZzLlHhVvCcSsQqTtAa])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)
_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
_ATTR_RE = re.compile(
    r"""([:\w-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    re.IGNORECASE,
)
_ELEMENT_RE = re.compile(
    r"<(path|polygon|polyline|rect|circle|ellipse|line)\b([^>]*)/?>",
    re.IGNORECASE,
)
_DARK_LUMA = 86.0
_MAX_GLYPH_AREA_RATIO = 0.045
_MIN_CLUSTER = 3


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _parse_hex_color(value: str | None) -> RGB | None:
    if not value:
        return None
    text = value.strip().lower()
    if text in {"none", "transparent"}:
        return None
    named = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "red": (255, 0, 0),
        "green": (0, 128, 0),
        "blue": (0, 0, 255),
        "gray": (128, 128, 128),
        "grey": (128, 128, 128),
    }
    if text in named:
        return named[text]
    match = _COLOR_RE.fullmatch(text)
    if match is None:
        return None
    digits = match.group(1)
    if len(digits) == 3:
        return tuple(int(ch * 2, 16) for ch in digits)  # type: ignore[return-value]
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def luminance(color: RGB) -> float:
    r, g, b = (int(color[0]), int(color[1]), int(color[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def is_dark_color(color: RGB, threshold: float = _DARK_LUMA) -> bool:
    return luminance(color) <= threshold


def _attrs(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw or ""):
        key = match.group(1).lower()
        parsed[key] = match.group(2) if match.group(2) is not None else match.group(3)
    return parsed


def _path_subpaths(path_d: str) -> list[list[tuple[float, float]]]:
    tokens: list[str] = []
    for command, number in _PATH_TOKEN_RE.findall(path_d or ""):
        tokens.append(command or number)
    if not tokens:
        return []

    subpaths: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    index = 0
    last_cmd = ""
    cx = cy = 0.0
    start_x = start_y = 0.0

    def push(x: float, y: float) -> None:
        nonlocal cx, cy
        current.append((x, y))
        cx, cy = x, y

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
            break

        upper = cmd.upper()
        relative = cmd.islower()
        if upper == "Z":
            if current:
                current.append((start_x, start_y))
                subpaths.append(current)
                current = []
            cx, cy = start_x, start_y
            last_cmd = cmd
            continue

        count = arity.get(upper)
        if count is None:
            break

        first_group = True
        while index < len(tokens) and not tokens[index].isalpha():
            values: list[float] = []
            for _ in range(count):
                if index >= len(tokens) or tokens[index].isalpha():
                    return subpaths
                values.append(float(tokens[index]))
                index += 1

            if upper == "M":
                if current:
                    subpaths.append(current)
                    current = []
                x, y = values
                if relative:
                    x += cx
                    y += cy
                start_x, start_y = x, y
                push(x, y)
                cmd = "l" if relative else "L"
                upper = "L"
                relative = cmd.islower()
            elif upper == "L" or upper == "T":
                x, y = values
                if relative:
                    x += cx
                    y += cy
                push(x, y)
            elif upper == "H":
                x = values[0] + (cx if relative else 0.0)
                push(x, cy)
            elif upper == "V":
                y = values[0] + (cy if relative else 0.0)
                push(cx, y)
            elif upper == "C":
                x, y = values[4], values[5]
                if relative:
                    x += cx
                    y += cy
                push(x, y)
            elif upper in {"S", "Q"}:
                x, y = values[2], values[3]
                if relative:
                    x += cx
                    y += cy
                push(x, y)
            elif upper == "A":
                x, y = values[5], values[6]
                if relative:
                    x += cx
                    y += cy
                push(x, y)
            first_group = False
            last_cmd = cmd
        if first_group:
            break

    if current:
        subpaths.append(current)
    return subpaths


def _bbox(points: Sequence[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    if len(points) < 2:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_points(raw: str) -> list[tuple[float, float]]:
    numbers = [float(token) for token in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)", raw or "")]
    return [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers) - 1, 2)]


def _shape_boxes(svg_str: str) -> tuple[list[dict[str, float]], int, int]:
    width = 384.0
    height = 384.0
    view = re.search(r'viewBox\s*=\s*["\']\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)', svg_str)
    if view:
        width = max(1.0, float(view.group(3)))
        height = max(1.0, float(view.group(4)))
    else:
        width_match = re.search(r'\bwidth\s*=\s*["\']([\d.]+)', svg_str)
        height_match = re.search(r'\bheight\s*=\s*["\']([\d.]+)', svg_str)
        if width_match:
            width = max(1.0, float(width_match.group(1)))
        if height_match:
            height = max(1.0, float(height_match.group(1)))

    boxes: list[dict[str, float]] = []
    canvas_area = width * height
    for match in _ELEMENT_RE.finditer(svg_str):
        tag = match.group(1).lower()
        attrs = _attrs(match.group(2))
        fill = _parse_hex_color(attrs.get("fill"))
        stroke = _parse_hex_color(attrs.get("stroke"))
        color = fill if fill is not None else stroke
        if color is None:
            continue
        dark = is_dark_color(color)
        stroked = stroke is not None and (attrs.get("stroke") or "").lower() != "none"

        geometries: list[list[tuple[float, float]]] = []
        if tag == "path":
            geometries = _path_subpaths(attrs.get("d", ""))
        elif tag in {"polygon", "polyline"}:
            geometries = [_poly_points(attrs.get("points", ""))]
        elif tag == "rect":
            x = float(attrs.get("x", 0) or 0)
            y = float(attrs.get("y", 0) or 0)
            w = float(attrs.get("width", 0) or 0)
            h = float(attrs.get("height", 0) or 0)
            geometries = [[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]]
        elif tag == "circle":
            cx = float(attrs.get("cx", 0) or 0)
            cy = float(attrs.get("cy", 0) or 0)
            r = float(attrs.get("r", 0) or 0)
            geometries = [[(cx - r, cy - r), (cx + r, cy + r)]]
        elif tag == "ellipse":
            cx = float(attrs.get("cx", 0) or 0)
            cy = float(attrs.get("cy", 0) or 0)
            rx = float(attrs.get("rx", 0) or 0)
            ry = float(attrs.get("ry", 0) or 0)
            geometries = [[(cx - rx, cy - ry), (cx + rx, cy + ry)]]
        elif tag == "line":
            geometries = [[
                (float(attrs.get("x1", 0) or 0), float(attrs.get("y1", 0) or 0)),
                (float(attrs.get("x2", 0) or 0), float(attrs.get("y2", 0) or 0)),
            ]]

        for points in geometries:
            box = _bbox(points)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            bw = max(1.0, x1 - x0)
            bh = max(1.0, y1 - y0)
            area = bw * bh
            if area >= canvas_area * 0.22:
                continue
            thin = min(bw, bh) <= 14.0 and max(bw, bh) >= 18.0
            band = dark and min(bw, bh) <= 16.0 and max(bw, bh) >= 28.0
            letterish = 6.0 <= bh <= height * 0.16 and 3.0 <= bw <= width * 0.22
            small = area <= canvas_area * _MAX_GLYPH_AREA_RATIO
            # Tall subject stripes and large panels are not glyph rows.
            if bh > height * 0.18 and not (thin or band):
                continue
            if bw > width * 0.28 and not (thin or band):
                continue
            if not (small or thin or band):
                continue
            if not (dark or stroked or thin or band):
                continue
            boxes.append(
                {
                    "x": (x0 + x1) / 2.0,
                    "y": (y0 + y1) / 2.0,
                    "w": bw,
                    "h": bh,
                    "area": area,
                    "dark": 1.0 if dark else 0.0,
                    "thin": 1.0 if thin else 0.0,
                    "stroked": 1.0 if stroked else 0.0,
                    "letterish": 1.0 if letterish else 0.0,
                }
            )
    return boxes, int(round(width)), int(round(height))


def _cluster_boxes(boxes: Sequence[dict[str, float]], radius: float) -> list[list[dict[str, float]]]:
    unused = list(range(len(boxes)))
    clusters: list[list[dict[str, float]]] = []
    while unused:
        seed = unused.pop(0)
        cluster = [boxes[seed]]
        changed = True
        while changed:
            changed = False
            remaining: list[int] = []
            for index in unused:
                candidate = boxes[index]
                if any(
                    math.hypot(candidate["x"] - member["x"], candidate["y"] - member["y"]) <= radius
                    for member in cluster
                ):
                    cluster.append(candidate)
                    changed = True
                else:
                    remaining.append(index)
            unused = remaining
        clusters.append(cluster)
    return clusters


def _cluster_score(cluster: Sequence[dict[str, float]], canvas_w: int, canvas_h: int) -> float:
    if len(cluster) < _MIN_CLUSTER:
        return 0.0
    xs = [item["x"] for item in cluster]
    ys = [item["y"] for item in cluster]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    y_std = float(np.std(ys)) if len(ys) > 1 else 0.0
    horizontal = 1.0 if x_span >= max(18.0, 1.6 * y_span) and y_std <= max(10.0, 0.045 * canvas_h) else 0.35
    dense = min(1.0, len(cluster) / 8.0)
    dark_frac = sum(item["dark"] for item in cluster) / len(cluster)
    thin_frac = sum(item["thin"] for item in cluster) / len(cluster)
    stroke_frac = sum(item["stroked"] for item in cluster) / len(cluster)
    letter_frac = sum(item["letterish"] for item in cluster) / len(cluster)
    span_score = min(1.0, x_span / max(24.0, 0.18 * canvas_w))
    return _clamp01(
        0.28 * dense
        + 0.24 * horizontal
        + 0.16 * dark_frac
        + 0.12 * thin_frac
        + 0.10 * letter_frac
        + 0.06 * stroke_frac
        + 0.04 * span_score
    ) * min(1.0, 0.45 + 0.55 * dense)


def estimate_text_artifact_risk(svg_str: str) -> float:
    """Return a deterministic text-like artifact risk in ``[0.0, 1.0]``.

    High scores mean the SVG contains clusters of small, thin, high-contrast
    dark micro-paths arranged like handwriting, signatures, or glyph rows.
    """
    if not isinstance(svg_str, str) or not svg_str.strip():
        return 0.0
    boxes, canvas_w, canvas_h = _shape_boxes(svg_str)
    if not boxes:
        return 0.0
    radius = max(16.0, 0.055 * math.hypot(canvas_w, canvas_h))
    clusters = _cluster_boxes(boxes, radius)
    scores = [_cluster_score(cluster, canvas_w, canvas_h) for cluster in clusters]
    scores = [score for score in scores if score > 0.0]
    micro_frac = min(1.0, len(boxes) / 18.0)
    dark_thin = sum(1 for item in boxes if item["dark"] and (item["thin"] or item["letterish"]))
    band_score = min(1.0, dark_thin / 10.0)
    if not scores:
        return _clamp01(
            0.22 * micro_frac * (sum(item["dark"] for item in boxes) / len(boxes))
            + 0.55 * band_score
        )
    peak = max(scores)
    bulk = sum(scores) / max(1, len(scores))
    return _clamp01(0.52 * peak + 0.18 * bulk + 0.12 * micro_frac + 0.18 * band_score)


def _as_rgb_array(image: ImageLike) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    return np.ascontiguousarray(array[..., :3], dtype=np.uint8)


def estimate_text_artifact_risk_image(image: ImageLike) -> float:
    """Image-space companion to :func:`estimate_text_artifact_risk`."""
    import cv2

    rgb = _as_rgb_array(image)
    if rgb.size == 0:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 130)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(edges, connectivity=8)
    boxes: list[dict[str, float]] = []
    max_area = max(24.0, 0.02 * height * width)
    for index in range(1, count):
        x, y, box_w, box_h, area = (int(v) for v in stats[index])
        if area < 10 or area > max_area:
            continue
        if box_h < 5 or box_w < 3:
            continue
        if box_h > height * 0.18 or box_w > width * 0.22:
            continue
        patch = gray[y : y + box_h, x : x + box_w]
        if patch.size == 0:
            continue
        dark = 1.0 if float(patch.mean()) <= 90.0 or float(patch.min()) <= 48.0 else 0.0
        contrast = float(patch.std())
        if contrast < 16.0 and dark < 1.0:
            continue
        thin = 1.0 if min(box_w, box_h) <= 8 and max(box_w, box_h) >= 10 else 0.0
        boxes.append(
            {
                "x": float(centroids[index][0]),
                "y": float(centroids[index][1]),
                "w": float(box_w),
                "h": float(box_h),
                "area": float(box_w * box_h),
                "dark": dark,
                "thin": thin,
                "stroked": 0.0,
                "letterish": 1.0 if 6 <= box_h <= height * 0.16 else 0.0,
            }
        )
    if len(boxes) < _MIN_CLUSTER:
        return 0.0
    clusters = _cluster_boxes(boxes, max(16.0, 0.055 * math.hypot(width, height)))
    scores = [_cluster_score(cluster, width, height) for cluster in clusters]
    scores = [score for score in scores if score > 0.0]
    if not scores:
        return 0.0
    return _clamp01(0.70 * max(scores) + 0.30 * (sum(scores) / len(scores)))


def _letter_boxes(rgb: np.ndarray, *, aggressive: bool = False) -> list[dict[str, float]]:
    """Collect high-contrast, letter-sized stroke blobs from a raster."""
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    height, width = gray.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    hat_threshold = 8 if aggressive else 18
    std_floor = 6.0 if aggressive else 12.0
    boxes: list[dict[str, float]] = []
    for hat in (
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
    ):
        _unused, thresh = cv2.threshold(hat, hat_threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, 8)
        for index in range(1, count):
            x, y, box_w, box_h, area = (int(v) for v in stats[index])
            if area < 18 or box_h < 10 or box_h > int(height * 0.16):
                continue
            if box_w < 3 or box_w > int(width * 0.18):
                continue
            if not aggressive and (
                x <= 0 or y <= 0 or x + box_w >= width - 1 or y + box_h >= height - 1
            ):
                continue
            aspect = box_w / max(box_h, 1)
            fill = area / float(max(1, box_w * box_h))
            if aspect < 0.12 or aspect > 1.7 or fill < 0.12 or fill > 0.92:
                continue
            patch = gray[y : y + box_h, x : x + box_w]
            if patch.size == 0 or float(patch.std()) < std_floor:
                continue
            mask = labels[y : y + box_h, x : x + box_w] == index
            sat = hsv[y : y + box_h, x : x + box_w, 1]
            val = hsv[y : y + box_h, x : x + box_w, 2]
            boxes.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "w": float(box_w),
                    "h": float(box_h),
                    "area": float(area),
                    "cx": float(centroids[index][0]),
                    "cy": float(centroids[index][1]),
                    "fill": float(fill),
                    "sat": float(sat[mask].mean()) if mask.any() else 255.0,
                    "val": float(val[mask].mean()) if mask.any() else 0.0,
                }
            )
    return boxes


def _cluster_letter_runs(
    boxes: Sequence[dict[str, float]],
    *,
    min_run: int = 3,
) -> list[list[int]]:
    unused = set(range(len(boxes)))
    runs: list[list[int]] = []
    while unused:
        seed = unused.pop()
        cluster = [seed]
        changed = True
        while changed:
            changed = False
            for index in list(unused):
                candidate = boxes[index]
                for member_index in cluster:
                    member = boxes[member_index]
                    same_line = abs(member["cy"] - candidate["cy"]) <= max(
                        7.0, 0.40 * max(member["h"], candidate["h"])
                    )
                    similar_h = abs(member["h"] - candidate["h"]) <= max(
                        8.0, 0.50 * max(member["h"], candidate["h"])
                    )
                    gap = max(
                        candidate["x"] - (member["x"] + member["w"]),
                        member["x"] - (candidate["x"] + candidate["w"]),
                    )
                    close = gap <= max(16.0, 0.85 * max(member["h"], candidate["h"]))
                    if same_line and similar_h and close:
                        cluster.append(index)
                        unused.remove(index)
                        changed = True
                        break
        if len(cluster) >= min_run:
            runs.append(cluster)
    return runs


def _is_repeated_motif(boxes: Sequence[dict[str, float]], run: Sequence[int]) -> bool:
    widths = np.asarray([boxes[index]["w"] for index in run], dtype=np.float32)
    heights = np.asarray([boxes[index]["h"] for index in run], dtype=np.float32)
    width_cv = float(widths.std() / max(float(widths.mean()), 1.0))
    height_cv = float(heights.std() / max(float(heights.mean()), 1.0))
    return len(run) >= 5 and width_cv < 0.08 and height_cv < 0.08


def _is_text_run(boxes: Sequence[dict[str, float]], run: Sequence[int]) -> bool:
    if len(run) < 3 or _is_repeated_motif(boxes, run):
        return False
    widths = [boxes[index]["w"] for index in run]
    wide = sum(1 for width in widths if width >= 8.0)
    x0 = min(boxes[index]["x"] for index in run)
    y0 = min(boxes[index]["y"] for index in run)
    x1 = max(boxes[index]["x"] + boxes[index]["w"] for index in run)
    y1 = max(boxes[index]["y"] + boxes[index]["h"] for index in run)
    if (x1 - x0) < 1.5 * (y1 - y0):
        return False
    return wide >= 3 and wide >= 0.5 * len(run)


def _isolated_text_glyphs(
    boxes: Sequence[dict[str, float]],
    claimed: set[int],
) -> list[int]:
    isolated: list[int] = []
    for index, box in enumerate(boxes):
        if index in claimed:
            continue
        if box["h"] < 14.0 or box["h"] > 64.0:
            continue
        # Solid blobs such as eyes stay filled; letter strokes leave holes.
        if not (0.16 <= box["fill"] <= 0.74):
            continue
        if box["sat"] > 150.0:
            continue
        extreme_tone = box["val"] >= 168.0 or box["val"] <= 96.0
        if not extreme_tone and box["sat"] > 120.0:
            continue
        similar_neighbors = 0
        for other_index, other in enumerate(boxes):
            if other_index == index:
                continue
            if abs(other["h"] - box["h"]) > 8.0 or abs(other["w"] - box["w"]) > 8.0:
                continue
            if math.hypot(other["cx"] - box["cx"], other["cy"] - box["cy"]) <= 48.0:
                similar_neighbors += 1
        if similar_neighbors >= 2:
            continue
        isolated.append(index)
    return isolated


def detect_text_overlay_mask(image: ImageLike, *, aggressive: bool = False) -> np.ndarray:
    """Return a uint8 mask of watermark-like or glyph-like overlay regions."""
    rgb = _as_rgb_array(image)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if rgb.size == 0:
        return mask
    boxes = _letter_boxes(rgb, aggressive=aggressive)
    if not boxes:
        return mask
    claimed: set[int] = set()
    paint: set[int] = set()
    for run in _cluster_letter_runs(boxes):
        claimed.update(run)
        if _is_text_run(boxes, run):
            paint.update(run)
    paint.update(_isolated_text_glyphs(boxes, claimed))
    if not paint:
        return mask
    height, width = mask.shape
    for index in paint:
        box = boxes[index]
        pad = 3
        x0 = max(0, int(box["x"]) - pad)
        y0 = max(0, int(box["y"]) - pad)
        x1 = min(width, int(box["x"] + box["w"]) + pad)
        y1 = min(height, int(box["y"] + box["h"]) + pad)
        mask[y0:y1, x0:x1] = 255
    return mask


def suppress_text_overlays(image: ImageLike, *, aggressive: bool = False) -> np.ndarray:
    """Inpaint watermark and glyph overlays so they do not survive vectorization.

    The default detector stays conservative so clean rasters are unchanged.
    ``aggressive=True`` is reserved for OCR recovery after a candidate is
    already known to contain watermark-like text.
    """
    import cv2

    rgb = _as_rgb_array(image)
    mask = detect_text_overlay_mask(rgb, aggressive=aggressive)
    if int(mask.max()) == 0:
        return rgb
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(mask, kernel, iterations=2 if aggressive else 1)
    return cv2.inpaint(rgb, dilated, 5 if aggressive else 3, cv2.INPAINT_TELEA)


def dark_fragment_risk(polygons: Iterable[object], canvas_size: int) -> float:
    """Score how many small dark polygons look like speckles or squiggles."""
    canvas_area = float(max(1, canvas_size * canvas_size))
    flagged = 0
    total = 0
    for polygon in polygons:
        total += 1
        color = getattr(polygon, "color", (255, 255, 255))
        area = float(getattr(polygon, "area", 0.0))
        points = getattr(polygon, "points", ())
        if not points or not is_dark_color(color):
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        width = max(xs) - min(xs) + 1
        height = max(ys) - min(ys) + 1
        thin = min(width, height) <= 7 and max(width, height) >= 10
        small = area < canvas_area * 0.004
        if small and (thin or area < canvas_area * 0.0016):
            flagged += 1
    if total == 0:
        return 0.0
    return _clamp01(flagged / 12.0)
