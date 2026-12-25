"""Extract simplified color-region polygons from a quantized label map."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeAlias

import cv2
import numpy as np

from picgen.vectorize.quantize import RGB

Ring: TypeAlias = tuple[tuple[int, int], ...]

_DEFAULT_MIN_AREA_RATIO = 0.00035
_MIN_BBOX_SIDE = 4
_MIN_SPECKLE_SIDE = 6
_DARK_LUMA = 86.0
_SQUIGGLE_AREA_RATIO = 0.012


@dataclass(frozen=True)
class Polygon:
    color: RGB
    points: Ring
    area: float
    centroid: tuple[float, float]
    holes: tuple[Ring, ...] = ()


def _ring_from_contour(contour: np.ndarray) -> Ring:
    pts = contour.reshape(-1, 2)
    return tuple((int(x), int(y)) for x, y in pts)


def _centroid(contour: np.ndarray, fallback: tuple[float, float]) -> tuple[float, float]:
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return fallback
    return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))


def _simplify(contour: np.ndarray, epsilon_ratio: float) -> np.ndarray | None:
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, epsilon_ratio * perimeter)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if approx is None or len(approx) < 3:
        return None
    return approx


def _denoise_mask(mask: np.ndarray, *, close_size: int = 3, open_first: bool = False) -> np.ndarray:
    """Close pinholes, then drop isolated speckles.

    Round 0 closed first with a 3x3 ellipse. The optional ``open_first`` path
    keeps the Round 2–3 speckle-first morphology for callers that opt in.
    """
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(3, int(close_size)), max(3, int(close_size))),
    )
    if open_first:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)


def _luminance(color: RGB) -> float:
    r, g, b = (int(color[0]), int(color[1]), int(color[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _is_dark_squiggle(
    contour: np.ndarray,
    area: float,
    color: RGB,
    canvas_area: float,
) -> bool:
    """Drop thin dark high-contrast fragments that read as handwriting."""
    if _luminance(color) > _DARK_LUMA:
        return False
    _x, _y, width, height = cv2.boundingRect(contour)
    return _is_dark_squiggle_box(area, width, height, canvas_area)


def _is_negligible_contour(
    contour: np.ndarray,
    area: float,
    area_floor: float,
    *,
    color: RGB | None = None,
    canvas_area: float | None = None,
) -> bool:
    """Return True for speckles that waste bytes and vanish under preprocessing."""
    _x, _y, width, height = cv2.boundingRect(contour)
    if area < area_floor:
        # Compact bright highlights such as stars are smaller than texture floors.
        if color is not None and _luminance(color) >= 180.0 and area >= 8.0:
            if width >= 4 and height >= 4 and (area / float(max(1, width * height))) >= 0.45:
                return False
        return True
    if width < _MIN_BBOX_SIDE or height < _MIN_BBOX_SIDE:
        return True
    if max(width, height) < _MIN_SPECKLE_SIDE and area < area_floor * 2.0:
        return True
    bbox_area = float(max(1, width * height))
    solidity = area / bbox_area
    if solidity < 0.16 and area < area_floor * 3.5:
        return True
    if min(width, height) <= 5 and max(width, height) >= 12 and area < area_floor * 4.0:
        return True
    if color is not None and canvas_area is not None:
        if _is_dark_squiggle(contour, area, color, canvas_area):
            return True
    return False


def absorb_dark_fragments(labels: np.ndarray, palette: Sequence[RGB]) -> np.ndarray:
    """Fold thin dark ripple and signature fragments into neighboring fills."""
    if labels.size == 0 or not palette:
        return labels

    output = labels.copy()
    canvas_area = float(labels.size)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for color_index, color in enumerate(palette):
        if _luminance(color) > _DARK_LUMA:
            continue
        mask = np.where(output == color_index, 255, 0).astype(np.uint8)
        if int(mask.max()) == 0:
            continue
        count, components, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        for index in range(1, count):
            area = float(stats[index, cv2.CC_STAT_AREA])
            x, y, width, height = (int(v) for v in stats[index, :4])
            component = components == index
            if not _is_dark_squiggle_box(area, width, height, canvas_area):
                continue
            dilated = cv2.dilate(component.astype(np.uint8), kernel, iterations=1).astype(bool)
            neighbor_labels = output[dilated & ~component]
            neighbor_labels = neighbor_labels[neighbor_labels != color_index]
            if neighbor_labels.size == 0:
                continue
            values, counts = np.unique(neighbor_labels, return_counts=True)
            winner = int(values[int(np.argmax(counts))])
            output[component] = winner
    return output


def _is_compact_highlight(contour: np.ndarray, area: float, color: RGB) -> bool:
    """Keep tiny star-like highlights that sit below the default area floor."""
    if _luminance(color) < 180.0 or area < 8.0:
        return False
    _x, _y, width, height = cv2.boundingRect(contour)
    if width < 3 or height < 3:
        return False
    return (area / float(max(1, width * height))) >= 0.45


def _is_dark_squiggle_box(area: float, width: int, height: int, canvas_area: float) -> bool:
    if area >= canvas_area * 0.035:
        return False
    short_side = min(width, height)
    long_side = max(width, height)
    solidity = area / float(max(1, width * height))
    thin = short_side <= 12 and long_side >= 18
    elongated = long_side / max(1, short_side) >= 3.2
    sparse = solidity < 0.34
    small = area < canvas_area * _SQUIGGLE_AREA_RATIO
    band = thin and long_side >= 28
    return bool(band or (small and (thin or elongated or sparse)))


def extract_polygons(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    min_area: float | None = None,
    epsilon_ratio: float = 0.008,
    denoise: bool = True,
    filter_artifacts: bool = False,
) -> list[Polygon]:
    """Trace each palette color into simplified polygons.

    Tiny regions below ``min_area`` are dropped. Outer rings may include hole
    rings so concave or annular regions stay filled correctly.

    The default path matches Round 0: ``min_area = 0.00035 * canvas_area``,
    ``epsilon_ratio = 0.008``, and a 3x3 close/open denoise. Pass
    ``filter_artifacts=True`` to opt into dark-fragment absorption and the
    stricter Round 2–3 contour filters.
    """
    if labels.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    if not palette:
        return []

    if denoise and filter_artifacts:
        labels = absorb_dark_fragments(labels, palette)

    height, width = labels.shape
    canvas_area = float(height * width)
    area_floor = canvas_area * _DEFAULT_MIN_AREA_RATIO if min_area is None else float(min_area)
    hole_floor = max(4.0, area_floor * 0.5) if not filter_artifacts else max(8.0, area_floor * 0.6)

    polygons: list[Polygon] = []
    for color_index, color in enumerate(palette):
        mask = np.where(labels == color_index, 255, 0).astype(np.uint8)
        if denoise:
            if filter_artifacts:
                # Reconnect fragmented subject fills, but keep dark masks tight so
                # ripple bands and signature-like strokes do not merge.
                close_size = 3 if _luminance(color) <= _DARK_LUMA else 5
                mask = _denoise_mask(mask, close_size=close_size, open_first=True)
            else:
                mask = _denoise_mask(mask, close_size=3, open_first=False)
        if int(mask.max()) == 0:
            continue

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or not contours:
            continue

        tree = hierarchy[0]
        for index, contour in enumerate(contours):
            _next, _prev, first_child, parent = (int(v) for v in tree[index])
            if parent != -1:
                continue

            area = float(cv2.contourArea(contour))
            if filter_artifacts:
                if _is_negligible_contour(
                    contour,
                    area,
                    area_floor,
                    color=color,
                    canvas_area=canvas_area,
                ):
                    continue
            elif area < area_floor and not _is_compact_highlight(contour, area, color):
                continue

            simplified = _simplify(contour, epsilon_ratio)
            if simplified is None:
                continue

            points = _ring_from_contour(simplified)
            if len(points) < 3:
                continue

            holes: list[Ring] = []
            net_area = area
            child = first_child
            while child != -1:
                hole_contour = contours[child]
                hole_area = float(cv2.contourArea(hole_contour))
                keep_hole = hole_area >= hole_floor
                if keep_hole and filter_artifacts:
                    keep_hole = not _is_negligible_contour(
                        hole_contour,
                        hole_area,
                        hole_floor,
                        color=color,
                        canvas_area=canvas_area,
                    )
                if keep_hole:
                    hole_approx = _simplify(hole_contour, epsilon_ratio)
                    if hole_approx is not None:
                        hole_ring = _ring_from_contour(hole_approx)
                        if len(hole_ring) >= 3:
                            holes.append(hole_ring)
                            net_area = max(0.0, net_area - hole_area)
                child = int(tree[child][0])

            fallback = (
                float(np.mean([p[0] for p in points])),
                float(np.mean([p[1] for p in points])),
            )
            polygons.append(
                Polygon(
                    color=color,
                    points=points,
                    area=net_area,
                    centroid=_centroid(simplified, fallback),
                    holes=tuple(holes),
                )
            )

    return polygons
