"""Extract simplified color-region polygons from a quantized label map."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeAlias

import cv2
import numpy as np

from picgen.vectorize.quantize import RGB

Ring: TypeAlias = tuple[tuple[int, int], ...]

_DEFAULT_MIN_AREA_RATIO = 0.00055
_MIN_BBOX_SIDE = 3
_MIN_SPECKLE_SIDE = 5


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


def _denoise_mask(mask: np.ndarray) -> np.ndarray:
    """Drop isolated speckles, then close pinholes along subject edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed


def _is_negligible_contour(
    contour: np.ndarray,
    area: float,
    area_floor: float,
) -> bool:
    """Return True for speckles that waste bytes and vanish under preprocessing."""
    if area < area_floor:
        return True
    _x, _y, width, height = cv2.boundingRect(contour)
    if width < _MIN_BBOX_SIDE or height < _MIN_BBOX_SIDE:
        return True
    if max(width, height) < _MIN_SPECKLE_SIDE and area < area_floor * 2.0:
        return True
    bbox_area = float(max(1, width * height))
    solidity = area / bbox_area
    if solidity < 0.12 and area < area_floor * 3.0:
        return True
    return False


def extract_polygons(
    labels: np.ndarray,
    palette: Sequence[RGB],
    *,
    min_area: float | None = None,
    epsilon_ratio: float = 0.008,
    denoise: bool = True,
) -> list[Polygon]:
    """Trace each palette color into simplified polygons.

    Tiny regions below ``min_area`` are dropped. Outer rings may include hole
    rings so concave or annular regions stay filled correctly.
    """
    if labels.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    if not palette:
        return []

    height, width = labels.shape
    canvas_area = float(height * width)
    area_floor = canvas_area * _DEFAULT_MIN_AREA_RATIO if min_area is None else float(min_area)
    hole_floor = max(8.0, area_floor * 0.6)

    polygons: list[Polygon] = []
    for color_index, color in enumerate(palette):
        mask = np.where(labels == color_index, 255, 0).astype(np.uint8)
        if denoise:
            mask = _denoise_mask(mask)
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
            if _is_negligible_contour(contour, area, area_floor):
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
                if hole_area >= hole_floor and not _is_negligible_contour(
                    hole_contour,
                    hole_area,
                    hole_floor,
                ):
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
