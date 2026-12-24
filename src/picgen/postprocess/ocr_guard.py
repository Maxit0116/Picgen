"""Post-generation OCR detection and deterministic text suppression (F-GEN-07)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from picgen.eval.ocr import detect_text, heuristic_detect_chars, ocr_penalty
from picgen.svg.render import svg_to_png
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg

ImageLike = Image.Image | np.ndarray
GuardStrategy = Literal["rerank", "suppress", "both"]

_DEFAULT_CHAR_THRESHOLD = 4
_DEFAULT_PAD = 6
_DEFAULT_PRIORITY_SCALE = 0.35


@dataclass(frozen=True)
class OcrGuardConfig:
    """Configurable OCR guard applied after raster generation or SVG render."""

    enabled: bool = True
    char_threshold: int = _DEFAULT_CHAR_THRESHOLD
    penalty_threshold: float = 1.0
    strategy: GuardStrategy = "both"
    priority_scale: float = _DEFAULT_PRIORITY_SCALE
    pad: int = _DEFAULT_PAD
    revectorize: bool = True
    weights_dir: str | None = None
    conservative: bool = True


@dataclass
class OcrGuardResult:
    """Outcome of one OCR-guard pass over a raster or SVG."""

    image: Image.Image | None
    svg: str | None
    report: dict[str, Any] = field(default_factory=dict)
    changed: bool = False


def _as_rgb_image(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    return Image.fromarray(array[..., :3].astype(np.uint8), mode="RGB")


def _as_rgb_array(image: ImageLike) -> np.ndarray:
    return np.asarray(_as_rgb_image(image), dtype=np.uint8)


def _glyph_boxes(image: ImageLike) -> list[tuple[int, int, int, int]]:
    """Collect letter-sized edge blobs using the same filters as the OCR proxy."""
    rgb = _as_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 60, 140)
    kernel = np.ones((2, 2), dtype=np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(edges, connectivity=8)

    max_area = max(24, int(0.018 * height * width))
    boxes: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = (int(v) for v in stats[index])
        if area < 12 or area > max_area:
            continue
        if box_h < 8 or box_w < 3:
            continue
        if box_h > height * 0.18 or box_w > width * 0.18:
            continue
        aspect = box_w / max(box_h, 1)
        if aspect < 0.12 or aspect > 1.6:
            continue
        fill = area / max(box_w * box_h, 1)
        if fill < 0.12 or fill > 0.85:
            continue
        patch = gray[y : y + box_h, x : x + box_w]
        if patch.size == 0 or float(patch.std()) < 18.0:
            continue
        boxes.append((x, y, box_w, box_h))
    return boxes


def detect_text_regions(image: ImageLike) -> list[dict[str, int]]:
    """Return merged bounding boxes for text-like horizontal glyph runs."""
    boxes = _glyph_boxes(image)
    if len(boxes) < 4:
        return []

    boxes.sort(key=lambda item: (item[1] // 8, item[0]))
    regions: list[dict[str, int]] = []
    index = 0
    while index < len(boxes):
        run = [index]
        cursor = index + 1
        while cursor < len(boxes):
            prev = boxes[run[-1]]
            current = boxes[cursor]
            same_line = abs((prev[1] + prev[3] / 2) - (current[1] + current[3] / 2)) <= 8
            similar = abs(prev[3] - current[3]) <= 6
            close = 0 <= current[0] - (prev[0] + prev[2]) <= 16
            if same_line and similar and close:
                run.append(cursor)
                cursor += 1
            else:
                break
        if len(run) >= 4:
            xs = [boxes[i][0] for i in run]
            ys = [boxes[i][1] for i in run]
            rights = [boxes[i][0] + boxes[i][2] for i in run]
            bottoms = [boxes[i][1] + boxes[i][3] for i in run]
            regions.append(
                {
                    "x": int(min(xs)),
                    "y": int(min(ys)),
                    "w": int(max(rights) - min(xs)),
                    "h": int(max(bottoms) - min(ys)),
                    "glyphs": len(run),
                }
            )
        index = run[-1] + 1 if len(run) > 1 else index + 1
    return _merge_regions(regions)


def _merge_regions(regions: list[dict[str, int]], gap: int = 10) -> list[dict[str, int]]:
    if not regions:
        return []
    pending = [dict(item) for item in regions]
    merged: list[dict[str, int]] = []
    while pending:
        current = pending.pop(0)
        changed = True
        while changed:
            changed = False
            leftover: list[dict[str, int]] = []
            for other in pending:
                if _regions_touch(current, other, gap):
                    current = _union_region(current, other)
                    changed = True
                else:
                    leftover.append(other)
            pending = leftover
        merged.append(current)
    merged.sort(key=lambda item: (item["y"], item["x"]))
    return merged


def _regions_touch(left: dict[str, int], right: dict[str, int], gap: int) -> bool:
    return not (
        left["x"] + left["w"] + gap < right["x"]
        or right["x"] + right["w"] + gap < left["x"]
        or left["y"] + left["h"] + gap < right["y"]
        or right["y"] + right["h"] + gap < left["y"]
    )


def _union_region(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    x0 = min(left["x"], right["x"])
    y0 = min(left["y"], right["y"])
    x1 = max(left["x"] + left["w"], right["x"] + right["w"])
    y1 = max(left["y"] + left["h"], right["y"] + right["h"])
    return {
        "x": x0,
        "y": y0,
        "w": x1 - x0,
        "h": y1 - y0,
        "glyphs": int(left.get("glyphs", 0) + right.get("glyphs", 0)),
    }


def assess_ocr_risk(
    source: ImageLike | str,
    config: OcrGuardConfig | None = None,
) -> dict[str, Any]:
    """Detect suspected text and the OCR penalty for a raster or rendered SVG."""
    cfg = config or OcrGuardConfig()
    if isinstance(source, str):
        image = svg_to_png(source, validate=True)
    else:
        image = _as_rgb_image(source)

    detection = detect_text(image, weights_dir=cfg.weights_dir)
    heuristic_chars = heuristic_detect_chars(image)
    regions = detect_text_regions(image)
    detected_chars = int(detection.get("detected_chars") or 0)
    if detection.get("source") == "proxy":
        detected_chars = max(detected_chars, heuristic_chars)
    penalty = float(detection.get("penalty") if detection.get("penalty") is not None else ocr_penalty(detected_chars))
    over_chars = detected_chars > int(cfg.char_threshold)
    over_penalty = penalty < float(cfg.penalty_threshold)
    has_regions = bool(regions)
    if cfg.conservative and (detection.get("source") or "proxy") == "proxy":
        # Proxy OCR is noisy on illustrations. Require a text-like region so
        # isolated shape edges never count as a false-positive hit.
        risk = bool(has_regions and (over_chars or over_penalty or heuristic_chars > int(cfg.char_threshold)))
    else:
        risk = bool(over_chars or over_penalty or (has_regions and heuristic_chars > int(cfg.char_threshold)))
    strategy = cfg.strategy if cfg.strategy in {"rerank", "suppress", "both"} else "both"
    needs_resample = bool(risk and strategy in {"rerank", "both"})
    priority_scale = float(cfg.priority_scale) if needs_resample else 1.0
    return {
        "detected_chars": detected_chars,
        "heuristic_chars": int(heuristic_chars),
        "penalty": penalty,
        "text": detection.get("text") or "",
        "source": detection.get("source") or "proxy",
        "regions": regions,
        "region_count": len(regions),
        "risk": risk,
        "needs_resample": needs_resample,
        "priority_scale": priority_scale,
        "strategy": strategy,
        "char_threshold": int(cfg.char_threshold),
        "conservative": bool(cfg.conservative),
        "missing_models": list(detection.get("missing_models") or []),
    }


def suppress_text_regions(
    image: ImageLike,
    regions: list[dict[str, int]] | None = None,
    *,
    pad: int = _DEFAULT_PAD,
) -> Image.Image:
    """Deterministically flatten high-risk text boxes into nearby color blocks."""
    rgb = _as_rgb_array(image).copy()
    height, width = rgb.shape[:2]
    targets = regions if regions is not None else detect_text_regions(rgb)
    if not targets:
        return _as_rgb_image(image)

    for region in targets:
        x0 = max(0, int(region["x"]) - pad)
        y0 = max(0, int(region["y"]) - pad)
        x1 = min(width, int(region["x"]) + int(region["w"]) + pad)
        y1 = min(height, int(region["y"]) + int(region["h"]) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        fill = _border_median_color(rgb, x0, y0, x1, y1)
        rgb[y0:y1, x0:x1] = fill
    return Image.fromarray(rgb, mode="RGB")


def _border_median_color(
    rgb: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    height, width = rgb.shape[:2]
    samples: list[np.ndarray] = []
    top = max(0, y0 - 2)
    bottom = min(height, y1 + 2)
    left = max(0, x0 - 2)
    right = min(width, x1 + 2)
    if y0 > 0:
        samples.append(rgb[top:y0, left:right].reshape(-1, 3))
    if y1 < height:
        samples.append(rgb[y1:bottom, left:right].reshape(-1, 3))
    if x0 > 0:
        samples.append(rgb[y0:y1, left:x0].reshape(-1, 3))
    if x1 < width:
        samples.append(rgb[y0:y1, x1:right].reshape(-1, 3))
    if samples:
        stacked = np.concatenate([chunk for chunk in samples if chunk.size], axis=0)
        if stacked.size:
            median = np.median(stacked, axis=0)
            return np.clip(np.rint(median), 0, 255).astype(np.uint8)
    patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
    median = np.median(patch, axis=0) if patch.size else np.array([255, 255, 255])
    return np.clip(np.rint(median), 0, 255).astype(np.uint8)


def apply_ocr_guard(
    source: ImageLike | str,
    config: OcrGuardConfig | None = None,
) -> OcrGuardResult:
    """Assess OCR risk and optionally suppress text, then revectorize if needed."""
    cfg = config or OcrGuardConfig()
    svg_in = source if isinstance(source, str) else None
    image = svg_to_png(svg_in, validate=True) if svg_in is not None else _as_rgb_image(source)

    if not cfg.enabled:
        return OcrGuardResult(
            image=image,
            svg=svg_in,
            report={"enabled": False, "risk": False, "changed": False},
            changed=False,
        )

    report = assess_ocr_risk(image, cfg)
    strategy = report["strategy"]
    changed = False
    out_image = image
    out_svg = svg_in

    if report["risk"] and strategy in {"suppress", "both"}:
        regions = report["regions"]
        if not regions and int(report["detected_chars"]) > int(cfg.char_threshold):
            if cfg.conservative:
                # Never flatten the whole canvas on a proxy hit without a
                # confirmed text-like region; that destroys composition.
                regions = []
            else:
                height, width = _as_rgb_array(image).shape[:2]
                regions = [{"x": 0, "y": 0, "w": width, "h": height, "glyphs": int(report["detected_chars"])}]
        if regions:
            out_image = suppress_text_regions(image, regions, pad=cfg.pad)
            changed = True
            report["suppressed"] = True
            report["regions_suppressed"] = len(regions)
            after = assess_ocr_risk(out_image, cfg)
            report["after_detected_chars"] = after["detected_chars"]
            report["after_penalty"] = after["penalty"]
            report["after_heuristic_chars"] = after["heuristic_chars"]
            if cfg.revectorize:
                out_svg = ensure_valid_svg(image_to_svg(out_image))
                report["revectorized"] = True
            else:
                report["revectorized"] = False
        else:
            report["suppressed"] = False
            report["revectorized"] = False
            report["regions_suppressed"] = 0
    else:
        report["suppressed"] = False
        report["revectorized"] = False

    report["enabled"] = True
    report["changed"] = changed
    report["needs_resample"] = bool(report["needs_resample"])
    return OcrGuardResult(image=out_image, svg=out_svg, report=report, changed=changed)


def rerank_priority(base_score: float, report: dict[str, Any] | None) -> float:
    """Lower candidate priority when OCR risk asked for resampling."""
    if not report or not report.get("needs_resample"):
        return float(base_score)
    scale = float(report.get("priority_scale") or _DEFAULT_PRIORITY_SCALE)
    return float(base_score) * max(0.0, min(1.0, scale))
