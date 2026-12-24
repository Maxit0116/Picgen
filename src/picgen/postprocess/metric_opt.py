"""Switchable Phase 11 metric optimization (F-MET-01..04)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageEnhance, ImageFilter

from picgen.eval.ocr import detect_text
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard, assess_ocr_risk
from picgen.svg.constraints import SVGConstraints
from picgen.svg.render import svg_to_png
from picgen.svg.sanitize import ensure_valid_svg

_PATH_TOKEN = re.compile(r"[MmLlHhVvZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_DEFAULT_MIN_AREA_RATIO = 0.0012
_MAX_SVG_BYTES = 10000


@dataclass(frozen=True)
class MetricOptConfig:
    """Phase 11 switches. Defaults keep the module a strict no-op."""

    enabled: bool = False
    ocr_suppression: bool = False
    aesthetic_cleanup: bool = False
    rerank_weight_ocr: float = 0.0
    min_shape_area_ratio: float = _DEFAULT_MIN_AREA_RATIO
    ocr_guard: OcrGuardConfig | None = None
    weights_dir: str | None = None
    raster_enhance: bool = False
    enhance_contrast: float = 1.08
    enhance_saturation: float = 1.05
    enhance_figure_ground: float = 0.12
    enhance_edge_clarity: float = 0.16
    enhance_clahe_clip: float = 1.5


@dataclass
class MetricOptResult:
    svg: str
    changed: bool = False
    stats: dict[str, Any] = field(default_factory=dict)


def _local_name(tag: str) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}")[-1]


def _svg_bytes(svg: str) -> int:
    return len(svg.encode("utf-8"))


def _count_drawables(svg: str) -> int:
    try:
        root = etree.fromstring(svg.encode("utf-8"))
    except etree.XMLSyntaxError:
        return 0
    names = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
    return sum(1 for element in root.iter() if _local_name(element.tag) in names)


def _ocr_snapshot(svg: str, weights_dir: str | None = None) -> dict[str, Any]:
    try:
        image = svg_to_png(svg, validate=False)
        detection = detect_text(image, weights_dir=weights_dir)
        return {
            "ocr_chars": int(detection.get("detected_chars") or 0),
            "ocr_penalty": float(detection.get("penalty") or 0.0),
            "ocr_source": detection.get("source") or "proxy",
        }
    except Exception:
        return {"ocr_chars": 0, "ocr_penalty": 0.0, "ocr_source": "none"}


def _base_stats(svg: str, weights_dir: str | None = None) -> dict[str, Any]:
    snapshot = _ocr_snapshot(svg, weights_dir=weights_dir)
    snapshot["svg_bytes"] = _svg_bytes(svg)
    snapshot["drawable_count"] = _count_drawables(svg)
    snapshot["constraints_ok"] = SVGConstraints().is_valid(svg)
    return snapshot


def apply_ocr_rerank_weight(
    base_score: float,
    ocr_penalty: float,
    weight: float,
) -> float:
    """Blend OCR penalty into a candidate score. Weight 0 leaves the score unchanged."""
    score = float(base_score)
    mix = max(0.0, float(weight))
    if mix <= 0.0:
        return score
    penalty = max(0.0, min(1.0, float(ocr_penalty)))
    clamped = min(mix, 1.0)
    factor = (1.0 - clamped) + clamped * penalty
    if mix > 1.0:
        factor *= penalty ** (mix - 1.0)
    return score * factor


def _parse_path_bbox(d_attr: str) -> tuple[float, float, float, float] | None:
    tokens = _PATH_TOKEN.findall(d_attr or "")
    if not tokens:
        return None
    index = 0
    command = "M"
    cx = cy = 0.0
    start_x = start_y = 0.0
    xs: list[float] = []
    ys: list[float] = []

    def _read_number() -> float | None:
        nonlocal index
        if index >= len(tokens):
            return None
        token = tokens[index]
        if re.fullmatch(r"[MmLlHhVvZz]", token):
            return None
        index += 1
        return float(token)

    while index < len(tokens):
        token = tokens[index]
        if re.fullmatch(r"[MmLlHhVvZz]", token):
            command = token
            index += 1
            if command in {"Z", "z"}:
                cx, cy = start_x, start_y
                continue
        relative = command.islower()
        op = command.upper()
        if op == "M":
            x = _read_number()
            y = _read_number()
            if x is None or y is None:
                break
            cx = cx + x if relative else x
            cy = cy + y if relative else y
            start_x, start_y = cx, cy
            xs.append(cx)
            ys.append(cy)
            command = "l" if relative else "L"
        elif op == "L":
            x = _read_number()
            y = _read_number()
            if x is None or y is None:
                break
            cx = cx + x if relative else x
            cy = cy + y if relative else y
            xs.append(cx)
            ys.append(cy)
        elif op == "H":
            x = _read_number()
            if x is None:
                break
            cx = cx + x if relative else x
            xs.append(cx)
            ys.append(cy)
        elif op == "V":
            y = _read_number()
            if y is None:
                break
            cy = cy + y if relative else y
            xs.append(cx)
            ys.append(cy)
        else:
            break
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _element_bbox(element: etree._Element) -> tuple[float, float, float, float] | None:
    tag = _local_name(element.tag)
    try:
        if tag == "path":
            return _parse_path_bbox(element.get("d") or "")
        if tag == "rect":
            x = float(element.get("x") or 0.0)
            y = float(element.get("y") or 0.0)
            w = float(element.get("width") or 0.0)
            h = float(element.get("height") or 0.0)
            return x, y, x + w, y + h
        if tag == "circle":
            cx = float(element.get("cx") or 0.0)
            cy = float(element.get("cy") or 0.0)
            r = float(element.get("r") or 0.0)
            return cx - r, cy - r, cx + r, cy + r
        if tag == "ellipse":
            cx = float(element.get("cx") or 0.0)
            cy = float(element.get("cy") or 0.0)
            rx = float(element.get("rx") or 0.0)
            ry = float(element.get("ry") or 0.0)
            return cx - rx, cy - ry, cx + rx, cy + ry
        if tag in {"polygon", "polyline"}:
            raw = (element.get("points") or "").replace(",", " ")
            nums = [float(part) for part in raw.split() if part]
            if len(nums) < 4:
                return None
            xs = nums[0::2]
            ys = nums[1::2]
            return min(xs), min(ys), max(xs), max(ys)
        if tag == "line":
            x1 = float(element.get("x1") or 0.0)
            y1 = float(element.get("y1") or 0.0)
            x2 = float(element.get("x2") or 0.0)
            y2 = float(element.get("y2") or 0.0)
            return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    except ValueError:
        return None
    return None


def _bbox_area(bbox: tuple[float, float, float, float] | None) -> float:
    if bbox is None:
        return 0.0
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _canvas_size(root: etree._Element) -> float:
    view_box = (root.get("viewBox") or "").replace(",", " ").split()
    if len(view_box) == 4:
        try:
            return max(float(view_box[2]), float(view_box[3]), 1.0)
        except ValueError:
            pass
    try:
        return max(float(root.get("width") or 384), float(root.get("height") or 384), 1.0)
    except ValueError:
        return 384.0


def _is_background_rect(element: etree._Element, canvas: float) -> bool:
    if _local_name(element.tag) != "rect":
        return False
    bbox = _element_bbox(element)
    if bbox is None:
        return False
    x0, y0, x1, y1 = bbox
    return x0 <= 2 and y0 <= 2 and x1 >= canvas - 3 and y1 >= canvas - 3


def aesthetic_cleanup_svg(
    svg: str,
    *,
    min_shape_area_ratio: float = _DEFAULT_MIN_AREA_RATIO,
    max_bytes: int = _MAX_SVG_BYTES,
) -> str:
    """Drop tiny noise shapes, keep the subject and canvas fill, stay legal."""
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
        root = etree.fromstring(svg.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return ensure_valid_svg(svg)

    if _local_name(root.tag) != "svg":
        return ensure_valid_svg(svg)

    canvas = _canvas_size(root)
    canvas_area = canvas * canvas
    min_area = max(4.0, float(min_shape_area_ratio) * canvas_area)
    draw_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}

    for element in list(root.iter()):
        tag = _local_name(element.tag)
        if tag not in draw_tags:
            continue
        if _is_background_rect(element, canvas):
            continue
        area = _bbox_area(_element_bbox(element))
        if 0.0 < area < min_area:
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)

    cleaned = etree.tostring(root, encoding="unicode")
    cleaned = ensure_valid_svg(cleaned)
    if _svg_bytes(cleaned) <= max_bytes and SVGConstraints().is_valid(cleaned):
        return _trim_to_budget(cleaned, max_bytes=max_bytes)
    return _trim_to_budget(ensure_valid_svg(svg), max_bytes=max_bytes)


def _trim_to_budget(svg: str, max_bytes: int = _MAX_SVG_BYTES) -> str:
    if _svg_bytes(svg) <= max_bytes and SVGConstraints().is_valid(svg):
        return svg
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
        root = etree.fromstring(svg.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return ensure_valid_svg(svg)

    canvas = _canvas_size(root)
    draw_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line"}
    candidates: list[tuple[float, etree._Element]] = []
    for element in root.iter():
        if _local_name(element.tag) not in draw_tags:
            continue
        if _is_background_rect(element, canvas):
            continue
        candidates.append((_bbox_area(_element_bbox(element)), element))
    candidates.sort(key=lambda item: item[0])

    current = svg
    for _area, element in candidates:
        if _svg_bytes(current) <= max_bytes and SVGConstraints().is_valid(current):
            return current
        parent = element.getparent()
        if parent is None:
            continue
        parent.remove(element)
        current = ensure_valid_svg(etree.tostring(root, encoding="unicode"))
    return ensure_valid_svg(current)


def _as_rgb_image(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    return Image.fromarray(array[..., :3].astype(np.uint8), mode="RGB")


def _clip_enhance_amount(value: float, lo: float, hi: float, default: float) -> float:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, amount))


def _border_median_color(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    border = np.concatenate(
        [
            rgb[0, :, :],
            rgb[-1, :, :],
            rgb[1:-1, 0, :],
            rgb[1:-1, -1, :],
        ],
        axis=0,
    )
    if border.size == 0:
        return np.median(rgb.reshape(-1, 3), axis=0)
    return np.median(border, axis=0)


def _separate_figure_ground(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Gently lift subject contrast and calm background texture.

    The official preprocess median / JPEG / crop stack washes out weak
    figure-ground structure. A mild, large-scale separation survives that
    ensemble without introducing letter-sized speckles.
    """
    amount = _clip_enhance_amount(strength, 0.0, 0.45, 0.0)
    if amount <= 0.0:
        return rgb
    background = _border_median_color(rgb).astype(np.float32)
    pixels = rgb.astype(np.float32)
    delta = np.linalg.norm(pixels - background, axis=2)
    scale = float(np.percentile(delta, 85)) or 1.0
    mask = np.clip(delta / scale, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=3.0)
    mask = mask[..., None]
    lifted = pixels + amount * 28.0 * (pixels - background) * mask
    calmed = pixels * (1.0 - 0.35 * amount) + background * (0.35 * amount)
    mixed = lifted * mask + calmed * (1.0 - mask)
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def _apply_clahe(rgb: np.ndarray, clip_limit: float) -> np.ndarray:
    clip = _clip_enhance_amount(clip_limit, 0.0, 3.0, 0.0)
    if clip <= 0.0:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness, chroma_a, chroma_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(1.0, clip), tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    merged = cv2.merge((lightness, chroma_a, chroma_b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _mild_unsharp(image: Image.Image, amount: float) -> Image.Image:
    strength = _clip_enhance_amount(amount, 0.0, 0.6, 0.0)
    if strength <= 0.0:
        return image
    blurred = image.filter(ImageFilter.GaussianBlur(radius=1.05))
    src = np.asarray(image, dtype=np.float32)
    base = np.asarray(blurred, dtype=np.float32)
    sharpened = src + strength * (src - base)
    return Image.fromarray(np.clip(np.rint(sharpened), 0, 255).astype(np.uint8), mode="RGB")


def enhance_raster_for_metrics(
    image: Any,
    config: MetricOptConfig | None = None,
) -> Image.Image:
    """Apply gentle pre-vectorization aesthetic / preprocess-robust enhancement.

    Defaults stay conservative: contrast, saturation, figure-ground separation,
    and edge clarity are small enough to survive official resize / JPEG /
    median / FFT preprocessing without creating text-like high-frequency marks.
    When ``config`` is omitted or ``raster_enhance`` is False, the RGB image is
    returned unchanged.
    """
    rgb_image = _as_rgb_image(image)
    cfg = config or MetricOptConfig()
    if not cfg.enabled or not cfg.raster_enhance:
        return rgb_image

    array = np.asarray(rgb_image, dtype=np.uint8)
    array = _separate_figure_ground(array, cfg.enhance_figure_ground)
    array = _apply_clahe(array, cfg.enhance_clahe_clip)
    enhanced = Image.fromarray(array, mode="RGB")

    contrast = _clip_enhance_amount(cfg.enhance_contrast, 0.85, 1.25, 1.08)
    saturation = _clip_enhance_amount(cfg.enhance_saturation, 0.85, 1.25, 1.05)
    if abs(contrast - 1.0) > 1e-6:
        enhanced = ImageEnhance.Contrast(enhanced).enhance(contrast)
    if abs(saturation - 1.0) > 1e-6:
        enhanced = ImageEnhance.Color(enhanced).enhance(saturation)
    enhanced = _mild_unsharp(enhanced, cfg.enhance_edge_clarity)
    return enhanced.convert("RGB")


def apply_metric_opt(
    svg: str,
    config: MetricOptConfig | None = None,
    *,
    image: Any = None,
    description: str = "",
    collect_ocr: bool = True,
) -> MetricOptResult:
    """Apply optional OCR suppression, raster enhancement, and aesthetic cleanup.

    When ``config.enabled`` is False (the default), this is a strict no-op and
    returns the original SVG string unchanged.
    """
    cfg = config or MetricOptConfig()
    original = svg if isinstance(svg, str) else ""
    if not cfg.enabled:
        stats = {
            "enabled": False,
            "noop": True,
            "changed": False,
            "applied": [],
            "svg_bytes": _svg_bytes(original),
        }
        return MetricOptResult(svg=original, changed=False, stats=stats)

    before = _base_stats(original, weights_dir=cfg.weights_dir) if collect_ocr else {
        "svg_bytes": _svg_bytes(original),
        "drawable_count": _count_drawables(original),
        "constraints_ok": SVGConstraints().is_valid(original),
    }
    current = original
    applied: list[str] = []
    ocr_report: dict[str, Any] | None = None
    working_image = image

    if cfg.raster_enhance and image is not None:
        enhanced = enhance_raster_for_metrics(image, cfg)
        from picgen.vectorize import image_to_svg

        current = ensure_valid_svg(image_to_svg(enhanced))
        working_image = enhanced
        applied.append("raster_enhance")

    if cfg.ocr_suppression:
        guard_cfg = cfg.ocr_guard or OcrGuardConfig(
            enabled=True,
            strategy="suppress",
            revectorize=True,
            weights_dir=cfg.weights_dir,
        )
        source: Any = working_image if working_image is not None else current
        guarded = apply_ocr_guard(source, guard_cfg)
        ocr_report = guarded.report
        if guarded.changed and guarded.svg:
            current = guarded.svg
            applied.append("ocr_suppression")
        elif guarded.changed and guarded.image is not None:
            from picgen.vectorize import image_to_svg

            current = ensure_valid_svg(image_to_svg(guarded.image))
            applied.append("ocr_suppression")

    if cfg.aesthetic_cleanup:
        cleaned = aesthetic_cleanup_svg(
            current,
            min_shape_area_ratio=cfg.min_shape_area_ratio,
        )
        if cleaned != current:
            applied.append("aesthetic_cleanup")
        current = cleaned

    current = ensure_valid_svg(current)
    if _svg_bytes(current) > _MAX_SVG_BYTES or not SVGConstraints().is_valid(current):
        current = ensure_valid_svg(original)

    after = _base_stats(current, weights_dir=cfg.weights_dir) if collect_ocr else {
        "svg_bytes": _svg_bytes(current),
        "drawable_count": _count_drawables(current),
        "constraints_ok": SVGConstraints().is_valid(current),
    }
    stats = {
        "enabled": True,
        "noop": False,
        "changed": current != original,
        "applied": applied,
        "before": before,
        "after": after,
        "delta": {
            "svg_bytes": int(after.get("svg_bytes", 0) - before.get("svg_bytes", 0)),
            "ocr_chars": int(after.get("ocr_chars", 0) - before.get("ocr_chars", 0))
            if collect_ocr
            else 0,
            "drawable_count": int(after.get("drawable_count", 0) - before.get("drawable_count", 0)),
        },
        "ocr_suppression": bool(cfg.ocr_suppression),
        "aesthetic_cleanup": bool(cfg.aesthetic_cleanup),
        "raster_enhance": bool(cfg.raster_enhance),
        "rerank_weight_ocr": float(cfg.rerank_weight_ocr),
        "ocr_report": ocr_report,
        "description": description,
    }
    return MetricOptResult(svg=current, changed=current != original, stats=stats)


def inspect_metric_opt_ocr(svg: str, config: MetricOptConfig | None = None) -> dict[str, Any]:
    """Return OCR risk for a candidate SVG, used by rerank even without rewriting."""
    cfg = config or MetricOptConfig()
    guard_cfg = cfg.ocr_guard or OcrGuardConfig(enabled=True, weights_dir=cfg.weights_dir)
    return assess_ocr_risk(svg, guard_cfg)
