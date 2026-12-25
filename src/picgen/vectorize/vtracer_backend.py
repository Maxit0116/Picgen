"""Optional vtracer raster-to-SVG backend with an OpenCV fallback."""

from __future__ import annotations

import logging
import re
from io import BytesIO
from typing import Any

import numpy as np
from lxml import etree
from PIL import Image

from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg, sanitize_svg
from picgen.vectorize.quantize import ImageLike
from picgen.vectorize.artifacts import estimate_text_artifact_risk, suppress_text_overlays
from picgen.vectorize.to_svg import compact_hex_color, compact_path_d, image_to_svg

LOGGER = logging.getLogger("picgen.vectorize.vtracer")

_DEFAULT_CANVAS = 384
_HARD_MAX_BYTES = 10000
_DEFAULT_BYTE_BUDGET = 10000
_TARGET_BYTES = 9000
_TARGET_LOW_BYTES = 7800
_TARGET_HIGH_BYTES = 9600
_SVG_NS = "http://www.w3.org/2000/svg"
_COLOR_ATTRS = ("fill", "stroke", "stop-color", "flood-color", "lighting-color", "color")
_WHITESPACE_RE = re.compile(r">\s+<")

# Search from richer traces toward coarser ones so leftover budget can be filled.
_VTRACER_ATTEMPTS: tuple[dict[str, Any], ...] = (
    {
        "mode": "polygon",
        "filter_speckle": 6,
        "max_colors": 10,
        "path_precision": 1,
        "optimize": 2,
        "simplify": 1.0,
        "color_precision": 6,
    },
    {
        "mode": "polygon",
        "filter_speckle": 8,
        "max_colors": 8,
        "path_precision": 1,
        "optimize": 2,
        "simplify": 1.2,
        "color_precision": 6,
    },
    {
        "mode": "polygon",
        "filter_speckle": 8,
        "max_colors": 7,
        "path_precision": 1,
        "optimize": 2,
        "simplify": 1.5,
        "color_precision": 6,
    },
    {
        "mode": "polygon",
        "filter_speckle": 12,
        "max_colors": 6,
        "path_precision": 1,
        "optimize": 2,
        "simplify": 2.0,
        "color_precision": 5,
    },
    {
        "mode": "polygon",
        "filter_speckle": 16,
        "max_colors": 4,
        "path_precision": 0,
        "optimize": 2,
        "simplify": 2.5,
        "color_precision": 4,
    },
)


def vtracer_available() -> bool:
    """Return True when the optional vtracer package can be imported."""
    return _import_vtracer() is not None


def _import_vtracer() -> Any | None:
    try:
        import vtracer
    except ImportError:
        return None
    return vtracer


def _as_pil_rgb(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        rgba = Image.fromarray(array.astype(np.uint8), mode="RGBA")
        return rgba.convert("RGB")
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected a grayscale, RGB, or RGBA image array")

    if array.dtype != np.uint8:
        peak = float(np.nanmax(array)) if array.size else 0.0
        scale = 255.0 if peak <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _resize_canvas(image: Image.Image, canvas_size: int) -> Image.Image:
    if canvas_size <= 0:
        raise ValueError("canvas_size must be positive")
    if image.size == (canvas_size, canvas_size):
        return image
    return image.resize((canvas_size, canvas_size), Image.Resampling.BOX)


def _smooth_for_trace(image: Image.Image) -> Image.Image:
    """Apply the same edge-preserving cleanup used by the OpenCV quantizer."""
    import cv2

    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if min(array.shape[:2]) < 3:
        return image
    smoothed = cv2.bilateralFilter(array, 7, 48.0, 7.0)
    smoothed = cv2.medianBlur(smoothed, 3)
    from picgen.vectorize.quantize import _restore_bright_specks

    restored = _restore_bright_specks(array, smoothed)
    cleaned = suppress_text_overlays(restored)
    return Image.fromarray(cleaned, mode="RGB")


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _local_name(tag: str) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}")[-1]


def extract_svg_fragment(svg_code: str) -> str:
    """Return the first <svg>...</svg> fragment, or the original string."""
    if not isinstance(svg_code, str):
        return ""
    lowered = svg_code.lower()
    start = lowered.find("<svg")
    end = lowered.rfind("</svg>")
    if start == -1 or end == -1 or end < start:
        return svg_code.strip()
    return svg_code[start : end + len("</svg>")].strip()


def _parse_svg(svg_code: str) -> etree._Element | None:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    try:
        root = etree.fromstring(svg_code.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return None
    if _local_name(root.tag) != "svg":
        return None
    return root


def _serialize_svg(root: etree._Element) -> str:
    cleaned = etree.tostring(root, encoding="unicode")
    if not cleaned.strip().startswith("<svg"):
        start = cleaned.find("<svg")
        cleaned = cleaned[start:] if start != -1 else cleaned
    return _WHITESPACE_RE.sub("><", cleaned.strip())


def _strip_text_nodes(root: etree._Element) -> None:
    if root.text is not None and not root.text.strip():
        root.text = None
    if root.tail is not None and not root.tail.strip():
        root.tail = None
    for child in list(root):
        _strip_text_nodes(child)


def _compact_color_attributes(element: etree._Element) -> None:
    for attr in _COLOR_ATTRS:
        value = element.get(attr)
        if value:
            element.set(attr, compact_hex_color(value))


def _merge_consecutive_paths(root: etree._Element) -> None:
    children = list(root)
    index = 0
    while index < len(children) - 1:
        current = children[index]
        nxt = children[index + 1]
        if _local_name(current.tag) != "path" or _local_name(nxt.tag) != "path":
            index += 1
            continue
        same_fill = (current.get("fill") or "") == (nxt.get("fill") or "")
        same_rule = (current.get("fill-rule") or "") == (nxt.get("fill-rule") or "")
        current_d = (current.get("d") or "").strip()
        next_d = (nxt.get("d") or "").strip()
        if same_fill and same_rule and current_d and next_d:
            current.set("d", current_d + next_d)
            root.remove(nxt)
            children = list(root)
            continue
        index += 1


def compact_svg_markup(svg_code: str) -> str:
    """Minify colors, path data, whitespace, and consecutive same-fill paths."""
    fragment = extract_svg_fragment(svg_code)
    if not fragment:
        return fragment
    root = _parse_svg(fragment)
    if root is None:
        return fragment

    _strip_text_nodes(root)
    for element in root.iter():
        _compact_color_attributes(element)
        if _local_name(element.tag) == "path":
            path_d = element.get("d")
            if path_d:
                compacted = compact_path_d(path_d)
                if compacted:
                    element.set("d", compacted)
        for attr in list(element.attrib):
            if attr.split("}")[-1] in {"class", "style", "version"}:
                del element.attrib[attr]
    _merge_consecutive_paths(root)
    return _serialize_svg(root)


def _hard_budget(byte_budget: int) -> int:
    return max(1, min(int(byte_budget), _HARD_MAX_BYTES))


def _budget_window(byte_budget: int) -> tuple[int, int, int]:
    hard = _hard_budget(byte_budget)
    if hard >= _TARGET_HIGH_BYTES:
        return hard, _TARGET_LOW_BYTES, _TARGET_BYTES
    target = max(1, min(hard, int(round(hard * 0.82))))
    low = max(1, min(target, int(round(hard * 0.70))))
    return hard, low, target


def _is_better_candidate(
    size: int,
    best_size: int | None,
    *,
    low: int,
    target: int,
    hard: int,
    risk: float = 0.0,
    best_risk: float = 0.0,
) -> bool:
    if size > hard:
        return False
    if best_size is None:
        return True
    high = min(hard, _TARGET_HIGH_BYTES) if hard >= _TARGET_HIGH_BYTES else hard
    size_in_window = low <= size <= high
    best_in_window = low <= best_size <= high
    if abs(risk - best_risk) >= 0.08:
        if size_in_window == best_in_window or (size <= hard and best_size <= hard):
            if risk != best_risk and abs(size - best_size) <= 900:
                return risk < best_risk
    if size_in_window != best_in_window:
        return size_in_window
    if not size_in_window:
        if size < low and best_size < low:
            return size > best_size
        if size > high and best_size > high:
            return size < best_size
        return size_in_window
    size_delta = abs(size - target)
    best_delta = abs(best_size - target)
    if size_delta != best_delta:
        return size_delta < best_delta
    return risk < best_risk


def trim_svg_to_budget(svg_code: str, byte_budget: int = _DEFAULT_BYTE_BUDGET) -> str:
    """Drop trailing drawable nodes until the document fits the byte budget."""
    budget = _hard_budget(byte_budget)
    fragment = extract_svg_fragment(svg_code)
    if not fragment:
        return fragment
    compacted = compact_svg_markup(fragment)
    candidate = compacted if compacted else fragment
    if len(candidate.encode("utf-8")) <= budget:
        return candidate

    root = _parse_svg(candidate)
    if root is None:
        return candidate

    current = _serialize_svg(root)
    # Prefer dropping later details first so large background shapes survive.
    while len(current.encode("utf-8")) > budget:
        children = [child for child in list(root) if _local_name(child.tag) != "defs"]
        if not children:
            break
        root.remove(children[-1])
        current = compact_svg_markup(_serialize_svg(root))
        if not current:
            current = _serialize_svg(root)
    return current


def _ensure_canvas_attrs(svg_code: str, canvas_size: int) -> str:
    root = _parse_svg(svg_code)
    if root is None:
        return svg_code
    if not (root.get("width") or "").strip():
        root.set("width", str(canvas_size))
    if not (root.get("height") or "").strip():
        root.set("height", str(canvas_size))
    if not (root.get("viewBox") or "").strip():
        root.set("viewBox", f"0 0 {canvas_size} {canvas_size}")
    if root.get("xmlns") is None and not str(root.tag).startswith("{"):
        root.set("xmlns", _SVG_NS)
    return _serialize_svg(root)


def _fits_budget(svg_code: str, byte_budget: int) -> bool:
    constraints = SVGConstraints()
    encoded = svg_code.encode("utf-8")
    return (
        constraints.is_valid(svg_code)
        and len(encoded) <= min(int(byte_budget), _HARD_MAX_BYTES)
        and len(encoded) <= _HARD_MAX_BYTES
    )


def finalize_svg(
    svg_code: str,
    *,
    byte_budget: int = _DEFAULT_BYTE_BUDGET,
    canvas_size: int = _DEFAULT_CANVAS,
) -> str:
    """Sanitize, clip to the byte budget, and return a constraint-valid SVG."""
    budget = _hard_budget(byte_budget)
    fragment = extract_svg_fragment(svg_code)
    prepared = _ensure_canvas_attrs(fragment, canvas_size) if fragment else fragment
    compacted = compact_svg_markup(prepared) if prepared else prepared
    trimmed = trim_svg_to_budget(compacted, budget)
    sanitized = sanitize_svg(trimmed)
    compacted_sanitized = compact_svg_markup(sanitized)
    if _fits_budget(compacted_sanitized, budget):
        return compacted_sanitized
    if _fits_budget(sanitized, budget):
        return sanitized

    retrimmed = trim_svg_to_budget(sanitized, budget)
    ensured = ensure_valid_svg(retrimmed)
    compacted_ensured = compact_svg_markup(ensured)
    if _fits_budget(compacted_ensured, budget):
        return compacted_ensured
    if _fits_budget(ensured, budget):
        return ensured
    return ensured if SVGConstraints().is_valid(ensured) else sanitize_svg("")


def _legacy_kwargs(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "colormode": "color",
        "hierarchical": "stacked",
        "mode": settings.get("mode", "polygon"),
        "filter_speckle": settings.get("filter_speckle", 8),
        "color_precision": settings.get("color_precision", 6),
        "layer_difference": 16,
        "corner_threshold": 60,
        "length_threshold": 4.0,
        "max_iterations": 10,
        "splice_threshold": 45,
        "path_precision": settings.get("path_precision", 1),
    }


def _convert_with_vtracer(vtracer: Any, image: Image.Image, settings: dict[str, Any]) -> str:
    png = _png_bytes(image)
    if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_bytes"):
        config_kwargs = {
            key: value
            for key, value in settings.items()
            if key
            in {
                "mode",
                "filter_speckle",
                "max_colors",
                "path_precision",
                "optimize",
                "simplify",
                "color_precision",
                "hierarchical",
            }
        }
        config = vtracer.Config(**config_kwargs)
        svg = vtracer.convert_bytes(png, config=config)
        return svg if isinstance(svg, str) else str(svg)

    if hasattr(vtracer, "convert_raw_image_to_svg"):
        svg = vtracer.convert_raw_image_to_svg(png, img_format="png", **_legacy_kwargs(settings))
        return svg if isinstance(svg, str) else str(svg)

    if hasattr(vtracer, "convert_pixels_to_svg"):
        rgba = image.convert("RGBA")
        pixels = list(rgba.getdata())
        svg = vtracer.convert_pixels_to_svg(pixels, rgba.size, **_legacy_kwargs(settings))
        return svg if isinstance(svg, str) else str(svg)

    raise RuntimeError("Installed vtracer package does not expose a supported conversion API")


def _opencv_fallback(
    image: ImageLike,
    *,
    byte_budget: int,
    canvas_size: int,
    n_colors: int,
) -> str:
    return image_to_svg(
        image,
        n_colors=n_colors,
        max_bytes=min(int(byte_budget), _HARD_MAX_BYTES),
        canvas_size=canvas_size,
    )


def image_to_svg_vtracer(
    image: ImageLike,
    byte_budget: int = _DEFAULT_BYTE_BUDGET,
    canvas_size: int = _DEFAULT_CANVAS,
    n_colors: int = 6,
    **kwargs: Any,
) -> str:
    """Convert a raster image to SVG with vtracer, or fall back to OpenCV.

    Missing vtracer, conversion errors, and constraint failures all degrade to
    the existing OpenCV ``image_to_svg`` backend instead of raising.
    """
    budget, low, target = _budget_window(byte_budget)
    fallback = lambda: _opencv_fallback(  # noqa: E731 - local fallback keeps call sites tidy
        image,
        byte_budget=budget,
        canvas_size=canvas_size,
        n_colors=n_colors,
    )

    vtracer = _import_vtracer()
    if vtracer is None:
        LOGGER.info("vtracer is not installed; falling back to OpenCV image_to_svg")
        return fallback()

    try:
        pil_image = _smooth_for_trace(_resize_canvas(_as_pil_rgb(image), canvas_size))
    except Exception:
        LOGGER.exception("failed to normalize raster for vtracer; falling back to OpenCV")
        return fallback()

    attempts = list(_VTRACER_ATTEMPTS)
    if kwargs:
        override = dict(_VTRACER_ATTEMPTS[0])
        override.update({key: value for key, value in kwargs.items() if value is not None})
        attempts.insert(0, override)

    last_error: Exception | None = None
    best_svg: str | None = None
    best_size: int | None = None
    best_risk = 1.0
    for settings in attempts:
        try:
            raw_svg = _convert_with_vtracer(vtracer, pil_image, settings)
            finalized = finalize_svg(raw_svg, byte_budget=budget, canvas_size=canvas_size)
            if not _fits_budget(finalized, budget):
                LOGGER.info(
                    "vtracer output missed constraints after sanitize; trying simpler settings"
                )
                continue
            size = len(finalized.encode("utf-8"))
            risk = estimate_text_artifact_risk(finalized)
            if _is_better_candidate(
                size,
                best_size,
                low=low,
                target=target,
                hard=budget,
                risk=risk,
                best_risk=best_risk,
            ):
                best_svg, best_size, best_risk = finalized, size, risk
            LOGGER.info(
                "vtracer conversion candidate bytes=%s settings=%s",
                size,
                settings.get("max_colors"),
            )
        except Exception as exc:  # noqa: BLE001 - any tracer failure should fall back
            last_error = exc
            LOGGER.exception("vtracer conversion failed; trying next settings or OpenCV fallback")

    if best_svg is not None:
        return best_svg

    if last_error is not None:
        LOGGER.warning("vtracer unavailable or failed (%s); falling back to OpenCV", last_error)
    else:
        LOGGER.warning("vtracer output stayed invalid after retries; falling back to OpenCV")
    return fallback()
