"""Optional vtracer raster-to-SVG backend with an OpenCV fallback."""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Any

import numpy as np
from lxml import etree
from PIL import Image

from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg, sanitize_svg
from picgen.vectorize.quantize import ImageLike
from picgen.vectorize.to_svg import image_to_svg

LOGGER = logging.getLogger("picgen.vectorize.vtracer")

_DEFAULT_CANVAS = 384
_DEFAULT_BYTE_BUDGET = 9500
_HARD_MAX_BYTES = 10000
_SVG_NS = "http://www.w3.org/2000/svg"

# Compact settings that stay closer to the 10KB contest budget.
_VTRACER_ATTEMPTS: tuple[dict[str, Any], ...] = (
    {
        "mode": "polygon",
        "filter_speckle": 8,
        "max_colors": 8,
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


def trim_svg_to_budget(svg_code: str, byte_budget: int = _DEFAULT_BYTE_BUDGET) -> str:
    """Drop trailing drawable nodes until the document fits the byte budget."""
    budget = max(1, min(int(byte_budget), _HARD_MAX_BYTES))
    fragment = extract_svg_fragment(svg_code)
    if not fragment:
        return fragment
    if len(fragment.encode("utf-8")) <= budget:
        return fragment

    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    try:
        root = etree.fromstring(fragment.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return fragment

    if _local_name(root.tag) != "svg":
        return fragment

    def _serialize() -> str:
        cleaned = etree.tostring(root, encoding="unicode")
        if not cleaned.strip().startswith("<svg"):
            start = cleaned.find("<svg")
            cleaned = cleaned[start:] if start != -1 else cleaned
        return cleaned

    current = _serialize()
    # Prefer dropping later details first so large background shapes survive.
    while len(current.encode("utf-8")) > budget:
        children = [child for child in list(root) if _local_name(child.tag) != "defs"]
        if not children:
            break
        root.remove(children[-1])
        current = _serialize()
    return current


def _ensure_canvas_attrs(svg_code: str, canvas_size: int) -> str:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    try:
        root = etree.fromstring(svg_code.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError:
        return svg_code
    if _local_name(root.tag) != "svg":
        return svg_code
    if not (root.get("width") or "").strip():
        root.set("width", str(canvas_size))
    if not (root.get("height") or "").strip():
        root.set("height", str(canvas_size))
    if not (root.get("viewBox") or "").strip():
        root.set("viewBox", f"0 0 {canvas_size} {canvas_size}")
    if root.get("xmlns") is None and not str(root.tag).startswith("{"):
        root.set("xmlns", _SVG_NS)
    cleaned = etree.tostring(root, encoding="unicode")
    if not cleaned.strip().startswith("<svg"):
        start = cleaned.find("<svg")
        cleaned = cleaned[start:] if start != -1 else cleaned
    return cleaned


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
    budget = max(1, min(int(byte_budget), _HARD_MAX_BYTES))
    fragment = extract_svg_fragment(svg_code)
    prepared = _ensure_canvas_attrs(fragment, canvas_size) if fragment else fragment
    trimmed = trim_svg_to_budget(prepared, budget)
    sanitized = sanitize_svg(trimmed)
    if _fits_budget(sanitized, budget):
        return sanitized

    retrimmed = trim_svg_to_budget(sanitized, budget)
    ensured = ensure_valid_svg(retrimmed)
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
    budget = max(1, min(int(byte_budget), _HARD_MAX_BYTES))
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
        pil_image = _resize_canvas(_as_pil_rgb(image), canvas_size)
    except Exception:
        LOGGER.exception("failed to normalize raster for vtracer; falling back to OpenCV")
        return fallback()

    attempts = list(_VTRACER_ATTEMPTS)
    if kwargs:
        override = dict(_VTRACER_ATTEMPTS[0])
        override.update({key: value for key, value in kwargs.items() if value is not None})
        attempts.insert(0, override)

    last_error: Exception | None = None
    for settings in attempts:
        try:
            raw_svg = _convert_with_vtracer(vtracer, pil_image, settings)
            finalized = finalize_svg(raw_svg, byte_budget=budget, canvas_size=canvas_size)
            if _fits_budget(finalized, budget):
                LOGGER.info(
                    "vtracer conversion succeeded bytes=%s settings=%s",
                    len(finalized.encode("utf-8")),
                    settings.get("max_colors"),
                )
                return finalized
            LOGGER.info(
                "vtracer output missed constraints after sanitize; trying simpler settings"
            )
        except Exception as exc:  # noqa: BLE001 - any tracer failure should fall back
            last_error = exc
            LOGGER.exception("vtracer conversion failed; trying next settings or OpenCV fallback")

    if last_error is not None:
        LOGGER.warning("vtracer unavailable or failed (%s); falling back to OpenCV", last_error)
    else:
        LOGGER.warning("vtracer output stayed invalid after retries; falling back to OpenCV")
    return fallback()
