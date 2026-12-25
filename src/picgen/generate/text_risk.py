"""Generation-time watermark / glyph risk. Never loads PaliGemma."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from picgen.eval.ocr import heuristic_detect_chars, ocr_penalty

_WATERMARK_PROBES = (
    "stock photo watermark in the corner",
    "username handle overlay",
    "website logo stamp",
    "copyright credit line",
)
_CLEAN_PROBE = "clean unmarked illustration with blank corners"
_TEXT_RISK_FLOOR = 0.18
_CORNER_FRACTION = 0.22


def _as_rgb_image(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    return Image.fromarray(array[..., :3].astype(np.uint8), mode="RGB")


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    return np.asarray(_as_rgb_image(image), dtype=np.uint8)


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, float(value))))


def _corner_band_risk(rgb: np.ndarray) -> float:
    """Score small high-contrast marks clustered in corners or the bottom band."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    if height < 16 or width < 16:
        return 0.0
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 140)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(edges, connectivity=8)
    if count <= 1:
        return 0.0

    corner_w = max(8, int(width * _CORNER_FRACTION))
    corner_h = max(8, int(height * _CORNER_FRACTION))
    bottom_top = int(height * 0.78)
    flagged = 0
    band_hits = 0
    for index in range(1, count):
        x, y, box_w, box_h, area = (int(v) for v in stats[index])
        if area < 8 or area > max(24, int(0.012 * height * width)):
            continue
        if box_h < 5 or box_w < 3:
            continue
        if box_h > height * 0.16 or box_w > width * 0.28:
            continue
        cx, cy = float(centroids[index][0]), float(centroids[index][1])
        in_corner = (
            (cx <= corner_w or cx >= width - corner_w)
            and (cy <= corner_h or cy >= height - corner_h)
        )
        in_bottom = cy >= bottom_top
        if not (in_corner or in_bottom):
            continue
        patch = gray[y : y + box_h, x : x + box_w]
        if patch.size == 0 or float(patch.std()) < 14.0:
            continue
        flagged += 1
        if in_bottom:
            band_hits += 1
    corner_score = min(1.0, flagged / 10.0)
    band_score = min(1.0, band_hits / 8.0)
    return _clip01(0.62 * corner_score + 0.38 * band_score)


def _glyph_line_risk(image: Image.Image) -> float:
    chars = int(heuristic_detect_chars(image) or 0)
    penalty = float(ocr_penalty(chars))
    if chars <= 0:
        return 0.0
    return _clip01(1.0 - penalty if chars > 4 else min(0.35, chars / 12.0))


def _clip_watermark_risk(
    image: Image.Image,
    description: str,
    weights_dir: str | None,
) -> float:
    try:
        from picgen.postprocess.metric_opt import clip_text_image_alignment
    except Exception:
        return 0.0

    clean = clip_text_image_alignment(image, _CLEAN_PROBE, weights_dir=weights_dir)
    if clean is None:
        return 0.0
    probe_scores = []
    for probe in _WATERMARK_PROBES:
        score = clip_text_image_alignment(image, probe, weights_dir=weights_dir)
        if score is not None:
            probe_scores.append(float(score))
    if not probe_scores:
        return 0.0
    watermark = max(probe_scores)
    subject = None
    prompt = (description or "").strip()
    if prompt:
        subject = clip_text_image_alignment(image, prompt, weights_dir=weights_dir)
    margin = watermark - float(clean)
    if subject is not None:
        margin = max(margin, watermark - float(subject))
    if margin <= 0.02:
        return 0.0
    return _clip01((margin - 0.02) / 0.18)


def estimate_generation_text_risk(
    image: Image.Image | np.ndarray | None,
    *,
    description: str = "",
    weights_dir: str | None = None,
    svg: str | None = None,
) -> dict[str, Any]:
    """Return a 0-1 watermark/glyph risk using CPU heuristics and optional CLIP."""
    report: dict[str, Any] = {
        "risk": 0.0,
        "glyph_risk": 0.0,
        "corner_risk": 0.0,
        "clip_risk": 0.0,
        "svg_risk": 0.0,
        "source": "heuristic",
    }
    svg_risk = 0.0
    if svg:
        try:
            from picgen.vectorize.artifacts import estimate_text_artifact_risk

            svg_risk = float(estimate_text_artifact_risk(svg) or 0.0)
        except Exception:
            svg_risk = 0.0

    if image is None:
        risk = 0.0 if svg_risk < _TEXT_RISK_FLOOR else _clip01(svg_risk)
        report.update({"risk": round(risk, 6), "svg_risk": round(float(svg_risk), 6)})
        return report

    pil = _as_rgb_image(image)
    rgb = _as_rgb_array(pil)
    glyph_risk = _glyph_line_risk(pil)
    corner_risk = _corner_band_risk(rgb)
    clip_risk = _clip_watermark_risk(pil, description, weights_dir)

    risk = _clip01(
        max(glyph_risk, corner_risk, clip_risk, svg_risk) * 0.72
        + (0.18 * glyph_risk + 0.18 * corner_risk + 0.22 * clip_risk + 0.18 * svg_risk)
    )
    if risk < _TEXT_RISK_FLOOR and max(glyph_risk, corner_risk, clip_risk, svg_risk) < _TEXT_RISK_FLOOR:
        risk = 0.0
    report.update(
        {
            "risk": round(risk, 6),
            "glyph_risk": round(glyph_risk, 6),
            "corner_risk": round(corner_risk, 6),
            "clip_risk": round(clip_risk, 6),
            "svg_risk": round(float(svg_risk), 6),
            "source": "clip_heuristic" if clip_risk > 0.0 else "heuristic",
        }
    )
    return report


DEFAULT_TEXT_RISK_PENALTY_STRENGTH = 0.35


def apply_text_risk_penalty(
    score: float,
    risk: float,
    *,
    strength: float = DEFAULT_TEXT_RISK_PENALTY_STRENGTH,
) -> float:
    """Downrank a candidate as watermark risk rises. Zero risk leaves the score unchanged.

    Callers opt in by invoking this helper. Strength 0 leaves the score unchanged.
    The default mix is intentionally mild so noisy CLIP/heuristic risk cannot
    slash a clean candidate the way an unconditional 0.92 hammer would.
    """
    value = float(score)
    hazard = _clip01(risk)
    if hazard <= 0.0:
        return value
    mix = max(0.0, min(1.0, float(strength)))
    if mix <= 0.0:
        return value
    return float(value * ((1.0 - mix) + mix * (1.0 - hazard)))
