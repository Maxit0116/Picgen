"""OCR detection and the official-style exponential text penalty."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from picgen.eval.paligemma_loader import PALIGEMMA_CACHE as _OCR_CACHE
from picgen.eval.paligemma_loader import load_paligemma, prepare_model_inputs, release_paligemma, unload_paligemma
from picgen.eval.paligemma_mount import discover_paligemma_under
from picgen.runtime.offline import candidate_weight_roots, paligemma_disabled

LOGGER = logging.getLogger("picgen.eval.ocr")

PALIGEMMA_DIR_NAMES = (
    "paligemma2-10b-mix-448",
    "paligemma-2-10b-mix-448",
    "paligemma2",
    "paligemma",
    "google/paligemma-2/transformers/paligemma2-10b-mix-448",
    "google/paligemma-2/transformers/paligemma2-10b-mix-448/1",
    "paligemma-2/transformers/paligemma2-10b-mix-448/1",
    "models/google/paligemma-2/transformers/paligemma2-10b-mix-448/1",
)


def ocr_penalty(detected_chars: int, free_chars: int = 4) -> float:
    """Return 1.0 for up to `free_chars` glyphs, then an exponential penalty."""
    count = max(0, int(detected_chars))
    if count <= free_chars:
        return 1.0
    return float(min(1.0, math.exp(-count + free_chars)))


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        return array[..., :3].astype(np.uint8)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _looks_like_vlm_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    return has_config and has_weights


def find_paligemma_dir(weights_dir: str | Path | None = None) -> Path | None:
    for root in candidate_weight_roots(weights_dir):
        if not root.exists():
            continue
        for name in PALIGEMMA_DIR_NAMES:
            candidate = root / name
            if _looks_like_vlm_dir(candidate):
                return candidate
        if _looks_like_vlm_dir(root) and "paligemma" in root.name.lower():
            return root
        if root.is_dir():
            for child in root.iterdir():
                if child.is_dir() and "paligemma" in child.name.lower() and _looks_like_vlm_dir(child):
                    return child
        nested = discover_paligemma_under(root)
        if nested is not None:
            return nested
    return None


def missing_ocr_models(weights_dir: str | Path | None = None) -> list[str]:
    missing: list[str] = []
    if paligemma_disabled() or find_paligemma_dir(weights_dir) is None:
        missing.append("paligemma2-10b-mix-448")
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        missing.append("torch/transformers")
    return missing


def heuristic_detect_chars(image: Image.Image | np.ndarray) -> int:
    """Estimate glyph count from horizontal runs of letter-sized blobs.

    Isolated illustration details are ignored. A proxy hit requires a text-like
    line so local ranking stays usable until PaliGemma OCR weights are present.
    """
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

    if len(boxes) < 4:
        return 0

    boxes.sort(key=lambda item: (item[1] // 8, item[0]))
    detected = 0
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
            detected += len(run)
        index = run[-1] + 1 if len(run) > 1 else index + 1

    return int(detected)


def heuristic_detect_text(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """CPU glyph heuristic that never loads PaliGemma. Used for generation-time rerank."""
    detected_chars = heuristic_detect_chars(image)
    return {
        "detected_chars": detected_chars,
        "text": "",
        "penalty": ocr_penalty(detected_chars),
        "source": "heuristic",
        "missing_models": [],
    }


def _load_paligemma(weights_dir: str | Path | None = None):
    return load_paligemma(weights_dir)


def paligemma_ocr_text(
    image: Image.Image,
    weights_dir: str | Path | None = None,
) -> str | None:
    bundle = _load_paligemma(weights_dir)
    if bundle is None:
        return None
    torch = bundle["torch"]
    processor = bundle["processor"]
    model = bundle["model"]
    try:
        rgb = image.convert("RGB")
        inputs = processor(text="ocr\n", images=rgb, return_tensors="pt")
        inputs = prepare_model_inputs(inputs, model, torch, dtype=bundle.get("dtype"))
        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        token_ids = outputs[0][input_len:]
        if hasattr(token_ids, "detach"):
            token_ids = token_ids.detach()
        if hasattr(token_ids, "cpu"):
            token_ids = token_ids.cpu()
        decoded = processor.decode(token_ids, skip_special_tokens=True)
        return decoded
    except Exception:
        LOGGER.exception("PaliGemma OCR inference failed; falling back to proxy scores")
        return None


def detect_text(
    image: Image.Image | np.ndarray,
    weights_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Detect text locally. Falls back to a glyph-blob heuristic."""
    missing = missing_ocr_models(weights_dir)
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(_as_rgb_array(image))
    if not missing:
        decoded = paligemma_ocr_text(pil_image, weights_dir=weights_dir)
        if decoded is not None:
            detected_chars = len(decoded)
            return {
                "detected_chars": detected_chars,
                "text": decoded,
                "penalty": ocr_penalty(detected_chars),
                "source": "paligemma",
                "missing_models": [],
            }

    detected_chars = heuristic_detect_chars(pil_image)
    return {
        "detected_chars": detected_chars,
        "text": "",
        "penalty": ocr_penalty(detected_chars),
        "source": "proxy",
        "missing_models": missing,
    }
