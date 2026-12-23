"""Deterministic PNG preprocessing that approximates official scoring step 3.

The Kaggle SVG Image Fidelity metric denoises the rendered PNG, suppresses
local texture, and emphasizes overall composition before aesthetic / VQA / OCR.
Official preprocessing includes a small random crop. This module keeps the same
defense ensemble (crop-resize, JPEG, median, FFT low-pass, bilateral) but uses a
centered crop so local scores stay reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class PreprocessConfig:
    """Configurable parameters for the official-style defense ensemble."""

    crop_percent: float = 0.03
    jpeg_quality_first: int = 95
    median_size: int = 9
    fft_cutoff: float = 0.5
    bilateral_d: int = 5
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    jpeg_quality_second: int = 92
    quantize_colors: int | None = None
    enable_crop_resize: bool = True
    enable_jpeg: bool = True
    enable_median: bool = True
    enable_fft_low_pass: bool = True
    enable_bilateral: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PREPROCESS_CONFIG = PreprocessConfig()


def _as_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image.copy()
    return image.convert("RGB")


def _odd_kernel(size: int) -> int:
    value = max(1, int(size))
    if value % 2 == 0:
        value += 1
    return value


def apply_center_crop_resize(image: Image.Image, crop_percent: float = 0.03) -> Image.Image:
    """Crop a fixed border and resize back, preserving composition."""
    width, height = image.size
    percent = max(0.0, min(0.4, float(crop_percent)))
    crop_w = int(width * percent)
    crop_h = int(height * percent)
    if crop_w <= 0 and crop_h <= 0:
        return image.copy()
    left = crop_w
    top = crop_h
    right = max(left + 1, width - crop_w)
    bottom = max(top + 1, height - crop_h)
    cropped = image.crop((left, top, right, bottom))
    return cropped.resize((width, height), Image.Resampling.BILINEAR)


def apply_jpeg_compression(image: Image.Image, quality: int = 92) -> Image.Image:
    """Round-trip through JPEG to suppress high-frequency pixel attacks."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded.load()
        return decoded.convert("RGB")


def apply_median_filter(image: Image.Image, size: int = 9) -> Image.Image:
    return image.filter(ImageFilter.MedianFilter(size=_odd_kernel(size)))


def apply_fft_low_pass(image: Image.Image, cutoff_frequency: float = 0.5) -> Image.Image:
    """Drop high-frequency energy so scoring focuses on coarse layout."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("FFT low-pass expects an RGB image")
    cutoff = max(0.0, min(1.0, float(cutoff_frequency)))
    result = np.zeros_like(array)
    rows, cols = array.shape[:2]
    crow, ccol = rows // 2, cols // 2
    radius = int(min(crow, ccol) * cutoff)
    yy, xx = np.ogrid[:rows, :cols]
    mask = (yy - crow) ** 2 + (xx - ccol) ** 2 <= radius * radius
    for channel in range(3):
        spectrum = np.fft.fftshift(np.fft.fft2(array[:, :, channel]))
        filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * mask))
        result[:, :, channel] = np.real(filtered)
    clipped = np.clip(result, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def apply_bilateral_filter(
    image: Image.Image,
    d: int = 5,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> Image.Image:
    array = np.asarray(image.convert("RGB"))
    filtered = cv2.bilateralFilter(
        array,
        int(d),
        float(sigma_color),
        float(sigma_space),
    )
    return Image.fromarray(filtered, mode="RGB")


def apply_color_quantize(image: Image.Image, colors: int) -> Image.Image:
    palette_size = max(2, min(256, int(colors)))
    quantized = image.convert("RGB").quantize(colors=palette_size, method=Image.Quantize.MEDIANCUT)
    return quantized.convert("RGB")


def preprocess_image(
    image: Image.Image,
    config: PreprocessConfig | None = None,
) -> Image.Image:
    """Denoise a rendered PNG and return a same-size RGB image.

    Parameters
    ----------
    image:
        PIL image produced by SVG rasterization.
    config:
        Optional overrides. Defaults follow the official metric ensemble,
        with a centered crop instead of a random crop.
    """
    settings = config or DEFAULT_PREPROCESS_CONFIG
    original_size = image.size
    processed = _as_rgb(image)

    if settings.enable_crop_resize:
        processed = apply_center_crop_resize(processed, settings.crop_percent)
    if settings.enable_jpeg:
        processed = apply_jpeg_compression(processed, settings.jpeg_quality_first)
    if settings.enable_median:
        processed = apply_median_filter(processed, settings.median_size)
    if settings.enable_fft_low_pass:
        processed = apply_fft_low_pass(processed, settings.fft_cutoff)
    if settings.enable_bilateral:
        processed = apply_bilateral_filter(
            processed,
            d=settings.bilateral_d,
            sigma_color=settings.bilateral_sigma_color,
            sigma_space=settings.bilateral_sigma_space,
        )
    if settings.quantize_colors:
        processed = apply_color_quantize(processed, settings.quantize_colors)
    if settings.enable_jpeg:
        processed = apply_jpeg_compression(processed, settings.jpeg_quality_second)

    processed = processed.convert("RGB")
    if processed.size != original_size:
        processed = processed.resize(original_size, Image.Resampling.BILINEAR)
    return processed
