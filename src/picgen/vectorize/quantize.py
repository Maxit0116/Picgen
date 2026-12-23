"""Downsample and quantize raster images into a labeled palette."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from PIL import Image

RGB: TypeAlias = tuple[int, int, int]
ImageLike: TypeAlias = Image.Image | np.ndarray

_DEFAULT_WORKING_SIZE = 384
_KMEANS_ATTEMPTS = 4
_KMEANS_MAX_ITER = 25


def _as_uint8_rgb(image: ImageLike) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        rgb = array[..., :3].astype(np.float32)
        alpha = array[..., 3:4].astype(np.float32)
        if array.dtype != np.uint8:
            scale = 255.0 if float(np.nanmax(array)) <= 1.0 else 1.0
            rgb = rgb * scale
            alpha = alpha * scale
        alpha = np.clip(alpha / 255.0, 0.0, 1.0)
        array = rgb * alpha + 255.0 * (1.0 - alpha)
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected a grayscale, RGB, or RGBA image array")

    if array.dtype != np.uint8:
        values = array.astype(np.float32)
        if float(np.nanmax(values)) <= 1.0:
            values = values * 255.0
        array = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _as_rgb_tuple(values: np.ndarray) -> RGB:
    r, g, b = (int(v) for v in values)
    return (r, g, b)


def _resize_rgb(rgb: np.ndarray, working_size: int) -> np.ndarray:
    if working_size <= 0:
        raise ValueError("working_size must be positive")
    height, width = rgb.shape[:2]
    if height == working_size and width == working_size:
        return rgb
    resized = Image.fromarray(rgb).resize(
        (working_size, working_size),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8)


def _merge_duplicate_colors(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    unique: list[RGB] = []
    remap = np.empty(len(palette), dtype=np.int32)
    index_of: dict[RGB, int] = {}
    for old_index, color in enumerate(palette):
        if color not in index_of:
            index_of[color] = len(unique)
            unique.append(color)
        remap[old_index] = index_of[color]
    if len(unique) == len(palette):
        return labels, palette
    return remap[labels], unique


def _palette_from_unique(rgb: np.ndarray) -> tuple[np.ndarray, list[RGB]]:
    flat = rgb.reshape(-1, 3)
    colors, inverse = np.unique(flat, axis=0, return_inverse=True)
    palette = [_as_rgb_tuple(row) for row in colors]
    labels = np.asarray(inverse, dtype=np.int32).reshape(rgb.shape[:2])
    return labels, palette


def _kmeans_quantize(rgb: np.ndarray, n_colors: int) -> tuple[np.ndarray, list[RGB]]:
    import cv2

    pixels = rgb.reshape(-1, 3).astype(np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        _KMEANS_MAX_ITER,
        0.5,
    )
    _compactness, labels, centers = cv2.kmeans(
        pixels,
        n_colors,
        None,
        criteria,
        _KMEANS_ATTEMPTS,
        cv2.KMEANS_PP_CENTERS,
    )
    palette_arr = np.clip(np.rint(centers), 0, 255).astype(np.uint8)
    palette = [_as_rgb_tuple(row) for row in palette_arr]
    label_map = labels.reshape(rgb.shape[:2]).astype(np.int32)
    return _merge_duplicate_colors(label_map, palette)


def quantize_image(
    image: ImageLike,
    n_colors: int = 6,
    working_size: int = _DEFAULT_WORKING_SIZE,
) -> tuple[np.ndarray, list[RGB]]:
    """Resize and reduce an image to ``n_colors`` palette entries.

    Returns a 2-D integer label map of shape ``(working_size, working_size)``
    and the corresponding list of RGB triples.
    """
    if n_colors < 1:
        raise ValueError("n_colors must be at least 1")

    rgb = _resize_rgb(_as_uint8_rgb(image), working_size)
    unique = np.unique(rgb.reshape(-1, 3), axis=0)
    if unique.shape[0] <= n_colors:
        labels, palette = _palette_from_unique(rgb)
        return labels, palette

    cluster_count = min(n_colors, int(unique.shape[0]))
    if cluster_count == 1:
        mean = _as_rgb_tuple(np.rint(rgb.reshape(-1, 3).mean(axis=0)).astype(np.int32))
        labels = np.zeros(rgb.shape[:2], dtype=np.int32)
        return labels, [mean]

    return _kmeans_quantize(rgb, cluster_count)
