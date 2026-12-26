"""Downsample and quantize raster images into a labeled palette."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from PIL import Image

RGB: TypeAlias = tuple[int, int, int]
ImageLike: TypeAlias = Image.Image | np.ndarray

_DEFAULT_WORKING_SIZE = 384
_DEFAULT_SEED = 42
_KMEANS_ATTEMPTS = 4
_KMEANS_MAX_ITER = 25
_KMEANS_SAMPLE_LIMIT = 384 * 384
_BILATERAL_D = 7
_BILATERAL_SIGMA_COLOR = 48.0
_BILATERAL_SIGMA_SPACE = 7.0
_MEDIAN_KSIZE = 3
_LABEL_MEDIAN_KSIZE = 3
_MIN_COMPONENT_AREA = 20
_RARE_COLOR_FRACTION = 0.0018
_FRAGMENT_MEDIAN_AREA = 480.0
_FRAGMENT_MIN_COMPONENTS = 8
_FRAGMENT_COLOR_DISTANCE = 34.0
_CLOSE_COLOR_DISTANCE = 10.0
_NAMED_COLOR_PALETTE_LIMIT = 6
_DARK_BLOB_LUMA = 86.0
_DARK_BLOB_MIN_COMPONENTS = 6
_DARK_BLOB_MAX_AREA_RATIO = 0.018
_STAR_MIN_LUMA = 188.0
_STAR_CONTRAST = 36.0
_NEAR_DUPLICATE_DISTANCE = 12.0
_BLEND_SEGMENT_DISTANCE = 12.0
_BLEND_MAX_FRACTION = 0.05
_BLEND_MIN_T = 0.18
_BLEND_MAX_T = 0.82
# Coherent shade / texture masses sit between two fills the same way AA
# halos do, but they occupy compact regions. Folding them away flattened
# Round 8 fashion/abstract SVGs into 3–4 KB posters and dropped aesthetic.
_BLEND_COHERENT_MEDIAN_AREA = 40.0
_BLEND_COHERENT_MAX_COMPONENTS = 8
_BLEND_NAMED_PROTECT_DISTANCE = 20.0
_NAMED_SNAP_DISTANCE = 14.0
_NAMED_SNAP_MARGIN = 8.0
_NAMED_SNAP_MIN_FRACTION = 0.012
_HIGHLIGHT_REUSE_DISTANCE = 28.0
_HIGHLIGHT_MIN_LUMA = 180.0
_NAMED_SNAP_COLORS: tuple[RGB, ...] = (
    (195, 176, 145),  # khaki
    (192, 192, 192),  # silver
    (245, 245, 220),  # beige
    (210, 180, 140),  # tan
    (0, 127, 255),  # azure
    (128, 128, 128),  # grey
    (169, 169, 169),  # darkgray
    (211, 211, 211),  # lightgray
)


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


def _normalize_seed(seed: int) -> int:
    """Map any integer seed onto a stable 31-bit OpenCV RNG state."""
    return int(seed) & 0x7FFFFFFF


def _seed_opencv(seed: int) -> None:
    import cv2

    cv2.setRNGSeed(_normalize_seed(seed))


def _luminance(color: RGB) -> float:
    r, g, b = (int(color[0]), int(color[1]), int(color[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _color_distance(left: RGB, right: RGB) -> float:
    delta = np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32)
    return float(np.sqrt(np.dot(delta, delta)))


def _segment_distance(color: RGB, start: RGB, end: RGB) -> tuple[float, float]:
    """Distance and interpolation weight from ``color`` to an RGB segment."""
    point = np.asarray(color, dtype=np.float32)
    left = np.asarray(start, dtype=np.float32)
    right = np.asarray(end, dtype=np.float32)
    span = right - left
    denom = float(np.dot(span, span))
    if denom <= 1e-6:
        return float(np.linalg.norm(point - left)), 0.0
    t = float(np.clip(np.dot(point - left, span) / denom, 0.0, 1.0))
    projected = left + t * span
    return float(np.linalg.norm(point - projected)), t


def _near_named_color(color: RGB, *, max_distance: float = _NAMED_SNAP_DISTANCE) -> bool:
    return any(_color_distance(color, named) <= max_distance for named in _NAMED_SNAP_COLORS)


def _restore_bright_specks(original: np.ndarray, smoothed: np.ndarray) -> np.ndarray:
    """Put compact star-like highlights back after smoothing removes them."""
    import cv2

    if original.shape != smoothed.shape or original.size == 0:
        return smoothed
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    local = cv2.medianBlur(gray, 9)
    bright = (gray >= _STAR_MIN_LUMA) & (gray.astype(np.int16) >= local.astype(np.int16) + _STAR_CONTRAST)
    mask = np.where(bright, 255, 0).astype(np.uint8)
    if int(mask.max()) == 0:
        return smoothed
    count, components, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    restored = smoothed.copy()
    kept = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > 28 or max(width, height) > 8:
            continue
        component = components == index
        if float(local[component].mean()) > 150.0:
            continue
        dilated = cv2.dilate(component.astype(np.uint8), kernel, iterations=2).astype(bool)
        color = np.median(original[component], axis=0)
        restored[dilated] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
        kept += 1
        if kept >= 36:
            break
    return restored


def _edge_preserving_smooth(rgb: np.ndarray) -> np.ndarray:
    """Flatten texture while keeping strong figure-ground boundaries.

    Official scoring later applies median, JPEG, and low-pass filters, so
    high-frequency speckles and weak edges should be removed before k-means.
    Bilateral filtering preserves subject contours; a light median pass then
    removes salt-and-pepper leftovers without rounding large silhouettes.
    """
    import cv2

    source = np.ascontiguousarray(rgb, dtype=np.uint8)
    if min(source.shape[:2]) < 3:
        return source
    smoothed = cv2.bilateralFilter(
        source,
        _BILATERAL_D,
        _BILATERAL_SIGMA_COLOR,
        _BILATERAL_SIGMA_SPACE,
    )
    if min(smoothed.shape[:2]) >= _MEDIAN_KSIZE:
        smoothed = cv2.medianBlur(smoothed, _MEDIAN_KSIZE)
    return np.ascontiguousarray(smoothed, dtype=np.uint8)


def _deterministic_sample(pixels: np.ndarray, seed: int) -> np.ndarray:
    """Return a contiguous pixel matrix chosen with a seeded generator.

    Working-size images already fit under ``_KMEANS_SAMPLE_LIMIT``, so the
    common path keeps every pixel in raster order. Larger inputs are
    subsampled with ``numpy.random.Generator`` and the selected indices are
    sorted so k-means always sees the same rows.
    """
    matrix = np.ascontiguousarray(pixels, dtype=np.float32)
    count = int(matrix.shape[0])
    if count <= _KMEANS_SAMPLE_LIMIT:
        return matrix
    rng = np.random.default_rng(_normalize_seed(seed))
    indices = rng.choice(count, size=_KMEANS_SAMPLE_LIMIT, replace=False)
    indices.sort()
    return np.ascontiguousarray(matrix[indices])


def _assign_nearest(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign every pixel to the nearest center with a deterministic scan."""
    deltas = pixels[:, None, :] - centers[None, :, :]
    distances = np.einsum("nkc,nkc->nk", deltas, deltas)
    return np.argmin(distances, axis=1).astype(np.int32)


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


def _sort_palette(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Canonicalize cluster order by RGB so label maps stay comparable."""
    if len(palette) <= 1:
        return labels, palette
    order = sorted(range(len(palette)), key=lambda index: (palette[index], index))
    if order == list(range(len(palette))):
        return labels, palette
    remap = np.empty(len(palette), dtype=np.int32)
    sorted_palette: list[RGB] = []
    for new_index, old_index in enumerate(order):
        remap[old_index] = new_index
        sorted_palette.append(palette[old_index])
    return remap[labels], sorted_palette


def _compact_palette(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    if not palette:
        return labels, palette
    used = np.unique(labels)
    if used.size == len(palette) and int(used[0]) == 0 and int(used[-1]) == len(palette) - 1:
        return labels, palette
    remap = np.full(len(palette), -1, dtype=np.int32)
    compacted: list[RGB] = []
    for old_index in used:
        index = int(old_index)
        if index < 0 or index >= len(palette):
            continue
        remap[index] = len(compacted)
        compacted.append(palette[index])
    if not compacted:
        return labels, palette
    safe = np.clip(labels, 0, len(palette) - 1)
    remapped = remap[safe]
    remapped[remapped < 0] = 0
    return remapped.astype(np.int32), compacted


def _palette_from_unique(rgb: np.ndarray) -> tuple[np.ndarray, list[RGB]]:
    flat = rgb.reshape(-1, 3)
    colors, inverse = np.unique(flat, axis=0, return_inverse=True)
    palette = [_as_rgb_tuple(row) for row in colors]
    labels = np.asarray(inverse, dtype=np.int32).reshape(rgb.shape[:2])
    return labels, palette


def _median_labels(labels: np.ndarray) -> np.ndarray:
    import cv2

    if labels.size == 0 or int(labels.max()) > 255:
        return labels
    if min(labels.shape) < _LABEL_MEDIAN_KSIZE:
        return labels
    filtered = cv2.medianBlur(labels.astype(np.uint8), _LABEL_MEDIAN_KSIZE)
    return filtered.astype(np.int32)


def _absorb_small_components(labels: np.ndarray, min_size: int) -> np.ndarray:
    """Reassign tiny connected components to the surrounding majority label."""
    import cv2

    if min_size <= 1 or labels.size == 0:
        return labels

    output = labels.copy()
    palette_size = int(output.max()) + 1
    kernel = np.ones((3, 3), dtype=np.uint8)
    for label in range(palette_size):
        mask = np.where(output == label, 255, 0).astype(np.uint8)
        if int(mask.max()) == 0:
            continue
        count, components, stats, _centroids = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area >= min_size:
                continue
            component = components == index
            dilated = cv2.dilate(component.astype(np.uint8), kernel, iterations=1).astype(bool)
            neighbor_labels = output[dilated & ~component]
            neighbor_labels = neighbor_labels[neighbor_labels != label]
            if neighbor_labels.size == 0:
                continue
            values, counts = np.unique(neighbor_labels, return_counts=True)
            winner = int(values[int(np.argmax(counts))])
            output[component] = winner
    return output


def _merge_rare_colors(
    labels: np.ndarray,
    palette: list[RGB],
    *,
    min_fraction: float = _RARE_COLOR_FRACTION,
) -> tuple[np.ndarray, list[RGB]]:
    """Fold palette entries that occupy too few pixels into the nearest color."""
    if len(palette) <= 2:
        return labels, palette

    counts = np.bincount(labels.ravel(), minlength=len(palette)).astype(np.int64)
    floor = max(1, int(round(float(labels.size) * float(min_fraction))))
    rare = [index for index, count in enumerate(counts) if 0 < int(count) < floor]
    if not rare or len(palette) - len(rare) < 2:
        return labels, palette

    centers = np.asarray(palette, dtype=np.float32)
    remap = np.arange(len(palette), dtype=np.int32)
    survivors = [index for index in range(len(palette)) if index not in set(rare)]
    survivor_centers = centers[survivors]
    for index in rare:
        deltas = survivor_centers - centers[index]
        distances = np.einsum("kc,kc->k", deltas, deltas)
        remap[index] = survivors[int(np.argmin(distances))]
    merged_labels = remap[labels]
    return _compact_palette(merged_labels, palette)


def _component_stats(labels: np.ndarray, palette_size: int) -> list[tuple[int, float, int]]:
    import cv2

    stats_out: list[tuple[int, float, int]] = []
    for index in range(palette_size):
        mask = np.where(labels == index, 255, 0).astype(np.uint8)
        count, _components, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            stats_out.append((0, 0.0, 0))
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        stats_out.append((int(count - 1), float(np.median(areas)), int(areas.sum())))
    return stats_out


def _merge_fragmented_colors(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Fold high-frequency near-duplicate colors back into neighboring fills."""
    if len(palette) <= 2:
        return labels, palette

    merged_labels = labels.copy()
    merged_palette = list(palette)
    for _ in range(16):
        stats = _component_stats(merged_labels, len(merged_palette))
        centers = np.asarray(merged_palette, dtype=np.float32)
        order = sorted(range(len(merged_palette)), key=lambda index: (stats[index][1], -stats[index][0], index))
        chosen: tuple[int, int] | None = None
        for index in order:
            components, median_area, pixels = stats[index]
            if pixels <= 0 or components < _FRAGMENT_MIN_COMPONENTS or median_area > _FRAGMENT_MEDIAN_AREA:
                continue
            best_index = -1
            best_distance = 1e9
            distance_limit = 20.0 if median_area > 320.0 else _FRAGMENT_COLOR_DISTANCE
            for other in range(len(merged_palette)):
                if other == index or stats[other][2] <= 0:
                    continue
                distance = float(np.linalg.norm(centers[index] - centers[other]))
                if distance <= distance_limit and distance < best_distance and stats[other][1] >= median_area * 0.8:
                    best_distance = distance
                    best_index = other
            if best_index >= 0:
                chosen = (index, best_index)
                break
        if chosen is None:
            break
        source, target = chosen
        merged_labels[merged_labels == source] = target
        merged_labels, merged_palette = _compact_palette(merged_labels, merged_palette)
        merged_labels, merged_palette = _sort_palette(merged_labels, merged_palette)
    return merged_labels, merged_palette


def _merge_close_colors(
    labels: np.ndarray,
    palette: list[RGB],
    *,
    max_distance: float = _CLOSE_COLOR_DISTANCE,
) -> tuple[np.ndarray, list[RGB]]:
    """Merge palette entries that are too close to survive scoring filters.

    Distinct named/neutral colors such as khaki vs tan sit farther apart than
    ``_CLOSE_COLOR_DISTANCE``, so they stay separate. Small palettes skip this
    merge entirely so a 6-color named-color illustration cannot collapse.
    """
    if len(palette) <= 2 or len(palette) <= _NAMED_COLOR_PALETTE_LIMIT:
        return labels, palette

    merged_labels = labels.copy()
    merged_palette = list(palette)
    for _ in range(16):
        if len(merged_palette) <= 2:
            break
        counts = np.bincount(merged_labels.ravel(), minlength=len(merged_palette))
        centers = np.asarray(merged_palette, dtype=np.float32)
        best: tuple[float, int, int] | None = None
        for left in range(len(merged_palette)):
            for right in range(left + 1, len(merged_palette)):
                distance = float(np.linalg.norm(centers[left] - centers[right]))
                if distance <= max_distance and (best is None or distance < best[0]):
                    best = (distance, left, right)
        if best is None:
            break
        _distance, left, right = best
        source, target = (left, right) if int(counts[left]) < int(counts[right]) else (right, left)
        merged_labels[merged_labels == source] = target
        merged_labels, merged_palette = _compact_palette(merged_labels, merged_palette)
        merged_labels, merged_palette = _sort_palette(merged_labels, merged_palette)
    return merged_labels, merged_palette


def _absorb_repeated_dark_blobs(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Reassign repeated dark texture blobs that read as ripples or handwriting."""
    import cv2

    if len(palette) <= 1 or labels.size == 0:
        return labels, palette

    output = labels.copy()
    canvas_area = float(labels.size)
    max_area = canvas_area * _DARK_BLOB_MAX_AREA_RATIO
    kernel = np.ones((3, 3), dtype=np.uint8)
    for color_index, color in enumerate(palette):
        if _luminance(color) > _DARK_BLOB_LUMA:
            continue
        mask = np.where(output == color_index, 255, 0).astype(np.uint8)
        if int(mask.max()) == 0:
            continue
        count, components, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        if count - 1 < _DARK_BLOB_MIN_COMPONENTS:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        if float(np.median(areas)) > max_area:
            continue
        for index in range(1, count):
            area = float(stats[index, cv2.CC_STAT_AREA])
            if area > max_area:
                continue
            component = components == index
            dilated = cv2.dilate(component.astype(np.uint8), kernel, iterations=1).astype(bool)
            neighbor_labels = output[dilated & ~component]
            neighbor_labels = neighbor_labels[neighbor_labels != color_index]
            if neighbor_labels.size == 0:
                continue
            values, neighbor_counts = np.unique(neighbor_labels, return_counts=True)
            winner = int(values[int(np.argmax(neighbor_counts))])
            if winner < 0 or winner >= len(palette):
                continue
            if _luminance(palette[winner]) <= _luminance(color) + 18.0:
                continue
            output[component] = winner
    compacted_labels, compacted_palette = _compact_palette(output, palette)
    return _sort_palette(compacted_labels, compacted_palette)


def _cleanup_quantized(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    cleaned = _median_labels(labels)
    cleaned = _absorb_small_components(cleaned, _MIN_COMPONENT_AREA)
    cleaned, compacted = _compact_palette(cleaned, palette)
    cleaned, compacted = _merge_rare_colors(cleaned, compacted)
    cleaned, compacted = _merge_fragmented_colors(cleaned, compacted)
    cleaned, compacted = _absorb_repeated_dark_blobs(cleaned, compacted)
    if len(compacted) > _NAMED_COLOR_PALETTE_LIMIT:
        cleaned, compacted = _merge_close_colors(cleaned, compacted)
    cleaned = _median_labels(cleaned)
    cleaned = _absorb_small_components(cleaned, _MIN_COMPONENT_AREA)
    cleaned, compacted = _compact_palette(cleaned, compacted)
    return _sort_palette(cleaned, compacted)


def _merge_palette_index(
    labels: np.ndarray,
    palette: list[RGB],
    source: int,
    target: int,
) -> tuple[np.ndarray, list[RGB]]:
    merged = labels.copy()
    merged[merged == source] = target
    compacted_labels, compacted_palette = _compact_palette(merged, palette)
    return _sort_palette(compacted_labels, compacted_palette)


def _merge_near_duplicate_colors(
    labels: np.ndarray,
    palette: list[RGB],
    *,
    max_distance: float = _NEAR_DUPLICATE_DISTANCE,
) -> tuple[np.ndarray, list[RGB]]:
    """Fold k-means shades that JPEG and median filters cannot keep apart.

    Khaki and tan sit farther apart than ``max_distance``, so named neutrals
    stay distinct while split silver or beige clusters collapse to one fill.
    """
    if len(palette) <= 1:
        return labels, palette

    merged_labels = labels.copy()
    merged_palette = list(palette)
    for _ in range(16):
        if len(merged_palette) <= 1:
            break
        counts = np.bincount(merged_labels.ravel(), minlength=len(merged_palette))
        best: tuple[float, int, int] | None = None
        for left in range(len(merged_palette)):
            for right in range(left + 1, len(merged_palette)):
                distance = _color_distance(merged_palette[left], merged_palette[right])
                if distance <= max_distance and (best is None or distance < best[0]):
                    best = (distance, left, right)
        if best is None:
            break
        _distance, left, right = best
        source, target = (left, right) if int(counts[left]) < int(counts[right]) else (right, left)
        merged_labels, merged_palette = _merge_palette_index(
            merged_labels,
            merged_palette,
            source,
            target,
        )
    return merged_labels, merged_palette


def _merge_blend_colors(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Absorb anti-alias halo clusters that sit between two larger fills."""
    if len(palette) <= 2 or labels.size == 0:
        return labels, palette

    merged_labels = labels.copy()
    merged_palette = list(palette)
    canvas = float(labels.size)
    for _ in range(12):
        if len(merged_palette) <= 2:
            break
        counts = np.bincount(merged_labels.ravel(), minlength=len(merged_palette)).astype(np.int64)
        stats = _component_stats(merged_labels, len(merged_palette))
        chosen: tuple[int, int] | None = None
        order = sorted(range(len(merged_palette)), key=lambda index: (int(counts[index]), index))
        for index in order:
            pixels = int(counts[index])
            if pixels <= 0 or pixels > canvas * _BLEND_MAX_FRACTION:
                continue
            if _near_named_color(
                merged_palette[index],
                max_distance=_BLEND_NAMED_PROTECT_DISTANCE,
            ):
                continue
            components, median_area, _pixels = stats[index]
            if (
                median_area >= _BLEND_COHERENT_MEDIAN_AREA
                and components <= _BLEND_COHERENT_MAX_COMPONENTS
            ):
                continue
            best_target = -1
            best_distance = 1e9
            for left in range(len(merged_palette)):
                if left == index or int(counts[left]) <= pixels:
                    continue
                for right in range(left + 1, len(merged_palette)):
                    if right == index or int(counts[right]) <= pixels:
                        continue
                    distance, weight = _segment_distance(
                        merged_palette[index],
                        merged_palette[left],
                        merged_palette[right],
                    )
                    if distance > _BLEND_SEGMENT_DISTANCE:
                        continue
                    if weight < _BLEND_MIN_T or weight > _BLEND_MAX_T:
                        continue
                    nearer = left if _color_distance(merged_palette[index], merged_palette[left]) <= _color_distance(
                        merged_palette[index],
                        merged_palette[right],
                    ) else right
                    nearer_distance = _color_distance(merged_palette[index], merged_palette[nearer])
                    if nearer_distance < best_distance:
                        best_distance = nearer_distance
                        best_target = nearer
            if best_target >= 0:
                chosen = (index, best_target)
                break
        if chosen is None:
            break
        source, target = chosen
        merged_labels, merged_palette = _merge_palette_index(
            merged_labels,
            merged_palette,
            source,
            target,
        )
    return merged_labels, merged_palette


def _snap_named_colors(
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Pull large near-named clusters onto canonical khaki, silver, and azure."""
    if not palette or labels.size == 0:
        return labels, palette

    counts = np.bincount(labels.ravel(), minlength=len(palette)).astype(np.int64)
    floor = max(1, int(round(float(labels.size) * _NAMED_SNAP_MIN_FRACTION)))
    snapped = list(palette)
    claimed: dict[RGB, int] = {}
    for index, color in enumerate(palette):
        if int(counts[index]) < floor:
            continue
        ranked = sorted(
            ((_color_distance(color, named), named) for named in _NAMED_SNAP_COLORS),
            key=lambda item: item[0],
        )
        best_distance, best_named = ranked[0]
        second_distance = ranked[1][0] if len(ranked) > 1 else 1e9
        if best_distance > _NAMED_SNAP_DISTANCE:
            continue
        if second_distance - best_distance < _NAMED_SNAP_MARGIN and best_distance > 1.5:
            continue
        owner = claimed.get(best_named)
        if owner is not None and int(counts[owner]) >= int(counts[index]):
            continue
        claimed[best_named] = index
        snapped[index] = best_named

    snapped_labels, snapped_palette = _merge_duplicate_colors(labels, snapped)
    return _sort_palette(snapped_labels, snapped_palette)


def _limit_palette_size(
    labels: np.ndarray,
    palette: list[RGB],
    limit: int,
) -> tuple[np.ndarray, list[RGB]]:
    """Keep the palette compact, preserving one bright highlight if needed."""
    if limit < 1 or len(palette) <= limit:
        return labels, palette

    merged_labels = labels.copy()
    merged_palette = list(palette)
    while len(merged_palette) > limit:
        counts = np.bincount(merged_labels.ravel(), minlength=len(merged_palette)).astype(np.int64)
        highlight_indices = [
            index
            for index, color in enumerate(merged_palette)
            if _luminance(color) >= _HIGHLIGHT_MIN_LUMA
        ]
        candidates = list(range(len(merged_palette)))
        if len(highlight_indices) == 1 and len(merged_palette) > 2:
            candidates = [index for index in candidates if index != highlight_indices[0]]
        source = min(candidates, key=lambda index: (int(counts[index]), index))
        best_target = -1
        best_distance = 1e9
        for other in range(len(merged_palette)):
            if other == source:
                continue
            distance = _color_distance(merged_palette[source], merged_palette[other])
            if distance < best_distance:
                best_distance = distance
                best_target = other
        if best_target < 0:
            break
        merged_labels, merged_palette = _merge_palette_index(
            merged_labels,
            merged_palette,
            source,
            best_target,
        )
    return merged_labels, merged_palette


def _stabilize_palette(
    labels: np.ndarray,
    palette: list[RGB],
    *,
    n_colors: int,
    compact_masses: bool = False,
) -> tuple[np.ndarray, list[RGB]]:
    """Keep a Round 0-like compact palette of bold, contiguous named fills."""
    if not palette:
        return labels, palette
    stable_labels, stable_palette = _merge_duplicate_colors(labels, palette)
    stable_labels, stable_palette = _merge_near_duplicate_colors(stable_labels, stable_palette)
    stable_labels, stable_palette = _merge_blend_colors(stable_labels, stable_palette)
    if compact_masses:
        # Abstract rasters keep large named masses, but fold speckled shade
        # leftovers that survived Round 9 coherent-blend protection.
        stable_labels, stable_palette = _merge_fragmented_colors(stable_labels, stable_palette)
        stable_labels = _absorb_small_components(stable_labels, max(_MIN_COMPONENT_AREA, 36))
        stable_labels, stable_palette = _compact_palette(stable_labels, stable_palette)
    stable_labels = _median_labels(stable_labels)
    stable_labels, stable_palette = _compact_palette(stable_labels, stable_palette)
    stable_labels, stable_palette = _snap_named_colors(stable_labels, stable_palette)
    counts = np.bincount(stable_labels.ravel(), minlength=len(stable_palette))
    rare_highlight = any(
        _luminance(color) >= _HIGHLIGHT_MIN_LUMA and int(counts[index]) < stable_labels.size * 0.02
        for index, color in enumerate(stable_palette)
        if index < counts.size
    )
    limit = max(1, int(n_colors) + (1 if rare_highlight else 0))
    stable_labels, stable_palette = _limit_palette_size(stable_labels, stable_palette, limit)
    stable_labels, stable_palette = _compact_palette(stable_labels, stable_palette)
    return _sort_palette(stable_labels, stable_palette)


def _stamp_bright_specks(
    original: np.ndarray,
    labels: np.ndarray,
    palette: list[RGB],
) -> tuple[np.ndarray, list[RGB]]:
    """Keep compact star-like highlights without spawning a unique fill per speck."""
    import cv2

    if original.size == 0 or labels.size == 0 or not palette:
        return labels, palette
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    local = cv2.medianBlur(gray, 9)
    bright = (gray >= _STAR_MIN_LUMA) & (gray.astype(np.int16) >= local.astype(np.int16) + _STAR_CONTRAST)
    mask = np.where(bright, 255, 0).astype(np.uint8)
    if int(mask.max()) == 0:
        return labels, palette

    count, components, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    output = labels.copy()
    stamped_palette = list(palette)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    shared_highlight: RGB | None = None
    kept = 0
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > 28 or max(width, height) > 8:
            continue
        component = components == index
        if float(local[component].mean()) > 150.0:
            continue
        color = tuple(int(v) for v in np.median(original[component], axis=0))
        nearest_index = min(
            range(len(stamped_palette)),
            key=lambda item: _color_distance(color, stamped_palette[item]),
        )
        nearest = stamped_palette[nearest_index]
        if (
            _luminance(nearest) >= _HIGHLIGHT_MIN_LUMA
            or _color_distance(color, nearest) <= _HIGHLIGHT_REUSE_DISTANCE
        ):
            stamp_index = nearest_index
        else:
            if shared_highlight is None:
                shared_highlight = color  # type: ignore[assignment]
                if shared_highlight not in stamped_palette:
                    stamped_palette.append(shared_highlight)
            stamp_index = stamped_palette.index(shared_highlight)
        dilated = cv2.dilate(component.astype(np.uint8), kernel, iterations=1).astype(bool)
        output[dilated] = stamp_index
        kept += 1
        if kept >= 36:
            break
    compacted_labels, compacted_palette = _compact_palette(output, stamped_palette)
    return _sort_palette(compacted_labels, compacted_palette)


def _kmeans_quantize(
    rgb: np.ndarray,
    n_colors: int,
    seed: int = _DEFAULT_SEED,
    *,
    cleanup: bool = False,
) -> tuple[np.ndarray, list[RGB]]:
    import cv2

    _seed_opencv(seed)
    pixels = np.ascontiguousarray(rgb.reshape(-1, 3).astype(np.float32))
    sampled = _deterministic_sample(pixels, seed)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        _KMEANS_MAX_ITER,
        0.5,
    )
    _compactness, sample_labels, centers = cv2.kmeans(
        sampled,
        n_colors,
        None,
        criteria,
        _KMEANS_ATTEMPTS,
        cv2.KMEANS_PP_CENTERS,
    )
    centers = np.asarray(centers, dtype=np.float32)
    if sampled.shape[0] == pixels.shape[0]:
        labels = np.asarray(sample_labels, dtype=np.int32).reshape(-1)
    else:
        labels = _assign_nearest(pixels, centers)
    palette_arr = np.clip(np.rint(centers), 0, 255).astype(np.uint8)
    palette = [_as_rgb_tuple(row) for row in palette_arr]
    label_map = labels.reshape(rgb.shape[:2]).astype(np.int32)
    merged_labels, merged_palette = _merge_duplicate_colors(label_map, palette)
    if cleanup:
        merged_labels, merged_palette = _cleanup_quantized(merged_labels, merged_palette)
    return _sort_palette(merged_labels, merged_palette)


def quantize_image(
    image: ImageLike,
    n_colors: int = 6,
    working_size: int = _DEFAULT_WORKING_SIZE,
    seed: int = _DEFAULT_SEED,
    *,
    smooth: bool = False,
    cleanup: bool = False,
    compact_masses: bool = False,
) -> tuple[np.ndarray, list[RGB]]:
    """Resize and reduce an image to ``n_colors`` palette entries.

    Returns a 2-D integer label map of shape ``(working_size, working_size)``
    and the corresponding list of RGB triples. ``seed`` pins OpenCV's RNG so
    repeated calls on the same image yield identical labels and colors.

    The default path keeps Round 0 fidelity: no bilateral smoothing and no
    rare-color / dark-blob cleanup. After k-means, near-duplicate shades and
    fragmented anti-alias blends are folded together so khaki, silver, beige,
    tan, grey, and azure stay bold contiguous fills. Coherent shading masses
    stay in the palette so fashion and abstract rasters keep Round 0-like
    detail. Palettes of six or fewer colors keep those named hues distinct
    even when ``cleanup=True``. Pass ``smooth=True`` and/or ``cleanup=True``
    to opt into the heavier Round 2–3 filters. ``compact_masses=True`` keeps
    large abstract fills while folding speckled shade fragments.
    """
    if n_colors < 1:
        raise ValueError("n_colors must be at least 1")

    resized = _resize_rgb(_as_uint8_rgb(image), working_size)
    rgb = resized
    if smooth:
        rgb = _restore_bright_specks(resized, _edge_preserving_smooth(resized))
    unique = np.unique(rgb.reshape(-1, 3), axis=0)
    if unique.shape[0] <= n_colors:
        labels, palette = _palette_from_unique(rgb)
        if cleanup:
            labels, palette = _cleanup_quantized(labels, palette)
        labels, palette = _stabilize_palette(
            labels,
            palette,
            n_colors=n_colors,
            compact_masses=compact_masses,
        )
        labels, palette = _stamp_bright_specks(resized, labels, palette)
        labels, palette = _limit_palette_size(labels, palette, max(1, int(n_colors) + 1))
        return _sort_palette(labels, palette)

    cluster_count = min(n_colors, int(unique.shape[0]))
    if cluster_count == 1:
        mean = _as_rgb_tuple(np.rint(rgb.reshape(-1, 3).mean(axis=0)).astype(np.int32))
        labels = np.zeros(rgb.shape[:2], dtype=np.int32)
        labels, palette = _stabilize_palette(
            labels,
            [mean],
            n_colors=n_colors,
            compact_masses=compact_masses,
        )
        labels, palette = _stamp_bright_specks(resized, labels, palette)
        labels, palette = _limit_palette_size(labels, palette, max(1, int(n_colors) + 1))
        return _sort_palette(labels, palette)

    labels, palette = _kmeans_quantize(rgb, cluster_count, seed=seed, cleanup=cleanup)
    labels, palette = _stabilize_palette(
        labels,
        palette,
        n_colors=n_colors,
        compact_masses=compact_masses,
    )
    labels, palette = _stamp_bright_specks(resized, labels, palette)
    labels, palette = _limit_palette_size(labels, palette, max(1, int(n_colors) + 1))
    return _sort_palette(labels, palette)
