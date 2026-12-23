"""CLIP aesthetic scoring with a deterministic image-stat proxy fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir

AESTHETIC_WEIGHT_NAMES = (
    "sac+logos+ava1-l14-linearMSE.pth",
    "sac+logos+ava1-l14-linearMSE",
    "aesthetic.pth",
    "aesthetic_predictor.pth",
    "improved-aesthetic-predictor.pth",
)

CLIP_DIR_NAMES = (
    "clip-vit-large-patch14",
    "openai/clip-vit-large-patch14",
    "clip-vit-large-patch14-336",
    "clip",
    "openai-clip-vit-large-patch14",
)

_MODEL_CACHE: dict[str, Any] = {}


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        return array[..., :3].astype(np.float32)
    rgb = image.convert("RGB")
    return np.asarray(rgb, dtype=np.float32)


def _candidate_roots(weights_dir: str | Path | None = None) -> list[Path]:
    roots: list[Path] = []
    resolved = resolve_weights_dir(weights_dir)
    roots.append(resolved)
    env_path = os.environ.get("PICGEN_WEIGHTS")
    if env_path:
        roots.append(Path(env_path).expanduser().resolve())
    local = Path(__file__).resolve().parents[3] / "weights"
    roots.append(local)
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        unique.append(root)
    return unique


def find_aesthetic_weights(weights_dir: str | Path | None = None) -> Path | None:
    for root in _candidate_roots(weights_dir):
        if not root.exists():
            continue
        for name in AESTHETIC_WEIGHT_NAMES:
            direct = root / name
            if direct.is_file():
                return direct
            nested = root / "aesthetic" / name
            if nested.is_file():
                return nested
            improved = root / "improved-aesthetic-predictor" / name
            if improved.is_file():
                return improved
        for path in root.rglob("*.pth"):
            lowered = path.name.lower()
            if "aesthetic" in lowered or "linearMSE".lower() in lowered or "ava1" in lowered:
                return path
    return None


def find_clip_dir(weights_dir: str | Path | None = None) -> Path | None:
    for root in _candidate_roots(weights_dir):
        if not root.exists():
            continue
        candidates = [root / name for name in CLIP_DIR_NAMES]
        candidates.append(root)
        for candidate in candidates:
            if _looks_like_clip_dir(candidate):
                return candidate
        if root.is_dir():
            for child in root.iterdir():
                if child.is_dir() and _looks_like_clip_dir(child):
                    return child
    return None


def _looks_like_clip_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(
        (path / name).exists()
        for name in ("pytorch_model.bin", "model.safetensors", "model.safetensors.index.json")
    )
    has_processor = (path / "preprocessor_config.json").exists() or (path / "processor_config.json").exists()
    return has_config and has_weights and has_processor


def missing_aesthetic_models(weights_dir: str | Path | None = None) -> list[str]:
    missing: list[str] = []
    if find_clip_dir(weights_dir) is None:
        missing.append("clip-vit-large-patch14")
    if find_aesthetic_weights(weights_dir) is None:
        missing.append("sac+logos+ava1-l14-linearMSE")
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        missing.append("torch/transformers")
    return missing


def proxy_aesthetic_score(image: Image.Image | np.ndarray) -> float:
    """Cheap 0-1 aesthetic proxy from colorfulness, contrast, and simplicity."""
    rgb = _as_rgb_array(image)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    contrast = float(luminance.std())
    quantized = (rgb / 32.0).astype(np.int32)
    packed = quantized[..., 0] * 64 + quantized[..., 1] * 8 + quantized[..., 2]
    unique_colors = int(np.unique(packed).size)
    simplicity = 1.0 - min(unique_colors / 48.0, 1.0)

    color_term = _clip01(colorfulness / 80.0)
    contrast_term = _clip01(contrast / 70.0)
    # Prefer images that are colorful and contrasted without becoming noisy.
    score = 0.40 * color_term + 0.35 * contrast_term + 0.25 * simplicity
    # Mild penalty for near-empty canvases.
    if contrast < 4.0 and colorfulness < 4.0:
        score *= 0.45
    return round(_clip01(score), 6)


def _build_predictor(torch_mod: Any, input_size: int, state_dict: dict[str, Any]):
    nn = torch_mod.nn
    keys = list(state_dict)
    linear_only = keys == ["weight", "bias"] or set(keys) <= {"weight", "bias"}

    class LinearAesthetic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(input_size, 1)

        def forward(self, x):  # noqa: ANN001
            return self.linear(x)

    class MLPAesthetic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_size, 1024),
                nn.Dropout(0.2),
                nn.Linear(1024, 128),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.Dropout(0.1),
                nn.Linear(64, 16),
                nn.Linear(16, 1),
            )

        def forward(self, x):  # noqa: ANN001
            return self.layers(x)

    if linear_only:
        model = LinearAesthetic()
        remapped = {"linear.weight": state_dict["weight"], "linear.bias": state_dict["bias"]}
        model.load_state_dict(remapped)
        return model

    model = MLPAesthetic()
    cleaned = {}
    for key, value in state_dict.items():
        name = key[7:] if key.startswith("module.") else key
        cleaned[name] = value
    model.load_state_dict(cleaned, strict=False)
    return model


def _load_clip_aesthetic(weights_dir: str | Path | None = None):
    cache_key = str(resolve_weights_dir(weights_dir))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    enable_offline_mode()
    clip_dir = find_clip_dir(weights_dir)
    aesthetic_path = find_aesthetic_weights(weights_dir)
    if clip_dir is None or aesthetic_path is None:
        _MODEL_CACHE[cache_key] = None
        return None

    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        _MODEL_CACHE[cache_key] = None
        return None

    try:
        processor = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
        clip_model = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True)
        clip_model.eval()
        payload = torch.load(aesthetic_path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise ValueError("Aesthetic weights are not a state dict")
        first_weight = next(
            tensor for key, tensor in payload.items() if str(key).endswith("weight")
        )
        input_size = int(first_weight.shape[-1])
        predictor = _build_predictor(torch, input_size, payload)
        predictor.eval()
        bundle = {
            "torch": torch,
            "processor": processor,
            "clip_model": clip_model,
            "predictor": predictor,
        }
        _MODEL_CACHE[cache_key] = bundle
        return bundle
    except Exception:
        _MODEL_CACHE[cache_key] = None
        return None


def model_aesthetic_score(
    image: Image.Image,
    weights_dir: str | Path | None = None,
) -> float | None:
    bundle = _load_clip_aesthetic(weights_dir)
    if bundle is None:
        return None
    torch = bundle["torch"]
    processor = bundle["processor"]
    clip_model = bundle["clip_model"]
    predictor = bundle["predictor"]
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        raw = predictor(features.float()).reshape(-1)[0].item()
    scaled = raw / 10.0 if raw > 1.5 else raw
    return round(_clip01(float(scaled)), 6)


def score_aesthetic(
    image: Image.Image | np.ndarray,
    weights_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return a 0-1 aesthetic score and whether it came from CLIP or the proxy."""
    missing = missing_aesthetic_models(weights_dir)
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(_as_rgb_array(image).astype(np.uint8))
    model_score = None
    if not missing:
        model_score = model_aesthetic_score(pil_image, weights_dir=weights_dir)
    if model_score is not None:
        return {
            "score": model_score,
            "source": "clip",
            "missing_models": [],
        }
    return {
        "score": proxy_aesthetic_score(pil_image),
        "source": "proxy",
        "missing_models": missing,
    }
