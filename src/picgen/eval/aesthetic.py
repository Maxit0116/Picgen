"""CLIP aesthetic scoring with a deterministic image-stat proxy fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from picgen.runtime.device import detect_device
from picgen.runtime.offline import candidate_weight_roots, enable_offline_mode, resolve_weights_dir

LOGGER = logging.getLogger("picgen.eval.aesthetic")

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
_MISSING_CACHE: dict[str, list[str]] = {}
_TEXT_FEATURE_CACHE: dict[tuple[str, str], Any] = {}


def clear_text_feature_cache() -> None:
    """Drop cached CLIP text embeddings so a long predict loop cannot retain them."""
    _TEXT_FEATURE_CACHE.clear()
_AESTHETIC_SCAN_MAX_DEPTH = 3
_AESTHETIC_SCAN_MAX_FILES = 256
_HUGE_WEIGHT_ROOTS = {Path("/kaggle/input")}
CLIP_TEXT_MAX_LENGTH = 77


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


def _is_huge_weight_root(root: Path) -> bool:
    try:
        resolved = root.expanduser().resolve()
    except OSError:
        resolved = root
    if resolved in _HUGE_WEIGHT_ROOTS or root in _HUGE_WEIGHT_ROOTS:
        return True
    return False


def _iter_bounded_pth_files(root: Path) -> list[Path]:
    """Yield ``*.pth`` files without an unbounded rglob over huge mounts."""
    if _is_huge_weight_root(root):
        return []
    matches: list[Path] = []
    try:
        root_resolved = root.expanduser().resolve()
    except OSError:
        root_resolved = root
    try:
        for dirpath, dirnames, filenames in os.walk(root_resolved):
            current = Path(dirpath)
            try:
                relative = current.relative_to(root_resolved)
                depth = 0 if str(relative) == "." else len(relative.parts)
            except ValueError:
                depth = 0
            if depth >= _AESTHETIC_SCAN_MAX_DEPTH:
                dirnames[:] = []
            for name in filenames:
                if not name.endswith(".pth"):
                    continue
                matches.append(current / name)
                if len(matches) >= _AESTHETIC_SCAN_MAX_FILES:
                    return matches
    except OSError:
        return matches
    return matches


def find_aesthetic_weights(weights_dir: str | Path | None = None) -> Path | None:
    for root in candidate_weight_roots(weights_dir):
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
        for path in _iter_bounded_pth_files(root):
            lowered = path.name.lower()
            if "aesthetic" in lowered or "linearMSE".lower() in lowered or "ava1" in lowered:
                return path
    return None


def find_clip_dir(weights_dir: str | Path | None = None) -> Path | None:
    for root in candidate_weight_roots(weights_dir):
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

    def _check_incompatible(result: Any, *, context: str) -> None:
        missing = list(getattr(result, "missing_keys", None) or [])
        unexpected = list(getattr(result, "unexpected_keys", None) or [])
        if missing or unexpected:
            LOGGER.warning(
                "Aesthetic predictor %s state_dict mismatch missing=%s unexpected=%s",
                context,
                missing,
                unexpected,
            )
            raise ValueError(
                f"Aesthetic predictor {context} weights mismatch: "
                f"missing={missing} unexpected={unexpected}"
            )

    if linear_only:
        model = LinearAesthetic()
        remapped = {"linear.weight": state_dict["weight"], "linear.bias": state_dict["bias"]}
        incompatible = model.load_state_dict(remapped)
        _check_incompatible(incompatible, context="linear")
        return model

    model = MLPAesthetic()
    cleaned = {}
    for key, value in state_dict.items():
        name = key[7:] if key.startswith("module.") else key
        cleaned[name] = value
    incompatible = model.load_state_dict(cleaned, strict=False)
    _check_incompatible(incompatible, context="mlp")
    return model


def _aesthetic_clip_dtype(torch_mod: Any, device: str) -> Any:
    if device == "cuda" and hasattr(torch_mod, "float16"):
        return torch_mod.float16
    return getattr(torch_mod, "float32", None)


def _module_device(module: Any) -> Any:
    device = getattr(module, "device", None)
    if device is not None:
        return device
    parameters = getattr(module, "parameters", None)
    if callable(parameters):
        try:
            first = next(parameters())
        except (StopIteration, TypeError):
            first = None
        if first is not None and hasattr(first, "device"):
            return first.device
    return "cpu"


def _module_dtype(module: Any) -> Any:
    dtype = getattr(module, "dtype", None)
    if dtype is not None:
        return dtype
    parameters = getattr(module, "parameters", None)
    if callable(parameters):
        try:
            first = next(parameters())
        except (StopIteration, TypeError):
            first = None
        if first is not None and hasattr(first, "dtype"):
            return first.dtype
    linear = getattr(module, "linear", None)
    if linear is not None:
        return _module_dtype(linear)
    layers = getattr(module, "layers", None)
    if layers is not None:
        try:
            return _module_dtype(layers[0])
        except Exception:
            return None
    return None


def _move_module(module: Any, device: str, dtype: Any | None = None) -> Any:
    mover = getattr(module, "to", None)
    if not callable(mover):
        return module
    try:
        if dtype is not None:
            moved = mover(device=device, dtype=dtype)
        else:
            moved = mover(device)
    except TypeError:
        try:
            moved = mover(device)
        except Exception:
            return module
        if dtype is not None:
            caster = getattr(moved, "to", None)
            if callable(caster):
                try:
                    moved = caster(dtype=dtype)
                except Exception:
                    pass
    except Exception:
        LOGGER.debug("Failed to move module to %s", device, exc_info=True)
        return module
    return module if moved is None else moved


def _move_tensor(value: Any, device: Any, dtype: Any | None = None) -> Any:
    mover = getattr(value, "to", None)
    if not callable(mover):
        return value
    try:
        if dtype is not None:
            return mover(device=device, dtype=dtype)
        return mover(device)
    except TypeError:
        try:
            moved = mover(device)
        except Exception:
            return value
        if dtype is not None:
            caster = getattr(moved, "to", None)
            if callable(caster):
                try:
                    return caster(dtype=dtype)
                except Exception:
                    return moved
        return moved
    except Exception:
        return value


def move_clip_processor_inputs(inputs: Any, clip_model: Any) -> Any:
    """Move processor tensors onto the CLIP device and cast pixels to model dtype."""
    device = _module_device(clip_model)
    dtype = _module_dtype(clip_model)
    if hasattr(inputs, "items"):
        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if key == "pixel_values":
                moved[key] = _move_tensor(value, device, dtype=dtype)
            else:
                moved[key] = _move_tensor(value, device)
        return moved
    return _move_tensor(inputs, device, dtype=dtype)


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
        device = detect_device()
        clip_dtype = _aesthetic_clip_dtype(torch, device)
        clip_model = _move_module(clip_model, device, clip_dtype)
        predictor = _move_module(predictor, device, None)
        bundle = {
            "torch": torch,
            "processor": processor,
            "clip_model": clip_model,
            "predictor": predictor,
            "device": device,
            "dtype": clip_dtype,
        }
        _MODEL_CACHE[cache_key] = bundle
        return bundle
    except Exception:
        LOGGER.exception("Failed to load CLIP aesthetic bundle from %s", clip_dir)
        _MODEL_CACHE[cache_key] = None
        return None


def _looks_like_feature_tensor(value: Any) -> bool:
    return (
        value is not None
        and hasattr(value, "shape")
        and hasattr(value, "norm")
        and not hasattr(value, "pooler_output")
        and not hasattr(value, "image_embeds")
    )


def extract_clip_feature_tensor(features: Any) -> Any:
    """Return a CLIP embedding tensor from transformers 4.x or 5.x outputs.

    Transformers 4.x ``get_image_features`` / ``get_text_features`` return a
    raw tensor. Transformers 5.x returns ``BaseModelOutputWithPooling`` whose
    projected embedding lives in ``pooler_output`` (or ``image_embeds`` /
    ``text_embeds`` on related output objects).
    """
    if _looks_like_feature_tensor(features):
        return features

    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(features, attr, None)
        if _looks_like_feature_tensor(value):
            return value

    if isinstance(features, (tuple, list)):
        pooled: list[Any] = []
        tensors: list[Any] = []
        for item in features:
            extracted = None
            if _looks_like_feature_tensor(item):
                extracted = item
            else:
                try:
                    extracted = extract_clip_feature_tensor(item)
                except TypeError:
                    extracted = None
            if extracted is None:
                continue
            tensors.append(extracted)
            ndim = getattr(extracted, "ndim", None)
            if ndim is None:
                shape = getattr(extracted, "shape", ())
                ndim = len(shape)
            if ndim == 2:
                pooled.append(extracted)
        if pooled:
            return pooled[0]
        if tensors:
            return tensors[0]

    raise TypeError(
        "CLIP features must be a tensor or a model output with "
        "pooler_output / image_embeds"
    )


def _predictor_input_size(predictor: Any) -> int | None:
    linear = getattr(predictor, "linear", None)
    in_features = getattr(linear, "in_features", None)
    if in_features is not None:
        return int(in_features)
    layers = getattr(predictor, "layers", None)
    if layers is not None:
        try:
            first = layers[0]
        except Exception:
            first = None
        in_features = getattr(first, "in_features", None)
        if in_features is not None:
            return int(in_features)
    return None


def project_clip_image_features(
    features: Any,
    clip_model: Any | None = None,
    expected_dim: int | None = None,
) -> Any:
    """Ensure CLIP image features are the projected embedding used by the aesthetic head."""
    tensor = extract_clip_feature_tensor(features)
    if expected_dim is None:
        return tensor
    shape = getattr(tensor, "shape", ())
    if not shape:
        return tensor
    width = int(shape[-1])
    if width == int(expected_dim):
        return tensor
    projection = getattr(clip_model, "visual_projection", None) if clip_model is not None else None
    if projection is None:
        return tensor
    projected = projection(tensor)
    projected_shape = getattr(projected, "shape", ())
    if projected_shape and int(projected_shape[-1]) == int(expected_dim):
        return projected
    return tensor


def l2_normalize_features(features: Any) -> Any:
    """L2-normalize CLIP embeddings along the last dimension."""
    tensor = extract_clip_feature_tensor(features)
    denom = tensor.norm(dim=-1, keepdim=True)
    clamp = getattr(denom, "clamp", None)
    if callable(clamp):
        denom = clamp(min=1e-12)
    return tensor / denom


def encode_clip_image_features(
    image: Image.Image,
    weights_dir: str | Path | None = None,
    bundle: dict[str, Any] | None = None,
) -> Any | None:
    """Return L2-normalized projected CLIP image features, or None if unavailable."""
    loaded = bundle if bundle is not None else _load_clip_aesthetic(weights_dir)
    if loaded is None:
        return None
    torch = loaded["torch"]
    processor = loaded["processor"]
    clip_model = loaded["clip_model"]
    predictor = loaded["predictor"]
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    inputs = move_clip_processor_inputs(inputs, clip_model)
    inference = getattr(torch, "inference_mode", None) or torch.no_grad
    with inference():
        raw_features = clip_model.get_image_features(**inputs)
        features = project_clip_image_features(
            raw_features,
            clip_model=clip_model,
            expected_dim=_predictor_input_size(predictor),
        )
        return l2_normalize_features(features)


def encode_clip_text_features(
    text: str,
    weights_dir: str | Path | None = None,
    bundle: dict[str, Any] | None = None,
) -> Any | None:
    """Return cached L2-normalized CLIP text features for one prompt."""
    prompt = (text or "").strip()
    if not prompt:
        return None
    cache_key = (prompt, str(resolve_weights_dir(weights_dir)))
    cached = _TEXT_FEATURE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    loaded = bundle if bundle is not None else _load_clip_aesthetic(weights_dir)
    if loaded is None:
        return None
    torch = loaded["torch"]
    processor = loaded["processor"]
    clip_model = loaded["clip_model"]
    inputs = processor(
        text=[prompt],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=CLIP_TEXT_MAX_LENGTH,
    )
    inputs = move_clip_processor_inputs(inputs, clip_model)
    text_kwargs = {}
    for key in ("input_ids", "attention_mask"):
        if hasattr(inputs, "__getitem__"):
            try:
                text_kwargs[key] = inputs[key]
            except Exception:
                continue
        elif hasattr(inputs, key):
            text_kwargs[key] = getattr(inputs, key)
    inference = getattr(torch, "inference_mode", None) or torch.no_grad
    with inference():
        text_features = l2_normalize_features(
            extract_clip_feature_tensor(clip_model.get_text_features(**text_kwargs))
        )
    detach = getattr(text_features, "detach", None)
    if callable(detach):
        try:
            text_features = detach()
        except Exception:
            LOGGER.debug("CLIP text feature detach skipped", exc_info=True)
    _TEXT_FEATURE_CACHE[cache_key] = text_features
    return text_features


def aesthetic_score_from_image_features(
    features: Any,
    weights_dir: str | Path | None = None,
    bundle: dict[str, Any] | None = None,
) -> float | None:
    loaded = bundle if bundle is not None else _load_clip_aesthetic(weights_dir)
    if loaded is None or features is None:
        return None
    torch = loaded["torch"]
    predictor = loaded["predictor"]
    inference = getattr(torch, "inference_mode", None) or torch.no_grad
    with inference():
        predictor_dtype = _module_dtype(predictor)
        predictor_device = _module_device(predictor)
        scored_features = features
        to_method = getattr(scored_features, "to", None)
        if callable(to_method):
            try:
                if predictor_dtype is not None:
                    scored_features = to_method(device=predictor_device, dtype=predictor_dtype)
                else:
                    scored_features = to_method(predictor_device)
            except TypeError:
                if hasattr(scored_features, "float") and predictor_dtype is None:
                    scored_features = scored_features.float()
        elif hasattr(scored_features, "float"):
            scored_features = scored_features.float()
        scored = predictor(scored_features)
        raw = scored.reshape(-1)[0]
        raw = raw.item() if hasattr(raw, "item") else float(raw)
    scaled = raw / 10.0 if raw > 1.5 else raw
    return round(_clip01(float(scaled)), 6)


def clip_alignment_from_features(image_features: Any, text_features: Any) -> float | None:
    if image_features is None or text_features is None:
        return None
    similarity = (image_features * text_features).sum(dim=-1)
    raw = similarity.reshape(-1)[0]
    cosine = float(raw.item() if hasattr(raw, "item") else raw)
    return round(_clip01((cosine + 1.0) / 2.0), 6)


def model_aesthetic_score(
    image: Image.Image,
    weights_dir: str | Path | None = None,
) -> float | None:
    bundle = _load_clip_aesthetic(weights_dir)
    if bundle is None:
        return None
    features = encode_clip_image_features(image, weights_dir=weights_dir, bundle=bundle)
    return aesthetic_score_from_image_features(features, weights_dir=weights_dir, bundle=bundle)


def score_aesthetic(
    image: Image.Image | np.ndarray,
    weights_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return a 0-1 aesthetic score and whether it came from CLIP or the proxy."""
    cache_key = str(resolve_weights_dir(weights_dir))
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(_as_rgb_array(image).astype(np.uint8))
    if cache_key in _MODEL_CACHE:
        missing = list(_MISSING_CACHE.get(cache_key, []))
        model_score = None
        if _MODEL_CACHE[cache_key] is not None:
            model_score = model_aesthetic_score(pil_image, weights_dir=weights_dir)
        if model_score is not None:
            return {
                "score": model_score,
                "source": "clip",
                "missing_models": [],
            }
        if not missing:
            missing = missing_aesthetic_models(weights_dir)
            _MISSING_CACHE[cache_key] = list(missing)
        return {
            "score": proxy_aesthetic_score(pil_image),
            "source": "proxy",
            "missing_models": missing,
        }

    missing = missing_aesthetic_models(weights_dir)
    _MISSING_CACHE[cache_key] = list(missing)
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
