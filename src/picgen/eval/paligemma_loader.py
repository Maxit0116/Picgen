"""Shared PaliGemma 2 10B loader for OCR and VQA evaluation.

A single process-wide instance is reused so the 10B weights are not copied
once per metric. CUDA loads prefer fp16 with ``device_map="auto"`` when the
machine has at least 24 GiB of VRAM (for example Kaggle 2x T4). Smaller GPUs
fall back to 4-bit bitsandbytes quantization when that stack is available.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

from picgen.runtime.offline import enable_offline_mode, paligemma_disabled, resolve_weights_dir

LOGGER = logging.getLogger("picgen.eval.paligemma")

PALIGEMMA_CACHE: dict[str, Any] = {}

# 24 GiB: PaliGemma 2 10B fp16 fits across 2x T4 (~29 GiB) but not a single 16 GiB card.
VRAM_FP16_THRESHOLD_BYTES = 24 * 1024**3

_EMBEDDING_DEVICE_KEYS = (
    "model.embed_tokens",
    "language_model.model.embed_tokens",
    "model.vision_tower",
    "vision_tower",
    "model.multi_modal_projector",
)


def total_cuda_vram_bytes(torch_module: Any | None = None) -> int:
    """Return summed CUDA device memory in bytes, or 0 when CUDA is unavailable."""
    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return 0
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return 0
    try:
        if not cuda.is_available():
            return 0
        count = int(cuda.device_count())
    except Exception:
        LOGGER.debug("Unable to query CUDA device count", exc_info=True)
        return 0

    total = 0
    for index in range(max(count, 0)):
        try:
            props = cuda.get_device_properties(index)
            total += int(getattr(props, "total_memory", 0) or 0)
        except Exception:
            LOGGER.debug("Unable to read CUDA memory for device %s", index, exc_info=True)
    return total


def is_bitsandbytes_available() -> bool:
    """Return True when 4-bit transformers quantization can be configured."""
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig  # noqa: F401
    except Exception:
        return False
    return True


def select_cuda_load_mode(
    total_vram_bytes: int | None = None,
    *,
    bitsandbytes_available: bool | None = None,
) -> str:
    """Choose ``fp16`` or ``4bit`` from aggregate CUDA memory.

    ``fp16`` is preferred at or above 24 GiB. Below that, 4-bit is used when
    bitsandbytes is importable; otherwise the loader still attempts fp16 with
    ``device_map="auto"``.
    """
    vram = total_cuda_vram_bytes() if total_vram_bytes is None else int(total_vram_bytes)
    if vram >= VRAM_FP16_THRESHOLD_BYTES:
        return "fp16"
    bnb_ok = is_bitsandbytes_available() if bitsandbytes_available is None else bool(bitsandbytes_available)
    if bnb_ok:
        return "4bit"
    return "fp16"


def _normalize_device(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, int):
        return f"cuda:{raw}"
    text = str(raw)
    if text.isdigit():
        return f"cuda:{text}"
    return raw


def infer_input_device(model: Any, torch_module: Any | None = None) -> Any:
    """Return the device that should receive processor tensors."""
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        ordered: list[Any] = []
        for key in _EMBEDDING_DEVICE_KEYS:
            if key in device_map:
                ordered.append(device_map[key])
        ordered.extend(device_map.values())
        fallback = None
        for raw in ordered:
            device = _normalize_device(raw)
            if device is None:
                continue
            label = str(device)
            if label in {"cpu", "disk", "meta"}:
                if fallback is None:
                    fallback = device
                continue
            return device
        if fallback is not None:
            return fallback

    device = getattr(model, "device", None)
    if device is not None:
        return _normalize_device(device)

    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            first = next(parameters())
            param_device = getattr(first, "device", None)
            if param_device is not None:
                return param_device
        except Exception:
            LOGGER.debug("Unable to infer PaliGemma device from parameters", exc_info=True)

    cuda = getattr(torch_module, "cuda", None) if torch_module is not None else None
    if cuda is not None:
        try:
            if cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
    return "cpu"


def infer_compute_dtype(model: Any, fallback: Any | None = None) -> Any | None:
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            first = next(parameters())
            param_dtype = getattr(first, "dtype", None)
            if param_dtype is not None:
                return param_dtype
        except Exception:
            pass
    return fallback


def _is_floating_tensor(value: Any) -> bool:
    checker = getattr(value, "is_floating_point", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    return False


def _move_tensor(value: Any, device: Any, dtype: Any | None) -> Any:
    if not hasattr(value, "to"):
        return value
    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None and _is_floating_tensor(value):
        kwargs["dtype"] = dtype
    if not kwargs:
        return value
    try:
        return value.to(**kwargs)
    except TypeError:
        moved = value.to(device) if device is not None else value
        if dtype is not None and _is_floating_tensor(moved) and hasattr(moved, "to"):
            try:
                return moved.to(dtype=dtype)
            except Exception:
                return moved
        return moved


def prepare_model_inputs(
    inputs: Any,
    model: Any,
    torch_module: Any | None = None,
    dtype: Any | None = None,
) -> Any:
    """Move processor outputs onto the model's input device.

    Integer tensors keep their dtype. Floating tensors such as ``pixel_values``
    are cast to the compute dtype when one is known (fp16 on CUDA).
    """
    device = infer_input_device(model, torch_module)
    compute_dtype = dtype if dtype is not None else infer_compute_dtype(model)
    if not hasattr(inputs, "items"):
        return _move_tensor(inputs, device, compute_dtype)

    moved = {key: _move_tensor(value, device, compute_dtype) for key, value in inputs.items()}
    input_type = type(inputs)
    type_name = getattr(input_type, "__name__", "")
    if type_name in {"BatchEncoding", "BatchFeature"}:
        try:
            return input_type(moved)
        except Exception:
            return moved
    return moved


def _mps_available(torch_module: Any) -> bool:
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    checker = getattr(mps, "is_available", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def _from_pretrained(model_cls: Any, model_dir: Path, **kwargs: Any) -> Any:
    try:
        return model_cls.from_pretrained(str(model_dir), **kwargs)
    except TypeError as exc:
        if "torch_dtype" not in kwargs:
            raise
        message = str(exc).lower()
        if "torch_dtype" not in message and "unexpected keyword" not in message:
            raise
        retry_kwargs = dict(kwargs)
        retry_kwargs["dtype"] = retry_kwargs.pop("torch_dtype")
        LOGGER.debug("Retrying PaliGemma from_pretrained with dtype= instead of torch_dtype=")
        return model_cls.from_pretrained(str(model_dir), **retry_kwargs)


def _build_4bit_config(torch_module: Any) -> Any:
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=getattr(torch_module, "float16", None),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def _load_cuda_model(model_cls: Any, model_dir: Path, torch_module: Any) -> tuple[Any, str]:
    mode = select_cuda_load_mode(total_cuda_vram_bytes(torch_module))
    common = {
        "local_files_only": True,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if mode == "4bit":
        try:
            quantization_config = _build_4bit_config(torch_module)
            model = _from_pretrained(
                model_cls,
                model_dir,
                quantization_config=quantization_config,
                **common,
            )
            LOGGER.info(
                "Loading PaliGemma in 4-bit (VRAM=%s bytes < %s)",
                total_cuda_vram_bytes(torch_module),
                VRAM_FP16_THRESHOLD_BYTES,
            )
            return model, "4bit"
        except Exception as exc:
            LOGGER.warning(
                "PaliGemma 4-bit load failed (%s); retrying fp16 with device_map='auto'",
                exc,
            )

    try:
        model = _from_pretrained(
            model_cls,
            model_dir,
            torch_dtype=getattr(torch_module, "float16", None),
            **common,
        )
        LOGGER.info(
            "Loading PaliGemma in fp16 with device_map='auto' (VRAM=%s bytes)",
            total_cuda_vram_bytes(torch_module),
        )
        return model, "fp16"
    except Exception as exc:
        LOGGER.warning(
            "PaliGemma fp16 device_map load failed (%s); retrying single-device CUDA fp16",
            exc,
        )
        model = _from_pretrained(
            model_cls,
            model_dir,
            torch_dtype=getattr(torch_module, "float16", None),
            local_files_only=True,
        )
        if hasattr(model, "to"):
            model = model.to("cuda")
        return model, "fp16"


def _load_cpu_or_mps_model(model_cls: Any, model_dir: Path, torch_module: Any) -> tuple[Any, str, Any, Any]:
    if _mps_available(torch_module):
        try:
            model = _from_pretrained(
                model_cls,
                model_dir,
                torch_dtype=getattr(torch_module, "float16", None),
                local_files_only=True,
            )
            if hasattr(model, "to"):
                model = model.to("mps")
            LOGGER.info("Loading PaliGemma on MPS in fp16")
            return model, "mps", "mps", getattr(torch_module, "float16", None)
        except Exception as exc:
            LOGGER.warning("PaliGemma MPS load failed (%s); falling back to CPU", exc)

    model = _from_pretrained(model_cls, model_dir, local_files_only=True)
    LOGGER.info("Loading PaliGemma on CPU")
    return model, "cpu", "cpu", None


def _empty_accelerator_cache(torch_module: Any | None) -> None:
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            return
    cuda = getattr(torch_module, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available():
                empty_cache = getattr(cuda, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
                ipc_collect = getattr(cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    ipc_collect()
        except Exception:
            LOGGER.debug("CUDA cache release failed", exc_info=True)
    mps = getattr(torch_module, "mps", None)
    empty_mps = getattr(mps, "empty_cache", None) if mps is not None else None
    if callable(empty_mps):
        try:
            empty_mps()
        except Exception:
            LOGGER.debug("MPS cache release failed", exc_info=True)


def release_paligemma() -> None:
    """Drop the cached PaliGemma bundle and free accelerator memory."""
    bundles = [value for value in list(PALIGEMMA_CACHE.values()) if isinstance(value, dict)]
    PALIGEMMA_CACHE.clear()
    torch_module = None
    for bundle in bundles:
        torch_module = bundle.get("torch", torch_module)
        model = bundle.pop("model", None)
        processor = bundle.pop("processor", None)
        bundle.clear()
        del model
        del processor
    gc.collect()
    _empty_accelerator_cache(torch_module)
    LOGGER.info("Released shared PaliGemma model from process memory")


def unload_paligemma() -> None:
    """Alias for :func:`release_paligemma`."""
    release_paligemma()


def paligemma_is_loaded() -> bool:
    """Return True when a live PaliGemma bundle is cached in this process."""
    return any(isinstance(value, dict) and value.get("model") is not None for value in PALIGEMMA_CACHE.values())


def _cache_key(weights_dir: str | Path | None) -> str:
    return f"{resolve_weights_dir(weights_dir)}|disabled={paligemma_disabled()}"


def load_paligemma(weights_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Load PaliGemma once per process and return the shared runtime bundle."""
    cache_key = _cache_key(weights_dir)
    if cache_key in PALIGEMMA_CACHE:
        return PALIGEMMA_CACHE[cache_key]

    live_bundles = [value for value in PALIGEMMA_CACHE.values() if isinstance(value, dict)]
    if live_bundles:
        LOGGER.info("Releasing previously cached PaliGemma before loading a different snapshot")
        release_paligemma()

    enable_offline_mode()
    if paligemma_disabled():
        LOGGER.debug("PaliGemma disabled via PICGEN_DISABLE_PALIGEMMA; using proxy scores")
        PALIGEMMA_CACHE[cache_key] = None
        return None

    from picgen.eval.ocr import find_paligemma_dir

    model_dir = find_paligemma_dir(weights_dir)
    if model_dir is None:
        LOGGER.debug("PaliGemma weights not found under %s", resolve_weights_dir(weights_dir))
        PALIGEMMA_CACHE[cache_key] = None
        return None

    try:
        import torch
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    except ImportError as exc:
        LOGGER.warning("PaliGemma load skipped because torch/transformers are unavailable: %s", exc)
        PALIGEMMA_CACHE[cache_key] = None
        return None

    try:
        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        cuda = getattr(torch, "cuda", None)
        cuda_ready = False
        if cuda is not None:
            try:
                cuda_ready = bool(cuda.is_available())
            except Exception:
                cuda_ready = False

        if cuda_ready:
            model, load_mode = _load_cuda_model(PaliGemmaForConditionalGeneration, model_dir, torch)
            dtype = getattr(torch, "float16", None)
        else:
            model, load_mode, _device_hint, dtype = _load_cpu_or_mps_model(
                PaliGemmaForConditionalGeneration,
                model_dir,
                torch,
            )

        if hasattr(model, "eval"):
            model.eval()
        device = infer_input_device(model, torch)
        bundle = {
            "torch": torch,
            "processor": processor,
            "model": model,
            "device": device,
            "dtype": dtype,
            "load_mode": load_mode,
            "model_dir": str(model_dir),
        }
        PALIGEMMA_CACHE[cache_key] = bundle
        LOGGER.info(
            "Loaded shared PaliGemma path=%s mode=%s device=%s",
            model_dir,
            load_mode,
            device,
        )
        return bundle
    except Exception:
        LOGGER.exception("Failed to load PaliGemma from %s", model_dir)
        PALIGEMMA_CACHE[cache_key] = None
        return None
