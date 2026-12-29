"""Local offline diffusion backend: description -> raster image."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from picgen.generate.prompts import build_negative_prompt, build_prompt, classify_category
from picgen.runtime.device import detect_device
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir

if TYPE_CHECKING:
    from PIL.Image import Image

LOGGER = logging.getLogger("picgen.generate.diffusion")

# Fast/small models first. Folder names under the weights root.
PREFERRED_MODEL_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sd-turbo", ("sd-turbo", "sd_turbo", "stabilityai-sd-turbo")),
    ("sdxl-turbo", ("sdxl-turbo", "sdxl_turbo", "stabilityai-sdxl-turbo")),
    ("SSD-1B", ("SSD-1B", "ssd-1b", "ssd_1b", "segmind-SSD-1B", "segmind-ssd-1b")),
    (
        "sdxl-lightning",
        (
            "sdxl-lightning",
            "sdxl_lightning",
            "ByteDance-SDXL-Lightning",
            "sdxl-lightning-4step",
            "sdxl-lightning-8step",
        ),
    ),
    (
        "sd3.5-medium",
        (
            "sd3.5-medium",
            "sd3.5_medium",
            "stable-diffusion-3.5-medium",
            "stabilityai-stable-diffusion-3.5-medium",
        ),
    ),
    (
        "flux-schnell",
        (
            "flux-schnell",
            "flux_schnell",
            "FLUX.1-schnell",
            "flux.1-schnell",
            "black-forest-labs-FLUX.1-schnell",
        ),
    ),
)

# Sampling defaults used when callers omit resolution / steps / guidance.
# Explicit constructor arguments always win over this table.
MODEL_SAMPLING_PROFILES: dict[str, dict[str, float | int | str]] = {
    "sd-turbo": {
        "steps": 4,
        "guidance_scale": 0.0,
        "resolution": 384,
        "family": "sd",
    },
    "sdxl-turbo": {
        "steps": 4,
        "guidance_scale": 0.0,
        "resolution": 512,
        "family": "sdxl",
    },
    "SSD-1B": {
        "steps": 20,
        "guidance_scale": 6.0,
        "resolution": 768,
        "family": "sdxl",
    },
    "sdxl-lightning": {
        "steps": 4,
        "guidance_scale": 0.0,
        "resolution": 512,
        "family": "sdxl",
    },
    "sd3.5-medium": {
        "steps": 28,
        "guidance_scale": 4.5,
        "resolution": 768,
        "family": "sd3",
    },
    "flux-schnell": {
        "steps": 4,
        "guidance_scale": 0.0,
        "resolution": 768,
        "family": "flux",
    },
}

# Historical constructor defaults, used for unknown local snapshots.
_FALLBACK_SAMPLING_PROFILE: dict[str, float | int | str] = {
    "steps": 4,
    "guidance_scale": 0.0,
    "resolution": 384,
    "family": "sd",
}

_PIPELINE_CLASS_PROFILES: dict[str, str] = {
    "StableDiffusionPipeline": "sd-turbo",
    "StableDiffusionXLPipeline": "SSD-1B",
    "StableDiffusion3Pipeline": "sd3.5-medium",
    "FluxPipeline": "flux-schnell",
}

EXPECTED_MODEL_DIRNAME = "sd-turbo"
ML_INSTALL_HINT = (
    "Diffusion inference requires torch and diffusers. "
    "Install ML extras with: pip install -r requirements-ml.txt"
)

_COMPONENT_WEIGHTS = {
    "text_encoder": ("model.fp16.safetensors", "model.safetensors"),
    "unet": ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"),
    "vae": ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"),
}

_WEIGHT_FILENAMES = (
    "model.fp16.safetensors",
    "model.safetensors",
    "diffusion_pytorch_model.fp16.safetensors",
    "diffusion_pytorch_model.safetensors",
    "model.fp16.bin",
    "model.bin",
    "diffusion_pytorch_model.fp16.bin",
    "diffusion_pytorch_model.bin",
)

_REQUIRED_CONFIGS = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json",
    "text_encoder/config.json",
    "unet/config.json",
    "vae/config.json",
)

_FP32_VAE_FAMILIES = frozenset({"sdxl", "sd3", "flux"})


def _component_has_weights(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    if any((folder / name).is_file() for name in _WEIGHT_FILENAMES):
        return True
    return any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))


def _has_component_weights(path: Path, component: str) -> bool:
    folder = path / component
    names = _COMPONENT_WEIGHTS.get(component)
    if names and any((folder / name).is_file() for name in names):
        return True
    return _component_has_weights(folder)


def _has_tokenizer(path: Path) -> bool:
    tokenizer_dir = path / "tokenizer"
    return (tokenizer_dir / "vocab.json").is_file() or (tokenizer_dir / "tokenizer.json").is_file()


def _has_text_encoder(path: Path) -> bool:
    for component in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        config = path / component / "config.json"
        if config.is_file() and _component_has_weights(path / component):
            return True
    return False


def _has_denoiser(path: Path) -> bool:
    for component in ("unet", "transformer"):
        config = path / component / "config.json"
        if config.is_file() and _component_has_weights(path / component):
            return True
    return False


def _is_legacy_sd_dir(path: Path) -> bool:
    if not all((path / relative).is_file() for relative in _REQUIRED_CONFIGS):
        return False
    return all(_has_component_weights(path, component) for component in _COMPONENT_WEIGHTS)


def _is_diffusers_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if _is_legacy_sd_dir(path):
        return True
    if not (path / "model_index.json").is_file():
        return False
    if not (path / "scheduler" / "scheduler_config.json").is_file():
        return False
    if not _has_tokenizer(path):
        return False
    vae_ready = (path / "vae" / "config.json").is_file() and _component_has_weights(path / "vae")
    return vae_ready and _has_denoiser(path) and _has_text_encoder(path)


def detect_weight_variant(path: Path) -> str | None:
    """Return 'fp16' when only fp16 component weights are present."""
    components = [
        name
        for name in ("text_encoder", "text_encoder_2", "unet", "transformer", "vae")
        if (path / name).is_dir()
    ]
    if not components:
        return None

    def _has_named(component: str, filename: str) -> bool:
        return (path / component / filename).is_file()

    has_fp16 = all(
        _has_named(component, "model.fp16.safetensors")
        or _has_named(component, "diffusion_pytorch_model.fp16.safetensors")
        for component in components
    )
    has_fp32 = all(
        _has_named(component, "model.safetensors")
        or _has_named(component, "diffusion_pytorch_model.safetensors")
        for component in components
    )
    if has_fp16 and not has_fp32:
        return "fp16"
    return None


def expected_weights_path(weights_root: Path) -> Path:
    """Canonical local folder searched when no snapshot is present."""
    if _is_diffusers_dir(weights_root):
        return weights_root
    return weights_root / EXPECTED_MODEL_DIRNAME


def find_local_model_dir(weights_root: Path) -> Path | None:
    """Return a local diffusers snapshot directory, or None if missing."""
    if _is_diffusers_dir(weights_root):
        return weights_root

    if not weights_root.is_dir():
        return None

    for _canonical, aliases in PREFERRED_MODEL_DIRS:
        for name in aliases:
            candidate = weights_root / name
            if _is_diffusers_dir(candidate):
                return candidate

    for child in sorted(weights_root.iterdir()):
        if _is_diffusers_dir(child):
            return child
    return None


def _alias_lookup() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, aliases in PREFERRED_MODEL_DIRS:
        mapping[canonical.lower()] = canonical
        for alias in aliases:
            mapping[alias.lower()] = canonical
    return mapping


_ALIAS_TO_CANONICAL = _alias_lookup()


def _read_pipeline_class_name(model_dir: Path) -> str | None:
    index_path = model_dir / "model_index.json"
    if not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    class_name = payload.get("_class_name") if isinstance(payload, dict) else None
    return str(class_name) if class_name else None


def identify_model_name(model_dir: str | Path | None) -> str:
    """Return a canonical model name from folder aliases or the local snapshot."""
    if model_dir is None:
        return "unknown"
    path = Path(model_dir)
    for candidate in (path.name, path.parent.name):
        canonical = _ALIAS_TO_CANONICAL.get(candidate.lower())
        if canonical:
            return canonical

    lowered_path = str(path).lower()
    if "lightning" in lowered_path:
        return "sdxl-lightning"
    if "sdxl-turbo" in lowered_path or "sdxl_turbo" in lowered_path:
        return "sdxl-turbo"
    if "ssd-1b" in lowered_path or "ssd_1b" in lowered_path:
        return "SSD-1B"
    if "flux" in lowered_path and "schnell" in lowered_path:
        return "flux-schnell"
    if "sd3.5" in lowered_path or "sd3_5" in lowered_path:
        return "sd3.5-medium"
    if "sd-turbo" in lowered_path or "sd_turbo" in lowered_path:
        return "sd-turbo"

    class_name = _read_pipeline_class_name(path)
    if class_name:
        if class_name == "StableDiffusionXLPipeline" and "turbo" in lowered_path:
            return "sdxl-turbo"
        mapped = _PIPELINE_CLASS_PROFILES.get(class_name)
        if mapped:
            return mapped
    return "unknown"


def model_sampling_profile(model_name: str | None) -> dict[str, float | int | str]:
    """Return the sampling profile for a canonical or alias model name."""
    if not model_name:
        return dict(_FALLBACK_SAMPLING_PROFILE)
    canonical = _ALIAS_TO_CANONICAL.get(str(model_name).lower(), str(model_name))
    profile = MODEL_SAMPLING_PROFILES.get(canonical)
    if profile is None:
        return dict(_FALLBACK_SAMPLING_PROFILE)
    return dict(profile)


def resolve_sampling_params(
    model_dir: str | Path | None,
    *,
    resolution: int | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
) -> tuple[int, int, float]:
    """Apply per-model defaults unless the caller passed an explicit value."""
    profile = model_sampling_profile(identify_model_name(model_dir))
    resolved_resolution = _normalize_resolution(
        int(profile["resolution"] if resolution is None else resolution)
    )
    resolved_steps = max(1, int(profile["steps"] if steps is None else steps))
    resolved_guidance = float(profile["guidance_scale"] if guidance_scale is None else guidance_scale)
    return resolved_resolution, resolved_steps, resolved_guidance


def _from_pretrained_with_dtype(pipeline_cls: Any, model_dir: str, load_kwargs: dict[str, Any]) -> Any:
    """Load with ``torch_dtype`` first so older diffusers keep fp16 weights."""
    try:
        return pipeline_cls.from_pretrained(model_dir, **load_kwargs)
    except TypeError:
        if "torch_dtype" not in load_kwargs:
            raise
        retry_kwargs = dict(load_kwargs)
        retry_kwargs["dtype"] = retry_kwargs.pop("torch_dtype")
        LOGGER.debug("Retrying diffusion from_pretrained with dtype= instead of torch_dtype=")
        return pipeline_cls.from_pretrained(model_dir, **retry_kwargs)


def _require_ml_deps() -> tuple[Any, Any]:
    try:
        import torch
        # DiffusionPipeline reads _class_name from the local snapshot. This avoids
        # AutoPipeline imports that currently fail on torch builds without torch.jit.script.
        from diffusers import DiffusionPipeline
    except ImportError as exc:
        raise RuntimeError(ML_INSTALL_HINT) from exc
    return torch, DiffusionPipeline


def _module_dtype(module: Any) -> Any:
    if module is None:
        return None
    parameters = getattr(module, "parameters", None)
    if callable(parameters):
        try:
            first = next(parameters())
        except (StopIteration, TypeError):
            first = None
        if first is not None and hasattr(first, "dtype"):
            return first.dtype
    return getattr(module, "dtype", None)


def _cast_to_dtype(value: Any, dtype: Any) -> Any:
    if value is None or dtype is None:
        return value
    caster = getattr(value, "to", None)
    if callable(caster) and hasattr(value, "dtype"):
        try:
            return caster(dtype=dtype)
        except TypeError:
            return caster(dtype)
    return value


def wrap_vae_dtype_io(vae: Any) -> None:
    """Cast VAE encode/decode inputs to the VAE parameter dtype."""
    if vae is None or getattr(vae, "_picgen_dtype_wrapped", False):
        return

    original_decode = getattr(vae, "decode", None)
    original_encode = getattr(vae, "encode", None)

    if callable(original_decode):

        def decode(z: Any, *args: Any, **kwargs: Any) -> Any:
            return original_decode(_cast_to_dtype(z, _module_dtype(vae)), *args, **kwargs)

        vae.decode = decode

    if callable(original_encode):

        def encode(sample: Any, *args: Any, **kwargs: Any) -> Any:
            return original_encode(_cast_to_dtype(sample, _module_dtype(vae)), *args, **kwargs)

        vae.encode = encode

    vae._picgen_dtype_wrapped = True


def stabilize_vae_dtype(
    pipe: Any,
    torch_module: Any | None = None,
    *,
    force_fp32: bool = False,
) -> Any:
    """Keep the VAE in a single dtype and cast latents before encode/decode.

    SDXL VAEs are numerically unstable in fp16, so GPU runs keep the VAE in
    float32 via ``pipe.vae.to(torch.float32)``. Latents produced by a fp16
    UNet are cast to that dtype so a mixed Half/float decode cannot occur,
    including after a recovered CUDA OOM.
    """
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return None

    target_dtype = None
    if force_fp32 and torch_module is not None and hasattr(torch_module, "float32"):
        target_dtype = torch_module.float32
    elif force_fp32:
        target_dtype = getattr(vae, "dtype", None)

    to_method = getattr(vae, "to", None)
    if target_dtype is not None and callable(to_method):
        try:
            vae.to(dtype=target_dtype)
        except TypeError:
            vae.to(target_dtype)
        except Exception:
            LOGGER.debug("unable to cast VAE to %s", target_dtype, exc_info=True)

    wrap_vae_dtype_io(vae)
    return _module_dtype(vae)


def cuda_total_vram_bytes(torch_module: Any | None = None) -> int | None:
    """Return CUDA device 0 total memory in bytes, or None when CUDA is unavailable."""
    module = torch_module
    if module is None:
        try:
            import torch as module
        except ImportError:
            return None
    cuda = getattr(module, "cuda", None)
    if cuda is None:
        return None
    is_available = getattr(cuda, "is_available", None)
    try:
        if not callable(is_available) or not is_available():
            return None
        getter = getattr(cuda, "get_device_properties", None)
        if not callable(getter):
            return None
        props = getter(0)
        total = getattr(props, "total_memory", None)
        return None if total is None else int(total)
    except Exception:
        LOGGER.debug("CUDA VRAM query failed", exc_info=True)
        return None


def _should_skip_attention_slicing(
    pipe: Any,
    *,
    model_name: str | None = None,
    torch_module: Any | None = None,
) -> bool:
    name = str(model_name or getattr(pipe, "model_name", "") or "").lower()
    class_name = type(pipe).__name__.lower() if pipe is not None else ""
    is_sd_turbo = ("sd-turbo" in name or name in {"sd_turbo", "sdturbo"}) and "sdxl" not in name
    if not is_sd_turbo and "sd-turbo" not in class_name:
        # Fake pipes used in unit tests have no model name; keep slicing enabled.
        if model_name is None:
            return False
        return False
    vram = cuda_total_vram_bytes(torch_module)
    return vram is not None and vram >= 8 * 1024**3


def enable_memory_optimizations(
    pipe: Any,
    *,
    model_name: str | None = None,
    torch_module: Any | None = None,
) -> list[str]:
    """Turn on attention slicing and VAE slicing/tiling when the pipeline supports them."""
    enabled: list[str] = []

    def _try_call(owner: Any, method_name: str) -> None:
        method = getattr(owner, method_name, None)
        if not callable(method):
            return
        try:
            method()
        except TypeError:
            try:
                method(1)
            except Exception:
                LOGGER.debug("memory optimization %s failed", method_name, exc_info=True)
                return
        except Exception:
            LOGGER.debug("memory optimization %s failed", method_name, exc_info=True)
            return
        enabled.append(method_name)

    if not _should_skip_attention_slicing(pipe, model_name=model_name, torch_module=torch_module):
        _try_call(pipe, "enable_attention_slicing")
    _try_call(pipe, "enable_vae_slicing")
    _try_call(pipe, "enable_vae_tiling")
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        _try_call(vae, "enable_slicing")
        _try_call(vae, "enable_tiling")
    return enabled


def try_enable_cpu_offload(pipe: Any) -> bool:
    """Enable model CPU offload when accelerate/diffusers support it."""
    method = getattr(pipe, "enable_model_cpu_offload", None)
    if not callable(method):
        return False
    try:
        method()
    except Exception:
        LOGGER.warning("enable_model_cpu_offload failed; continuing without offload", exc_info=True)
        return False
    return True


def is_cuda_oom(exc: BaseException, torch_module: Any | None = None) -> bool:
    """Return True for CUDA out-of-memory errors from torch or wrapped runtimes."""
    oom_types: list[type[BaseException]] = []
    if torch_module is not None:
        for owner in (torch_module, getattr(torch_module, "cuda", None)):
            if owner is None:
                continue
            candidate = getattr(owner, "OutOfMemoryError", None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                oom_types.append(candidate)
    if oom_types and isinstance(exc, tuple(oom_types)):
        return True
    message = str(exc).lower()
    return "out of memory" in message or "cuda oom" in message


def cleanup_cuda_memory(torch_module: Any | None = None) -> None:
    """Drop Python garbage and release cached CUDA blocks when torch is present."""
    gc.collect()
    if torch_module is None:
        return
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return
    is_available = getattr(cuda, "is_available", None)
    empty_cache = getattr(cuda, "empty_cache", None)
    try:
        if callable(is_available) and is_available() and callable(empty_cache):
            empty_cache()
            ipc_collect = getattr(cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
    except Exception:
        LOGGER.debug("CUDA cache cleanup failed", exc_info=True)


class DiffusionBackend:
    """Load a local diffusion snapshot and emit PIL images. Never downloads weights."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        seed: int = 42,
        candidates: int = 1,
        resolution: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
    ) -> None:
        enable_offline_mode()
        self.seed = int(seed)
        self.candidates = max(1, int(candidates))

        self.weights_root = resolve_weights_dir(weights_dir)
        self.model_dir = find_local_model_dir(self.weights_root)
        if self.model_dir is None:
            expected = expected_weights_path(self.weights_root)
            raise FileNotFoundError(
                "Diffusion weights not found. Expected a local diffusers folder at "
                f"{expected} (or sdxl-turbo / SSD-1B under {self.weights_root}). "
                "Place model files locally; inference will not download them."
            )

        self.model_name = identify_model_name(self.model_dir)
        self.profile = model_sampling_profile(self.model_name)
        self.resolution, self.steps, self.guidance_scale = resolve_sampling_params(
            self.model_dir,
            resolution=resolution,
            steps=steps,
            guidance_scale=guidance_scale,
        )

        self._torch, pipeline_cls = _require_ml_deps()
        self._pipeline_cls = pipeline_cls
        self.device = detect_device()
        self._pipe = None
        self._cpu_offload_enabled = False
        self._load_pipeline()

    def generate(self, description: str) -> Image:
        """Return the first candidate raster image for this description."""
        images = self.generate_candidates(description)
        return images[0]

    def generate_candidates(self, description: str) -> list[Image]:
        """Return `candidates` seeded raster images for this description."""
        from PIL import Image as PILImage

        if self._pipe is None:
            self._load_pipeline()

        category = classify_category(description)
        prompt = build_prompt(description, category=category)
        negative = build_negative_prompt(category)
        images: list[Image] = []
        try:
            for index in range(self.candidates):
                generator = self._make_generator(self.seed + index)
                result = self._run_pipeline(
                    prompt=prompt,
                    negative_prompt=negative,
                    generator=generator,
                )
                image = result.images[0]
                if not isinstance(image, PILImage.Image):
                    image = PILImage.fromarray(image)
                rgb = image.convert("RGB")
                if rgb is not image:
                    closer = getattr(image, "close", None)
                    if callable(closer):
                        try:
                            closer()
                        except Exception:
                            LOGGER.debug("failed to close diffusion raster", exc_info=True)
                images.append(rgb)
                del result
        except Exception:
            cleanup_cuda_memory(self._torch)
            self._stabilize_loaded_vae()
            raise
        return images

    def release(self) -> None:
        """Free the loaded pipeline and cached GPU memory."""
        self.unload()

    def unload(self) -> None:
        """Drop pipeline weights so a later generate() can reload them."""
        pipe = self._pipe
        self._pipe = None
        self._cpu_offload_enabled = False
        if pipe is not None:
            to_method = getattr(pipe, "to", None)
            if callable(to_method):
                try:
                    to_method("cpu")
                except Exception:
                    LOGGER.debug("failed to move diffusion pipeline to CPU during unload", exc_info=True)
            del pipe
        cleanup_cuda_memory(getattr(self, "_torch", None))

    def _pipeline_dtype(self) -> Any:
        torch = self._torch
        if self.device in {"cuda", "mps"} and hasattr(torch, "float16"):
            return torch.float16
        return getattr(torch, "float32", None)

    def _needs_fp32_vae(self) -> bool:
        family = str(self.profile.get("family") or "")
        if family in _FP32_VAE_FAMILIES:
            return True
        pipe = self._pipe
        class_name = type(pipe).__name__ if pipe is not None else ""
        if "XL" in class_name or "Flux" in class_name or "StableDiffusion3" in class_name:
            return True
        return False

    def _stabilize_loaded_vae(self) -> None:
        if self._pipe is None:
            return
        stabilize_vae_dtype(
            self._pipe,
            self._torch,
            force_fp32=self._needs_fp32_vae() and self.device in {"cuda", "mps"},
        )

    def _load_pipeline(self) -> None:
        torch = self._torch
        dtype = self._pipeline_dtype()
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "torch_dtype": dtype,
        }
        variant = detect_weight_variant(self.model_dir)
        if variant:
            load_kwargs["variant"] = variant
        try:
            pipe = _from_pretrained_with_dtype(self._pipeline_cls, str(self.model_dir), load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local diffusion weights from {self.model_dir}. "
                "Inference uses local_files_only=True and will not download models."
            ) from exc

        pipe = pipe.to(self.device)
        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)
        if getattr(pipe, "safety_checker", None) is not None:
            pipe.safety_checker = None
        enable_memory_optimizations(pipe, model_name=self.model_name, torch_module=torch)
        self._pipe = pipe
        self._cpu_offload_enabled = False
        self._stabilize_loaded_vae()
        LOGGER.info(
            "loaded diffusion model path=%s name=%s device=%s steps=%s guidance=%s resolution=%s",
            self.model_dir,
            self.model_name,
            self.device,
            self.steps,
            self.guidance_scale,
            self.resolution,
        )

    def _run_pipeline(self, *, prompt: str, negative_prompt: str, generator: Any) -> Any:
        self._stabilize_loaded_vae()
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "width": self.resolution,
            "height": self.resolution,
            "generator": generator,
        }
        try:
            return self._pipe(**kwargs)
        except Exception as exc:
            if not is_cuda_oom(exc, self._torch):
                raise
            LOGGER.warning("CUDA OOM during diffusion generate; cleaning cache and retrying")
            cleanup_cuda_memory(self._torch)
            self._stabilize_loaded_vae()
            if not self._cpu_offload_enabled and self._pipe is not None:
                self._cpu_offload_enabled = try_enable_cpu_offload(self._pipe)
                self._stabilize_loaded_vae()
            try:
                return self._pipe(**kwargs)
            except Exception:
                cleanup_cuda_memory(self._torch)
                self._stabilize_loaded_vae()
                raise

    def _make_generator(self, seed: int) -> Any:
        torch = self._torch
        # MPS does not reliably support device-side Generators; CPU is reproducible there.
        generator_device = "cpu" if self.device == "mps" else self.device
        try:
            generator = torch.Generator(device=generator_device)
        except (RuntimeError, ValueError):
            generator = torch.Generator(device="cpu")
        return generator.manual_seed(int(seed))


def _normalize_resolution(resolution: int) -> int:
    value = int(resolution)
    if value < 64:
        value = 64
    return value - (value % 8)
