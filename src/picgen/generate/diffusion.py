"""Local offline diffusion backend: description -> raster image."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from picgen.generate.prompts import build_negative_prompt, build_prompt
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
)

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

_REQUIRED_CONFIGS = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/vocab.json",
    "text_encoder/config.json",
    "unet/config.json",
    "vae/config.json",
)


def _has_component_weights(path: Path, component: str) -> bool:
    folder = path / component
    return any((folder / name).is_file() for name in _COMPONENT_WEIGHTS[component])


def _is_diffusers_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not all((path / relative).is_file() for relative in _REQUIRED_CONFIGS):
        return False
    return all(_has_component_weights(path, component) for component in _COMPONENT_WEIGHTS)


def detect_weight_variant(path: Path) -> str | None:
    """Return 'fp16' when only fp16 component weights are present."""
    has_fp16 = all(
        (path / component / names[0]).is_file() for component, names in _COMPONENT_WEIGHTS.items()
    )
    has_fp32 = all(
        (path / component / names[1]).is_file() for component, names in _COMPONENT_WEIGHTS.items()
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


def _require_ml_deps() -> tuple[Any, Any]:
    try:
        import torch
        # DiffusionPipeline reads _class_name from the local snapshot. This avoids
        # AutoPipeline imports that currently fail on torch builds without torch.jit.script.
        from diffusers import DiffusionPipeline
    except ImportError as exc:
        raise RuntimeError(ML_INSTALL_HINT) from exc
    return torch, DiffusionPipeline


class DiffusionBackend:
    """Load a local diffusion snapshot and emit PIL images. Never downloads weights."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        seed: int = 42,
        candidates: int = 1,
        resolution: int = 384,
        steps: int = 4,
        guidance_scale: float = 0.0,
    ) -> None:
        enable_offline_mode()
        self.seed = int(seed)
        self.candidates = max(1, int(candidates))
        self.resolution = _normalize_resolution(resolution)
        self.steps = max(1, int(steps))
        self.guidance_scale = float(guidance_scale)

        self.weights_root = resolve_weights_dir(weights_dir)
        self.model_dir = find_local_model_dir(self.weights_root)
        if self.model_dir is None:
            expected = expected_weights_path(self.weights_root)
            raise FileNotFoundError(
                "Diffusion weights not found. Expected a local diffusers folder at "
                f"{expected} (or sdxl-turbo / SSD-1B under {self.weights_root}). "
                "Place model files locally; inference will not download them."
            )

        self._torch, pipeline_cls = _require_ml_deps()
        self._pipeline_cls = pipeline_cls
        self.device = detect_device()
        self._pipe = None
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

        prompt = build_prompt(description)
        negative = build_negative_prompt()
        images: list[Image] = []
        for index in range(self.candidates):
            generator = self._make_generator(self.seed + index)
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative,
                num_inference_steps=self.steps,
                guidance_scale=self.guidance_scale,
                width=self.resolution,
                height=self.resolution,
                generator=generator,
            )
            image = result.images[0]
            if not isinstance(image, PILImage.Image):
                image = PILImage.fromarray(image)
            images.append(image.convert("RGB"))
        return images

    def _load_pipeline(self) -> None:
        torch = self._torch
        dtype = torch.float16 if self.device in {"cuda", "mps"} else torch.float32
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "dtype": dtype,
        }
        variant = detect_weight_variant(self.model_dir)
        if variant:
            load_kwargs["variant"] = variant
        try:
            pipe = self._pipeline_cls.from_pretrained(str(self.model_dir), **load_kwargs)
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
        self._pipe = pipe
        LOGGER.info(
            "loaded diffusion model path=%s device=%s steps=%s resolution=%s",
            self.model_dir,
            self.device,
            self.steps,
            self.resolution,
        )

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
