"""CPU-only tests for diffusion memory safety, sampling defaults, and prompts."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from picgen.generate.diffusion import (
    MODEL_SAMPLING_PROFILES,
    PREFERRED_MODEL_DIRS,
    DiffusionBackend,
    cleanup_cuda_memory,
    detect_weight_variant,
    enable_memory_optimizations,
    find_local_model_dir,
    identify_model_name,
    is_cuda_oom,
    model_sampling_profile,
    resolve_sampling_params,
    stabilize_vae_dtype,
    try_enable_cpu_offload,
    wrap_vae_dtype_io,
)
from picgen.generate.prompts import (
    NEGATIVE_PROMPT,
    build_negative_prompt,
    build_prompt,
    classify_category,
)


class _FakeDType:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


HALF = _FakeDType("float16")
FLOAT = _FakeDType("float32")


class _FakeTensor:
    def __init__(self, dtype: _FakeDType) -> None:
        self.dtype = dtype

    def to(self, dtype: _FakeDType | None = None, **_kwargs: object) -> _FakeTensor:
        return _FakeTensor(dtype or self.dtype)


class _FakeParam:
    def __init__(self, dtype: _FakeDType) -> None:
        self.dtype = dtype


class _FakeVAE:
    def __init__(self, dtype: _FakeDType = HALF) -> None:
        self._param = _FakeParam(dtype)
        self.dtype = dtype
        self.slicing_enabled = False
        self.tiling_enabled = False
        self.decode_dtypes: list[_FakeDType] = []
        self.encode_dtypes: list[_FakeDType] = []

    def parameters(self):
        yield self._param

    def to(self, *args: object, dtype: _FakeDType | None = None, **_kwargs: object) -> _FakeVAE:
        target = dtype
        if target is None and args and isinstance(args[0], _FakeDType):
            target = args[0]
        if target is not None:
            self._param.dtype = target
            self.dtype = target
        return self

    def enable_slicing(self) -> None:
        self.slicing_enabled = True

    def enable_tiling(self) -> None:
        self.tiling_enabled = True

    def decode(self, z: _FakeTensor, *_args: object, **_kwargs: object) -> _FakeTensor:
        self.decode_dtypes.append(z.dtype)
        if z.dtype != self._param.dtype:
            raise RuntimeError("Input type (c10::Half) and bias type (float) should be the same")
        return z

    def encode(self, sample: _FakeTensor, *_args: object, **_kwargs: object) -> _FakeTensor:
        self.encode_dtypes.append(sample.dtype)
        if sample.dtype != self._param.dtype:
            raise RuntimeError("Input type (c10::Half) and bias type (float) should be the same")
        return sample


class _FakeCudaOOM(RuntimeError):
    pass


class _FakeCuda:
    OutOfMemoryError = _FakeCudaOOM

    def __init__(self) -> None:
        self.empty_cache_calls = 0
        self.ipc_collect_calls = 0

    def is_available(self) -> bool:
        return True

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1

    def ipc_collect(self) -> None:
        self.ipc_collect_calls += 1


class _FakeTorch:
    float16 = HALF
    float32 = FLOAT
    OutOfMemoryError = _FakeCudaOOM

    def __init__(self) -> None:
        self.cuda = _FakeCuda()

    class Generator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.seed_value = 0

        def manual_seed(self, seed: int) -> _FakeTorch.Generator:
            self.seed_value = int(seed)
            return self


class _FakePipe:
    def __init__(self, *, fail_times: int = 0, oom: bool = False) -> None:
        self.vae = _FakeVAE(HALF)
        self.calls: list[dict[str, object]] = []
        self.fail_times = fail_times
        self.oom = oom
        self.attention_slicing = False
        self.vae_slicing = False
        self.vae_tiling = False
        self.cpu_offload = False
        self.moved_to: list[object] = []
        self.safety_checker = object()

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.fail_times > 0:
            self.fail_times -= 1
            if self.oom:
                raise _FakeCudaOOM("CUDA out of memory. Tried to allocate 128.00 MiB")
            raise RuntimeError("synthetic generate failure")
        latent = _FakeTensor(HALF)
        self.vae.decode(latent)
        image = Image.new("RGB", (32, 32), (12, 34, 56))
        return SimpleNamespace(images=[image])

    def to(self, device: object) -> _FakePipe:
        self.moved_to.append(device)
        return self

    def set_progress_bar_config(self, disable: bool = True) -> None:
        self.progress_disabled = disable

    def enable_attention_slicing(self) -> None:
        self.attention_slicing = True

    def enable_vae_slicing(self) -> None:
        self.vae_slicing = True

    def enable_vae_tiling(self) -> None:
        self.vae_tiling = True

    def enable_model_cpu_offload(self) -> None:
        self.cpu_offload = True


def _write_sd_snapshot(root: Path, name: str, *, fp16_only: bool = False) -> Path:
    model_dir = root / name
    weight_te = "model.fp16.safetensors" if fp16_only else "model.safetensors"
    weight_unet = (
        "diffusion_pytorch_model.fp16.safetensors" if fp16_only else "diffusion_pytorch_model.safetensors"
    )
    for relative in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "text_encoder/config.json",
        "unet/config.json",
        "vae/config.json",
        f"text_encoder/{weight_te}",
        f"unet/{weight_unet}",
        f"vae/{weight_unet}",
    ):
        path = model_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "model_index.json":
            path.write_text('{"_class_name": "StableDiffusionPipeline"}', encoding="utf-8")
        else:
            path.write_bytes(b"{}")
    return model_dir


def _write_sdxl_snapshot(root: Path, name: str) -> Path:
    model_dir = _write_sd_snapshot(root, name)
    (model_dir / "model_index.json").write_text(
        '{"_class_name": "StableDiffusionXLPipeline"}',
        encoding="utf-8",
    )
    for relative in (
        "tokenizer_2/vocab.json",
        "text_encoder_2/config.json",
        "text_encoder_2/model.safetensors",
    ):
        path = model_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    return model_dir


def _write_transformer_snapshot(root: Path, name: str, class_name: str) -> Path:
    model_dir = root / name
    for relative in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        path = model_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "model_index.json":
            path.write_text(f'{{"_class_name": "{class_name}"}}', encoding="utf-8")
        else:
            path.write_bytes(b"{}")
    return model_dir


def _stub_backend(
    *,
    model_dir: Path,
    pipe: _FakePipe | None = None,
    device: str = "cuda",
    resolution: int | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
) -> DiffusionBackend:
    backend = DiffusionBackend.__new__(DiffusionBackend)
    backend.seed = 42
    backend.candidates = 1
    backend.weights_root = model_dir.parent
    backend.model_dir = model_dir
    backend.model_name = identify_model_name(model_dir)
    backend.profile = model_sampling_profile(backend.model_name)
    backend.resolution, backend.steps, backend.guidance_scale = resolve_sampling_params(
        model_dir,
        resolution=resolution,
        steps=steps,
        guidance_scale=guidance_scale,
    )
    backend._torch = _FakeTorch()
    backend._pipeline_cls = None
    backend.device = device
    backend._pipe = pipe if pipe is not None else _FakePipe()
    backend._cpu_offload_enabled = False
    return backend


@pytest.mark.parametrize(
    ("folder", "expected_name", "steps", "guidance", "resolution"),
    [
        ("sd-turbo", "sd-turbo", 4, 0.0, 384),
        ("sdxl-turbo", "sdxl-turbo", 4, 0.0, 512),
        ("SSD-1B", "SSD-1B", 20, 6.0, 768),
        ("ssd-1b", "SSD-1B", 20, 6.0, 768),
        ("sdxl-lightning", "sdxl-lightning", 4, 0.0, 512),
        ("sd3.5-medium", "sd3.5-medium", 28, 4.5, 768),
        ("flux-schnell", "flux-schnell", 4, 0.0, 768),
    ],
)
def test_per_model_sampling_defaults(
    tmp_path: Path,
    folder: str,
    expected_name: str,
    steps: int,
    guidance: float,
    resolution: int,
):
    if folder in {"sd3.5-medium", "flux-schnell"}:
        class_name = "StableDiffusion3Pipeline" if folder.startswith("sd3") else "FluxPipeline"
        model_dir = _write_transformer_snapshot(tmp_path, folder, class_name)
    elif folder in {"sdxl-turbo", "SSD-1B", "ssd-1b", "sdxl-lightning"}:
        model_dir = _write_sdxl_snapshot(tmp_path, folder)
    else:
        model_dir = _write_sd_snapshot(tmp_path, folder)

    assert identify_model_name(model_dir) == expected_name
    resolved = resolve_sampling_params(model_dir)
    assert resolved == (resolution, steps, guidance)
    profile = model_sampling_profile(expected_name)
    assert profile["steps"] == steps
    assert profile["guidance_scale"] == guidance
    assert profile["resolution"] == resolution


def test_explicit_sampling_arguments_override_model_defaults(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "SSD-1B")
    resolved = resolve_sampling_params(
        model_dir,
        resolution=384,
        steps=4,
        guidance_scale=0.0,
    )
    assert resolved == (384, 4, 0.0)

    turbo = _write_sd_snapshot(tmp_path, "sd-turbo")
    assert resolve_sampling_params(turbo, steps=8, guidance_scale=1.5, resolution=256) == (
        256,
        8,
        1.5,
    )


def test_unknown_snapshot_keeps_historical_turbo_defaults(tmp_path: Path):
    model_dir = _write_sd_snapshot(tmp_path, "custom-local-model")
    assert identify_model_name(model_dir) == "sd-turbo"
    # Pipeline class maps StableDiffusionPipeline to sd-turbo defaults.
    assert resolve_sampling_params(model_dir) == (384, 4, 0.0)


def test_model_index_sdxl_without_turbo_uses_ssd_profile(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "unnamed-sdxl")
    assert identify_model_name(model_dir) == "SSD-1B"
    assert resolve_sampling_params(model_dir) == (768, 20, 6.0)


def test_preferred_dirs_include_extra_fast_models_without_reordering_existing():
    names = [canonical for canonical, _aliases in PREFERRED_MODEL_DIRS]
    assert names[:3] == ["sd-turbo", "sdxl-turbo", "SSD-1B"]
    assert "sdxl-lightning" in names
    assert "sd3.5-medium" in names
    assert "flux-schnell" in names
    assert set(MODEL_SAMPLING_PROFILES) >= set(names)


def test_find_local_model_dir_still_prefers_sd_turbo_over_later_models(tmp_path: Path):
    _write_sdxl_snapshot(tmp_path, "SSD-1B")
    sd_turbo = _write_sd_snapshot(tmp_path, "sd-turbo")
    _write_transformer_snapshot(tmp_path, "flux-schnell", "FluxPipeline")
    assert find_local_model_dir(tmp_path) == sd_turbo


def test_find_local_model_dir_discovers_flux_and_sd3_snapshots(tmp_path: Path):
    flux = _write_transformer_snapshot(tmp_path, "flux-schnell", "FluxPipeline")
    assert find_local_model_dir(tmp_path) == flux

    other = tmp_path / "other-root"
    sd3 = _write_transformer_snapshot(other, "sd3.5-medium", "StableDiffusion3Pipeline")
    assert find_local_model_dir(other) == sd3


def test_incomplete_snapshot_is_still_rejected(tmp_path: Path):
    model_dir = tmp_path / "sd-turbo"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    assert find_local_model_dir(tmp_path) is None


def test_fp16_only_variant_detection_still_works(tmp_path: Path):
    model_dir = _write_sd_snapshot(tmp_path, "sd-turbo", fp16_only=True)
    assert detect_weight_variant(model_dir) == "fp16"
    mixed = _write_sd_snapshot(tmp_path / "mixed", "sd-turbo", fp16_only=False)
    assert detect_weight_variant(mixed) is None


def test_vae_fp32_upcast_casts_half_latents_before_decode():
    pipe = SimpleNamespace(vae=_FakeVAE(HALF))
    torch_mod = _FakeTorch()
    stabilize_vae_dtype(pipe, torch_mod, force_fp32=True)

    assert pipe.vae.dtype == FLOAT
    decoded = pipe.vae.decode(_FakeTensor(HALF))
    assert decoded.dtype == FLOAT
    encoded = pipe.vae.encode(_FakeTensor(HALF))
    assert encoded.dtype == FLOAT
    assert pipe.vae.decode_dtypes[-1] == FLOAT
    assert pipe.vae.encode_dtypes[-1] == FLOAT


def test_wrap_vae_dtype_io_is_idempotent_and_prevents_mismatch():
    vae = _FakeVAE(FLOAT)
    wrap_vae_dtype_io(vae)
    wrap_vae_dtype_io(vae)
    result = vae.decode(_FakeTensor(HALF))
    assert result.dtype == FLOAT


def test_stabilize_vae_after_simulated_oom_keeps_decode_safe():
    backend = _stub_backend(model_dir=Path("sdxl-turbo"), pipe=_FakePipe())
    backend.model_name = "sdxl-turbo"
    backend.profile = model_sampling_profile("sdxl-turbo")
    backend._stabilize_loaded_vae()
    backend._pipe.vae.to(dtype=FLOAT)
    # Simulate a dirty post-OOM state where latents stay fp16.
    image = backend.generate_candidates("a purple forest at dusk")[0]
    assert image.mode == "RGB"
    assert backend._pipe.vae.dtype == FLOAT
    assert all(dtype == FLOAT for dtype in backend._pipe.vae.decode_dtypes)


def test_memory_optimizations_enable_attention_and_vae_tiling():
    pipe = _FakePipe()
    enabled = enable_memory_optimizations(pipe)
    assert "enable_attention_slicing" in enabled
    assert pipe.attention_slicing is True
    assert pipe.vae.slicing_enabled is True
    assert pipe.vae.tiling_enabled is True


def test_cpu_offload_fallback_is_best_effort():
    pipe = _FakePipe()
    assert try_enable_cpu_offload(pipe) is True
    assert pipe.cpu_offload is True
    assert try_enable_cpu_offload(SimpleNamespace()) is False


def test_oom_recovery_retries_with_cpu_offload_and_cleans_cuda(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "sdxl-turbo")
    pipe = _FakePipe(fail_times=1, oom=True)
    backend = _stub_backend(model_dir=model_dir, pipe=pipe)
    backend._stabilize_loaded_vae()

    images = backend.generate_candidates("orange corduroy overalls")
    assert len(images) == 1
    assert pipe.cpu_offload is True
    assert backend._cpu_offload_enabled is True
    assert len(pipe.calls) == 2
    assert backend._torch.cuda.empty_cache_calls >= 1
    assert pipe.vae.dtype == FLOAT
    # A later prompt must keep working with matching VAE dtypes.
    pipe.vae.decode(_FakeTensor(HALF))


def test_non_oom_errors_still_clean_cuda_and_reraise(tmp_path: Path):
    model_dir = _write_sd_snapshot(tmp_path, "sd-turbo")
    pipe = _FakePipe(fail_times=1, oom=False)
    backend = _stub_backend(model_dir=model_dir, pipe=pipe, device="cpu")
    with pytest.raises(RuntimeError, match="synthetic generate failure"):
        backend.generate_candidates("a purple forest at dusk")
    assert backend._torch.cuda.empty_cache_calls >= 1
    assert pipe.cpu_offload is False


def test_release_and_unload_drop_pipeline_and_allow_reload(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "sdxl-turbo")
    pipe = _FakePipe()
    backend = _stub_backend(model_dir=model_dir, pipe=pipe)
    reloaded = {"count": 0}

    def _reload() -> None:
        reloaded["count"] += 1
        backend._pipe = _FakePipe()
        backend._stabilize_loaded_vae()

    backend._load_pipeline = _reload  # type: ignore[method-assign]
    backend.release()
    assert backend._pipe is None
    assert "cpu" in pipe.moved_to
    assert backend._torch.cuda.empty_cache_calls >= 1

    images = backend.generate_candidates("a lighthouse overlooking the ocean")
    assert reloaded["count"] == 1
    assert len(images) == 1

    backend.unload()
    backend.unload()
    assert backend._pipe is None


def test_generate_uses_resolved_ssd_sampling_defaults(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "SSD-1B")
    pipe = _FakePipe()
    backend = _stub_backend(model_dir=model_dir, pipe=pipe)
    backend.generate_candidates("a red fox curled asleep on a mossy fallen log")
    call = pipe.calls[0]
    assert call["num_inference_steps"] == 20
    assert call["guidance_scale"] == 6.0
    assert call["width"] == 768
    assert call["height"] == 768


def test_generate_honors_explicit_sampling_overrides(tmp_path: Path):
    model_dir = _write_sdxl_snapshot(tmp_path, "SSD-1B")
    pipe = _FakePipe()
    backend = _stub_backend(
        model_dir=model_dir,
        pipe=pipe,
        resolution=384,
        steps=6,
        guidance_scale=1.0,
    )
    backend.generate_candidates("gray wool coat with a faux fur collar")
    call = pipe.calls[0]
    assert call["num_inference_steps"] == 6
    assert call["guidance_scale"] == 1.0
    assert call["width"] == 384


def test_is_cuda_oom_detects_torch_and_message_forms():
    torch_mod = _FakeTorch()
    assert is_cuda_oom(_FakeCudaOOM("CUDA out of memory"), torch_mod) is True
    assert is_cuda_oom(RuntimeError("torch.OutOfMemoryError: CUDA out of memory"), torch_mod) is True
    assert is_cuda_oom(RuntimeError("shape mismatch"), torch_mod) is False


def test_cleanup_cuda_memory_is_safe_without_torch():
    cleanup_cuda_memory(None)
    torch_mod = _FakeTorch()
    cleanup_cuda_memory(torch_mod)
    assert torch_mod.cuda.empty_cache_calls == 1


def test_diffusion_source_uses_explicit_fp32_vae_instead_of_upcast():
    source = Path(__file__).resolve().parents[1] / "src" / "picgen" / "generate" / "diffusion.py"
    text = source.read_text(encoding="utf-8")
    assert "upcast_vae(" not in text
    assert "torch.float32" in text or "float32" in text
    assert "enable_attention_slicing" in text
    assert "enable_tiling" in text
    assert "enable_model_cpu_offload" in text
    assert "empty_cache" in text
    assert "def release" in text
    assert "def unload" in text


def test_fashion_and_abstract_prompts_include_aesthetic_guidance():
    fashion = build_prompt("gray wool coat with a faux fur collar").lower()
    assert "isolated garment only" in fashion
    assert "clean centered garment or accessory illustration" in fashion
    assert "vibrant cohesive colors" in fashion
    assert "crisp bold silhouette" in fashion
    assert "uncluttered studio background" in fashion
    assert "high figure-ground contrast" in fashion

    abstract = build_prompt("crimson rectangles forming a chaotic grid").lower()
    assert "geometric abstract composition" in abstract
    assert "bold balanced geometric composition" in abstract
    assert "harmonious color palette" in abstract
    assert "clean layered shapes" in abstract
    assert "gallery-grade graphic design" in abstract

    landscapes = build_prompt("a purple forest at dusk").lower()
    assert "wide establishing landscape" in landscapes
    assert "flat vector illustration" in landscapes


def test_negative_prompt_blocks_ocr_and_vectorization_hazards():
    negative = build_negative_prompt().lower()
    assert negative == NEGATIVE_PROMPT.lower()
    for token in (
        "text",
        "letters",
        "watermark",
        "photorealistic",
        "tiny textures",
        "messy texture",
        "photorealistic noise",
    ):
        assert token in negative

    fashion_negative = build_negative_prompt("fashion").lower()
    assert "fashion model" in fashion_negative
    abstract_negative = build_negative_prompt("abstract").lower()
    assert "busy collage" in abstract_negative
    assert classify_category("orange corduroy overalls") == "fashion"


def test_existing_category_needles_remain_backward_compatible():
    cases = [
        ("a lighthouse overlooking the ocean", "wide establishing landscape"),
        ("purple pyramids spiraling around a bronze cone", "geometric abstract composition"),
        ("orange corduroy overalls", "isolated garment only"),
        ("a barn owl perched quietly on a wooden fence post", "single animal as the clear subject"),
        ("a tall sunflower turning toward a bright window", "botanical illustration"),
        ("a loaf of crusty sourdough bread on a wooden board", "plated food still life"),
        ("a steel open-end wrench lying beside a hex bolt", "isolated tool product shot"),
        ("a small wooden sailboat with a white triangular sail", "side view of the vehicle"),
        ("a woven wicker armchair with a faded blue cushion", "isolated furniture piece"),
    ]
    for description, needle in cases:
        prompt = build_prompt(description).lower()
        assert description in prompt or description.lower() in prompt
        assert needle in prompt
        assert "unmarked clean surfaces" in prompt
        assert "blank corners" in prompt
        assert "watermark" not in prompt
        assert "no text" not in prompt


def test_stub_backend_does_not_import_network_download_helpers():
    source = Path(__file__).resolve().parents[1] / "src" / "picgen" / "generate" / "diffusion.py"
    text = source.read_text(encoding="utf-8")
    assert "snapshot_download" not in text
    assert "huggingface_hub" not in text
    assert "local_files_only" in text
    assert "download_weights" not in text


def test_missing_ml_deps_still_raise_after_sampling_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_sd_snapshot(tmp_path, "sd-turbo")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "diffusers", None)
    with pytest.raises(RuntimeError, match="requirements-ml.txt"):
        DiffusionBackend(weights_dir=tmp_path)
