"""Unit tests for the Round 12 P0/P1/P2 hidden-bug audit fixes."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from picgen.eval.aesthetic import (
    _MODEL_CACHE,
    _build_predictor,
    encode_clip_text_features,
    find_aesthetic_weights,
    l2_normalize_features,
    score_aesthetic,
)
from picgen.generate.diffusion import (
    DiffusionBackend,
    _from_pretrained_with_dtype,
    enable_memory_optimizations,
)
from picgen.generate.pipeline import DiffusionSvgBackend
from picgen.generate.prompts import (
    ANTI_TEXT_SUFFIX,
    FASHION_ISOLATION_HINT,
    STYLE_SUFFIX,
    build_prompt,
)
from picgen.model import Model, _DIFFUSION_BACKEND_KEYS
from picgen.postprocess.metric_opt import (
    clip_text_image_alignment,
    score_generation_candidate,
    score_generation_view,
)
from picgen.runtime.offline import enable_offline_mode
from picgen.runtime.timeout import run_with_timeout, run_with_timeout_status
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import sanitize_svg

CLEAN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#f2c14e"/>'
    '<circle cx="192" cy="192" r="80" fill="#2f5d50"/>'
    "</svg>"
)
LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
HIGH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    "</svg>"
)


class _FakeDType:
    def __init__(self, name: str) -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDType) and self.name == other.name


HALF = _FakeDType("float16")
FLOAT = _FakeDType("float32")


class _RecordingPipe:
    def __init__(self) -> None:
        self.attention_slicing = False
        self.vae = SimpleNamespace(
            enable_slicing=lambda: None,
            enable_tiling=lambda: None,
        )

    def enable_attention_slicing(self) -> None:
        self.attention_slicing = True

    def enable_vae_slicing(self) -> None:
        return None

    def enable_vae_tiling(self) -> None:
        return None


class _CudaProps:
    def __init__(self, total_memory: int) -> None:
        self.total_memory = total_memory


class _FakeCuda:
    def __init__(self, total_memory: int, available: bool = True) -> None:
        self._total = total_memory
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def get_device_properties(self, _index: int) -> _CudaProps:
        return _CudaProps(self._total)


class _FakeTorchCuda:
    def __init__(self, total_memory: int) -> None:
        self.cuda = _FakeCuda(total_memory)


class _FakeFeature:
    def __init__(self, values, device="cpu", dtype="float32"):
        import numpy as np

        self._array = np.asarray(values, dtype=np.float32)
        self.shape = self._array.shape
        self.ndim = self._array.ndim
        self.device = device
        self.dtype = dtype

    def norm(self, dim=-1, keepdim=True):
        import numpy as np

        norms = np.linalg.norm(self._array, axis=dim, keepdims=keepdim)
        return _FakeFeature(norms, device=self.device, dtype=self.dtype)

    def clamp(self, min=None, max=None):
        import numpy as np

        array = self._array
        if min is not None:
            array = np.maximum(array, min)
        if max is not None:
            array = np.minimum(array, max)
        return _FakeFeature(array, device=self.device, dtype=self.dtype)

    def to(self, device=None, dtype=None, **_kwargs):
        target_device = self.device if device is None else device
        target_dtype = self.dtype if dtype is None else dtype
        return _FakeFeature(self._array, device=target_device, dtype=target_dtype)

    def float(self):
        return self.to(dtype="float32")

    def reshape(self, *shape):
        return _FakeFeature(self._array.reshape(*shape), device=self.device, dtype=self.dtype)

    def sum(self, dim=-1):
        return _FakeFeature(self._array.sum(axis=dim), device=self.device, dtype=self.dtype)

    def item(self) -> float:
        return float(self._array.reshape(-1)[0])

    def __getitem__(self, index):
        item = self._array[index]
        if getattr(item, "ndim", 0) == 0:
            return _FakeFeature([float(item)], device=self.device, dtype=self.dtype)
        return _FakeFeature(item, device=self.device, dtype=self.dtype)

    def __mul__(self, other):
        other_array = other._array if isinstance(other, _FakeFeature) else other
        return _FakeFeature(self._array * other_array, device=self.device, dtype=self.dtype)

    def __truediv__(self, other):
        other_array = other._array if isinstance(other, _FakeFeature) else other
        return _FakeFeature(self._array / other_array, device=self.device, dtype=self.dtype)


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, text=None, images=None, return_tensors=None, padding=None, truncation=None, max_length=None):
        payload = {
            "text": text,
            "images": images,
            "return_tensors": return_tensors,
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
        }
        self.calls.append(payload)
        result = {}
        if images is not None:
            result["pixel_values"] = _FakeFeature([[0.1, 0.2, 0.3, 0.4]])
        if text is not None:
            result["input_ids"] = _FakeFeature([[1, 2, 3]], dtype="int64")
            result["attention_mask"] = _FakeFeature([[1, 1, 1]], dtype="int64")
        return result


class _FakeClipModel:
    def __init__(self, device="cpu", dtype="float32") -> None:
        self.device = device
        self.dtype = dtype
        self.image_calls = 0
        self.text_calls = 0
        self.moved_to: list[tuple] = []

    def to(self, device=None, dtype=None, **_kwargs):
        if device is not None:
            self.device = device if isinstance(device, str) else str(device)
        if dtype is not None:
            self.dtype = dtype
        self.moved_to.append((self.device, self.dtype))
        return self

    def eval(self):
        return self

    def get_image_features(self, **kwargs):
        self.image_calls += 1
        pixel_values = kwargs.get("pixel_values")
        device = getattr(pixel_values, "device", self.device)
        dtype = getattr(pixel_values, "dtype", self.dtype)
        return _FakeFeature([[0.2, -0.4, 0.8, 0.1]], device=device, dtype=dtype)

    def get_text_features(self, **_kwargs):
        self.text_calls += 1
        return _FakeFeature([[0.1, 0.2, 0.3, 0.4]], device=self.device, dtype=self.dtype)


class _FakePredictor:
    class linear:
        in_features = 4

    def __init__(self, device="cpu", dtype="float32") -> None:
        self.device = device
        self.dtype = dtype
        self.seen_dtype = None
        self.seen_device = None

    def to(self, device=None, dtype=None, **_kwargs):
        if device is not None:
            self.device = device if isinstance(device, str) else str(device)
        if dtype is not None:
            self.dtype = dtype
        return self

    def eval(self):
        return self

    def parameters(self):
        yield SimpleNamespace(device=self.device, dtype=self.dtype)

    def __call__(self, features):
        self.seen_dtype = getattr(features, "dtype", None)
        self.seen_device = getattr(features, "device", None)
        array = features._array if isinstance(features, _FakeFeature) else features
        score = float(array.reshape(-1)[:4].mean())
        return _FakeFeature([score], device=self.device, dtype=self.dtype)


class _FakeTorch:
    float16 = HALF
    float32 = FLOAT

    class no_grad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class inference_mode:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False


def _clip_bundle(*, device="cpu", dtype="float32") -> dict:
    return {
        "torch": _FakeTorch(),
        "processor": _FakeProcessor(),
        "clip_model": _FakeClipModel(device=device, dtype=dtype),
        "predictor": _FakePredictor(device=device, dtype="float32"),
        "device": device,
        "dtype": dtype,
    }


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates
        self.calls = 0
        self.sleep_after_first = 0.0

    def generate_candidates(self, description: str):
        self.calls += 1
        if self.calls == 1:
            return [Image.new("RGB", (32, 32), "#111111")]
        if self.sleep_after_first:
            time.sleep(self.sleep_after_first)
        return [Image.new("RGB", (32, 32), "#eeeeee")]


def _fake_image_to_svg(image: Image.Image) -> str:
    pixel = image.getpixel((0, 0))
    return LOW_SVG if pixel[0] < 128 else HIGH_SVG


def _fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **_kwargs):
    final = 0.25 if svg_code == LOW_SVG else 0.9
    return {"final": final, "svg_bytes": len(svg_code.encode("utf-8")), "ocr_penalty": 1.0}


# --- P0-1 -----------------------------------------------------------------


def test_from_pretrained_prefers_torch_dtype_for_old_diffusers():
    seen: list[dict] = []

    class OldPipeline:
        @staticmethod
        def from_pretrained(path, local_files_only=False, torch_dtype=None, variant=None):
            seen.append(
                {
                    "path": path,
                    "torch_dtype": torch_dtype,
                    "local_files_only": local_files_only,
                    "variant": variant,
                }
            )
            return SimpleNamespace(dtype=torch_dtype)

    pipe = _from_pretrained_with_dtype(
        OldPipeline,
        "sd-turbo",
        {"local_files_only": True, "torch_dtype": HALF},
    )
    assert pipe.dtype == HALF
    assert seen[0]["torch_dtype"] == HALF


def test_from_pretrained_falls_back_to_dtype_for_new_diffusers():
    seen: list[dict] = []

    class NewPipeline:
        @staticmethod
        def from_pretrained(path, local_files_only=False, dtype=None, variant=None, **kwargs):
            if "torch_dtype" in kwargs:
                raise TypeError("from_pretrained() got an unexpected keyword argument 'torch_dtype'")
            seen.append({"dtype": dtype, "kwargs": kwargs})
            return SimpleNamespace(dtype=dtype)

    pipe = _from_pretrained_with_dtype(
        NewPipeline,
        "sd-turbo",
        {"local_files_only": True, "torch_dtype": HALF},
    )
    assert pipe.dtype == HALF
    assert seen[0]["dtype"] == HALF


# --- P0-2 -----------------------------------------------------------------


def test_clip_bundle_moves_to_cuda_float16(monkeypatch, tmp_path: Path):
    clip_dir = tmp_path / "clip-vit-large-patch14"
    clip_dir.mkdir()
    (clip_dir / "config.json").write_text("{}", encoding="utf-8")
    (clip_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (clip_dir / "model.safetensors").write_bytes(b"fake")
    aesthetic = tmp_path / "sac+logos+ava1-l14-linearMSE.pth"
    aesthetic.write_bytes(b"fake")

    clip_model = _FakeClipModel(device="cpu", dtype="float32")
    predictor = _FakePredictor(device="cpu", dtype="float32")

    class FakeClipModelLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return clip_model

    class FakeProcessorLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _FakeProcessor()

    fake_torch = _FakeTorch()
    fake_torch.load = lambda *_args, **_kwargs: {"weight": SimpleNamespace(shape=(1, 4)), "bias": SimpleNamespace(shape=(1,))}

    monkeypatch.setattr("picgen.eval.aesthetic.find_clip_dir", lambda weights_dir=None: clip_dir)
    monkeypatch.setattr("picgen.eval.aesthetic.find_aesthetic_weights", lambda weights_dir=None: aesthetic)
    monkeypatch.setattr("picgen.eval.aesthetic.detect_device", lambda prefer=None: "cuda")
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(
        __import__("sys").modules,
        "transformers",
        SimpleNamespace(CLIPModel=FakeClipModelLoader, CLIPProcessor=FakeProcessorLoader),
    )
    monkeypatch.setattr(
        "picgen.eval.aesthetic._build_predictor",
        lambda *_args, **_kwargs: predictor,
    )

    from picgen.eval import aesthetic as aesthetic_mod

    aesthetic_mod._MODEL_CACHE.clear()
    bundle = aesthetic_mod._load_clip_aesthetic(tmp_path)
    assert bundle is not None
    assert bundle["device"] == "cuda"
    assert clip_model.device == "cuda"
    assert clip_model.dtype == HALF
    assert predictor.device == "cuda"


def test_clip_bundle_falls_back_to_cpu_float32(monkeypatch, tmp_path: Path):
    clip_dir = tmp_path / "clip-vit-large-patch14"
    clip_dir.mkdir()
    aesthetic = tmp_path / "aesthetic.pth"
    aesthetic.write_bytes(b"fake")
    clip_model = _FakeClipModel()
    predictor = _FakePredictor()

    class FakeClipModelLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return clip_model

    class FakeProcessorLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _FakeProcessor()

    fake_torch = _FakeTorch()
    fake_torch.load = lambda *_args, **_kwargs: {"weight": SimpleNamespace(shape=(1, 4)), "bias": SimpleNamespace(shape=(1,))}
    monkeypatch.setattr("picgen.eval.aesthetic.find_clip_dir", lambda weights_dir=None: clip_dir)
    monkeypatch.setattr("picgen.eval.aesthetic.find_aesthetic_weights", lambda weights_dir=None: aesthetic)
    monkeypatch.setattr("picgen.eval.aesthetic.detect_device", lambda prefer=None: "cpu")
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(
        __import__("sys").modules,
        "transformers",
        SimpleNamespace(CLIPModel=FakeClipModelLoader, CLIPProcessor=FakeProcessorLoader),
    )
    monkeypatch.setattr("picgen.eval.aesthetic._build_predictor", lambda *_args, **_kwargs: predictor)

    from picgen.eval import aesthetic as aesthetic_mod

    aesthetic_mod._MODEL_CACHE.clear()
    bundle = aesthetic_mod._load_clip_aesthetic(tmp_path)
    assert bundle["device"] == "cpu"
    assert clip_model.dtype == FLOAT
    assert predictor.device == "cpu"


def test_score_generation_view_reuses_image_features(monkeypatch):
    bundle = _clip_bundle()
    monkeypatch.setattr("picgen.postprocess.metric_opt._load_clip_aesthetic", lambda weights_dir=None: bundle)
    monkeypatch.setattr("picgen.eval.aesthetic._load_clip_aesthetic", lambda weights_dir=None: bundle)

    metrics = score_generation_view(CLEAN_SVG, description="a green circle on yellow")
    assert metrics["aesthetic_source"] == "clip"
    assert metrics["vqa_source"] == "clip"
    assert bundle["clip_model"].image_calls == 1
    assert bundle["clip_model"].text_calls == 1
    assert bundle["predictor"].seen_dtype == "float32"


def test_text_features_are_cached_per_prompt(monkeypatch):
    bundle = _clip_bundle()
    monkeypatch.setattr("picgen.eval.aesthetic._load_clip_aesthetic", lambda weights_dir=None: bundle)
    first = encode_clip_text_features("a green circle", weights_dir=None, bundle=bundle)
    second = encode_clip_text_features("a green circle", weights_dir=None, bundle=bundle)
    assert first is second
    assert bundle["clip_model"].text_calls == 1
    encode_clip_text_features("a blue square", weights_dir=None, bundle=bundle)
    assert bundle["clip_model"].text_calls == 2


def test_dual_view_renders_svg_once(monkeypatch):
    renders = {"count": 0}
    real_render = __import__("picgen.postprocess.metric_opt", fromlist=["_render_svg_image"])._render_svg_image

    def counting_render(svg: str):
        renders["count"] += 1
        return real_render(svg)

    monkeypatch.setattr("picgen.postprocess.metric_opt._render_svg_image", counting_render)
    metrics = score_generation_candidate(
        CLEAN_SVG,
        description="a green circle on yellow",
        preprocess_aware_rerank=True,
    )
    assert metrics["dual_view"] is True
    assert renders["count"] == 1


# --- P0-3 -----------------------------------------------------------------


def test_long_prompt_passes_clip_truncation(monkeypatch):
    bundle = _clip_bundle()
    monkeypatch.setattr("picgen.postprocess.metric_opt._load_clip_aesthetic", lambda weights_dir=None: bundle)
    monkeypatch.setattr("picgen.eval.aesthetic._load_clip_aesthetic", lambda weights_dir=None: bundle)
    prompt = " ".join(["watercolor"] * 120)
    image = Image.new("RGB", (32, 32), "#336699")
    score = clip_text_image_alignment(image, prompt)
    assert score is not None
    text_calls = [call for call in bundle["processor"].calls if call["text"] is not None]
    assert text_calls
    assert text_calls[0]["truncation"] is True
    assert text_calls[0]["max_length"] == 77


def test_clip_alignment_logs_fallback(monkeypatch, caplog):
    bundle = _clip_bundle()

    def boom(*_args, **_kwargs):
        raise RuntimeError("clip-alignment-boom")

    monkeypatch.setattr("picgen.postprocess.metric_opt._load_clip_aesthetic", lambda weights_dir=None: bundle)
    monkeypatch.setattr("picgen.postprocess.metric_opt.encode_clip_image_features", boom)
    with caplog.at_level(logging.WARNING, logger="picgen.postprocess.metric_opt"):
        score = clip_text_image_alignment(Image.new("RGB", (16, 16), "#abcdef"), "a red circle")
    assert score is None
    assert "CLIP alignment failed; falling back to proxy" in caplog.text
    assert "clip-alignment-boom" in caplog.text


# --- P0-4 / P1-2 ----------------------------------------------------------


def test_timeout_status_distinguishes_timeout_and_error():
    def slow() -> str:
        time.sleep(1.0)
        return "done"

    def boom() -> str:
        raise RuntimeError("worker-crash")

    _value, timeout_status = run_with_timeout_status(slow, 0.1, "fallback")
    _value, error_status = run_with_timeout_status(boom, 1.0, "fallback")
    _value, ok_status = run_with_timeout_status(lambda: "ok", 1.0, "fallback")
    assert timeout_status == "timeout"
    assert error_status == "error"
    assert ok_status == "ok"
    _legacy, failed = run_with_timeout(lambda: "ok", 1.0, "fallback")
    assert failed is False


def test_cross_prompt_timeout_does_not_reuse_previous_svg(monkeypatch):
    class SlowFirst(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.3)
                return [Image.new("RGB", (32, 32), "#111111")]
            time.sleep(1.5)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = SlowFirst(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    model = Model(backend="diffusion", timeout_seconds=0.25, candidates=2)
    first = model.predict("first prompt keeps a candidate")
    assert first == LOW_SVG

    class EmptyImmediately(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            return []

    empty = EmptyImmediately(candidates=1)
    model._backend.diffusion = empty
    started = time.perf_counter()
    second = model.predict("second prompt fails immediately")
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert second == DEFAULT_SVG
    assert second != LOW_SVG
    assert model.last_fallback_reason in {"timeout", "error", "timeout_kept_best_candidate"}
    assert model.last_fallback_reason != "ok"


def test_predict_distinguishes_timeout_and_error_fallback_reasons(monkeypatch):
    class SlowFirst(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.3)
                return [Image.new("RGB", (32, 32), "#111111")]
            time.sleep(1.5)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = SlowFirst(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    timeout_model = Model(backend="diffusion", timeout_seconds=0.25, candidates=2)
    svg = timeout_model.predict("slow second candidate")
    assert svg == LOW_SVG
    assert timeout_model.last_fallback_reason == "timeout_kept_best_candidate"

    class BoomAfterFirst(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                return [Image.new("RGB", (32, 32), "#111111")]
            raise RuntimeError("candidate-two-crashed")

    boom = BoomAfterFirst(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: boom)
    error_model = Model(backend="diffusion", timeout_seconds=5, candidates=2)
    recovered = error_model.predict("second candidate crashes")
    SVGConstraints().validate_svg(recovered)
    assert recovered == LOW_SVG
    assert error_model.last_fallback_reason == "error_kept_best_candidate"
    assert error_model.last_fallback_reason != "ok"


def test_model_time_budget_stops_before_hard_timeout(monkeypatch):
    class SlowSecond(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.12)
                return [Image.new("RGB", (32, 32), "#111111")]
            time.sleep(0.8)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = SlowSecond(candidates=3)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    model = Model(
        backend="diffusion",
        timeout_seconds=5.0,
        candidates=3,
        time_budget_s=0.10,
        preprocess_aware_rerank=False,
    )
    started = time.perf_counter()
    svg = model.predict("budgeted prompt")
    elapsed = time.perf_counter() - started
    assert svg == LOW_SVG
    assert fake.calls == 1
    assert elapsed < 1.0
    assert model.last_fallback_reason == "ok"


# --- P1-1 / P1-3 ----------------------------------------------------------


def test_clip_load_failure_is_logged(monkeypatch, tmp_path: Path, caplog):
    clip_dir = tmp_path / "clip-vit-large-patch14"
    clip_dir.mkdir()
    aesthetic = tmp_path / "aesthetic.pth"
    aesthetic.write_bytes(b"not-a-real-checkpoint")
    monkeypatch.setattr("picgen.eval.aesthetic.find_clip_dir", lambda weights_dir=None: clip_dir)
    monkeypatch.setattr("picgen.eval.aesthetic.find_aesthetic_weights", lambda weights_dir=None: aesthetic)

    fake_torch = _FakeTorch()

    def boom_load(*_args, **_kwargs):
        raise RuntimeError("bad-aesthetic-weights")

    fake_torch.load = boom_load

    class FakeClipModelLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _FakeClipModel()

    class FakeProcessorLoader:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return _FakeProcessor()

    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(
        __import__("sys").modules,
        "transformers",
        SimpleNamespace(CLIPModel=FakeClipModelLoader, CLIPProcessor=FakeProcessorLoader),
    )
    from picgen.eval import aesthetic as aesthetic_mod

    aesthetic_mod._MODEL_CACHE.clear()
    with caplog.at_level(logging.ERROR, logger="picgen.eval.aesthetic"):
        bundle = aesthetic_mod._load_clip_aesthetic(tmp_path)
    assert bundle is None
    assert "Failed to load CLIP aesthetic bundle" in caplog.text
    assert "bad-aesthetic-weights" in caplog.text


def test_score_aesthetic_uses_model_cache_without_rescanning(monkeypatch):
    scans = {"count": 0}

    def counting_missing(weights_dir=None):
        scans["count"] += 1
        return ["clip-vit-large-patch14"]

    monkeypatch.setattr("picgen.eval.aesthetic.missing_aesthetic_models", counting_missing)
    image = Image.new("RGB", (16, 16), "#445566")
    cache_key = str(__import__("picgen.runtime.offline", fromlist=["resolve_weights_dir"]).resolve_weights_dir(None))
    _MODEL_CACHE[cache_key] = None
    first = score_aesthetic(image)
    second = score_aesthetic(image)
    assert first["source"] == "proxy"
    assert second["source"] == "proxy"
    assert scans["count"] <= 1


def test_find_aesthetic_weights_does_not_rglob_kaggle_input(tmp_path: Path, monkeypatch):
    huge = tmp_path / "kaggle-input"
    huge.mkdir()
    nested = huge / "deep" / "tree" / "aesthetic_hidden.pth"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"hidden")
    monkeypatch.setattr("picgen.eval.aesthetic._HUGE_WEIGHT_ROOTS", {huge.resolve()})
    monkeypatch.setattr(
        "picgen.eval.aesthetic.candidate_weight_roots",
        lambda weights_dir=None: [huge],
    )
    assert find_aesthetic_weights(huge) is None


# --- P1-4 -----------------------------------------------------------------


def test_sd_turbo_skips_attention_slicing_when_vram_at_least_8gb():
    pipe = _RecordingPipe()
    enabled = enable_memory_optimizations(
        pipe,
        model_name="sd-turbo",
        torch_module=_FakeTorchCuda(8 * 1024**3),
    )
    assert "enable_attention_slicing" not in enabled
    assert pipe.attention_slicing is False


def test_sd_turbo_keeps_attention_slicing_below_8gb():
    pipe = _RecordingPipe()
    enabled = enable_memory_optimizations(
        pipe,
        model_name="sd-turbo",
        torch_module=_FakeTorchCuda(6 * 1024**3),
    )
    assert "enable_attention_slicing" in enabled
    assert pipe.attention_slicing is True


def test_generate_candidates_does_not_cleanup_after_every_success(tmp_path: Path):
    from tests.test_diffusion_optimization import _FakePipe, _stub_backend, _write_sd_snapshot

    model_dir = _write_sd_snapshot(tmp_path, "sd-turbo")
    pipe = _FakePipe()
    backend = _stub_backend(model_dir=model_dir, pipe=pipe)
    backend.generate_candidates("a purple forest at dusk")
    backend.generate_candidates("a snowy plain")
    assert backend._torch.cuda.empty_cache_calls == 0


# --- P1-5 -----------------------------------------------------------------


def test_failed_render_candidates_are_not_selected(monkeypatch):
    fake = FakeDiffusion(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)

    def fake_view(svg, description="", questions=None, item_id="", weights_dir=None, apply_preprocess=False, **_kwargs):
        if svg == HIGH_SVG:
            return {
                "final": 0.99,
                "aesthetic": 0.99,
                "vqa": 0.99,
                "ocr_penalty": 1.0,
                "svg_bytes": len(svg.encode("utf-8")),
                "fail_reason": "render_failed",
                "apply_preprocess": bool(apply_preprocess),
            }
        return {
            "final": 0.40,
            "aesthetic": 0.40,
            "vqa": 0.40,
            "ocr_penalty": 1.0,
            "svg_bytes": len(svg.encode("utf-8")),
            "fail_reason": None,
            "apply_preprocess": bool(apply_preprocess),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_generation_view", fake_view)
    backend = DiffusionSvgBackend(candidates=2, preprocess_aware_rerank=False)
    svg = backend.generate("prefer a renderable candidate")
    assert svg == LOW_SVG
    assert svg != HIGH_SVG


def test_all_failed_renders_fall_back_to_default_svg(monkeypatch):
    fake = FakeDiffusion(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", lambda image: HIGH_SVG)
    monkeypatch.setattr(
        "picgen.generate.pipeline.score_generation_view",
        lambda svg, **kwargs: {
            "final": 0.99,
            "svg_bytes": len(svg.encode("utf-8")),
            "fail_reason": "render_failed",
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        },
    )
    model = Model(backend="diffusion", timeout_seconds=5, candidates=2, preprocess_aware_rerank=False)
    svg = model.predict("every candidate fails to render")
    assert svg == DEFAULT_SVG
    assert model.last_fallback is True
    assert model.last_fallback_reason != "ok"


# --- P1-6 -----------------------------------------------------------------


def test_clothing_and_plain_matches_use_word_boundaries():
    harvest = build_prompt("a harvest moon over quiet fields", category="landscapes").lower()
    airplane = build_prompt("a red airplane flying over water", category="vehicles").lower()
    snowy = build_prompt("a snowy plain", category="landscapes").lower()
    coat = build_prompt("gray wool coat with a faux fur collar", category="fashion").lower()
    peacoat = build_prompt("a navy wool peacoat with brass buttons", category="fashion").lower()

    assert FASHION_ISOLATION_HINT not in harvest
    assert "wide empty landscape, open horizon" not in airplane
    assert "wide empty landscape, open horizon" in snowy
    assert coat.count(FASHION_ISOLATION_HINT) == 2
    assert peacoat.count(FASHION_ISOLATION_HINT) == 2


def test_checker_hint_requires_fashion_route():
    fashion = build_prompt("black and white checkered pants", category="fashion").lower()
    landscape = build_prompt("a checkered picnic blanket on the grass", category="landscapes").lower()
    assert "the garment itself has a checker pattern" in fashion
    assert "the garment itself has a checker pattern" not in landscape


def test_prompt_budget_preserves_description_and_anti_text_suffix():
    description = " ".join(["ornate"] * 40) + " ceremonial tapestry"
    extras = [
        STYLE_SUFFIX,
        "wide establishing landscape",
        "clear horizon and layered depth",
        "simple sky and ground planes",
        "natural limited palette",
        "centered clothing item",
        FASHION_ISOLATION_HINT,
    ]
    from picgen.generate.prompts import _fit_prompt_word_budget

    prompt = _fit_prompt_word_budget(description, extras)
    assert description in prompt
    assert ANTI_TEXT_SUFFIX in prompt
    assert "no text, no letters, no watermark" in prompt


# --- P2 -------------------------------------------------------------------


def test_l2_normalize_clamps_zero_vectors():
    zero = _FakeFeature([[0.0, 0.0, 0.0, 0.0]])
    normed = l2_normalize_features(zero)
    assert all(value == 0.0 for value in normed._array.reshape(-1))


def test_predictor_state_dict_mismatch_raises():
    class _Keys:
        def __init__(self, missing, unexpected):
            self.missing_keys = missing
            self.unexpected_keys = unexpected

    class _Linear:
        def __init__(self, *_args, **_kwargs):
            pass

    class _Dropout:
        def __init__(self, *_args, **_kwargs):
            pass

    class _Sequential:
        def __init__(self, *_parts):
            pass

        def __getitem__(self, index):
            return SimpleNamespace(in_features=4)

    class _Module:
        def load_state_dict(self, *_args, **_kwargs):
            return _Keys(["layers.8.weight"], ["extra.weight"])

        def eval(self):
            return self

    fake_torch = SimpleNamespace(
        nn=SimpleNamespace(
            Module=_Module,
            Linear=_Linear,
            Dropout=_Dropout,
            Sequential=_Sequential,
        )
    )
    with pytest.raises(ValueError, match="mismatch"):
        _build_predictor(
            fake_torch,
            4,
            {"layers.0.weight": object(), "layers.0.bias": object()},
        )


def test_text_risk_keys_are_forwarded_to_diffusion_backend(monkeypatch):
    seen: dict = {}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            seen.clear()
            seen.update(kwargs)

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    assert "text_risk_penalty" in _DIFFUSION_BACKEND_KEYS
    assert "text_risk_penalty_strength" in _DIFFUSION_BACKEND_KEYS
    Model(
        backend="diffusion",
        timeout_seconds=5,
        text_risk_penalty=True,
        text_risk_penalty_strength=0.5,
    )
    assert seen.get("text_risk_penalty") is True
    assert seen.get("text_risk_penalty_strength") == 0.5


def test_sanitize_strips_xml_namespace_prefixes():
    prefixed = (
        '<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
        '<ns0:rect x="0" y="0" width="64" height="64" fill="#224466"/>'
        '<ns0:circle cx="32" cy="32" r="10" fill="#f2c14e"/>'
        "</ns0:svg>"
    )
    cleaned = sanitize_svg(prefixed)
    SVGConstraints().validate_svg(cleaned)
    assert cleaned.strip().startswith("<svg")
    assert "ns0:" not in cleaned
    assert "<rect" in cleaned
    assert "<circle" in cleaned


def test_offline_mode_sets_diffusers_offline(monkeypatch):
    monkeypatch.delenv("DIFFUSERS_OFFLINE", raising=False)
    enable_offline_mode()
    import os

    assert os.environ.get("DIFFUSERS_OFFLINE") == "1"
