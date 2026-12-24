"""CPU-only mocked tests for shared PaliGemma GPU loading."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

T4_VRAM_BYTES = 15_636_086_784  # 14.56 GiB, typical Tesla T4
GIB = 1024**3


class FakeTensor:
    def __init__(self, data, device="cpu", dtype="int64", floating=False):
        self.data = data
        self.device = device
        self.dtype = dtype
        self._floating = floating
        self.moved_to: list[tuple[object, object]] = []
        if isinstance(data, list) and data and isinstance(data[0], list):
            self.shape = (len(data), len(data[0]))
        elif isinstance(data, list):
            self.shape = (len(data),)
        else:
            self.shape = ()

    def is_floating_point(self) -> bool:
        return self._floating

    def to(self, device=None, dtype=None, **kwargs):
        if device is None:
            device = kwargs.get("device")
        if dtype is None:
            dtype = kwargs.get("dtype")
        moved = FakeTensor(
            self.data,
            device=self.device if device is None else device,
            dtype=self.dtype if dtype is None else dtype,
            floating=self._floating,
        )
        self.moved_to.append((device, dtype))
        moved.moved_to = self.moved_to
        return moved

    def detach(self):
        return self

    def cpu(self):
        return self.to(device="cpu")

    def __getitem__(self, index):
        item = self.data[index]
        if isinstance(item, list):
            return FakeTensor(item, device=self.device, dtype=self.dtype, floating=self._floating)
        return item


class FakeCuda:
    def __init__(self, device_memories: list[int] | None = None, available: bool = False):
        self.device_memories = list(device_memories or [])
        self._available = available
        self.empty_cache_calls = 0
        self.ipc_collect_calls = 0

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return len(self.device_memories)

    def get_device_properties(self, index: int):
        return SimpleNamespace(total_memory=self.device_memories[index])

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1

    def ipc_collect(self) -> None:
        self.ipc_collect_calls += 1


class FakeMpsBackend:
    def __init__(self, available: bool = False):
        self._available = available

    def is_available(self) -> bool:
        return self._available


class FakeTorch(types.ModuleType):
    def __init__(
        self,
        *,
        cuda_memories: list[int] | None = None,
        cuda_available: bool = False,
        mps_available: bool = False,
    ):
        super().__init__("torch")
        self.float16 = "float16"
        self.float32 = "float32"
        self.cuda = FakeCuda(cuda_memories, available=cuda_available)
        self.backends = SimpleNamespace(mps=FakeMpsBackend(mps_available))
        self.mps = SimpleNamespace(empty_cache=lambda: None)

    def inference_mode(self):
        return _NullContext()

    def no_grad(self):
        return _NullContext()

    def softmax(self, values, dim=-1):
        return values


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class FakeProcessor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(encode=lambda letter, add_special_tokens=False: [7])
        self.last_inputs = None

    def __call__(self, text=None, images=None, return_tensors=None):
        self.last_inputs = {
            "input_ids": FakeTensor([[1, 2, 3, 4]], dtype="int64", floating=False),
            "attention_mask": FakeTensor([[1, 1, 1, 1]], dtype="int64", floating=False),
            "pixel_values": FakeTensor([[0.1, 0.2]], dtype="float32", floating=True),
        }
        return self.last_inputs

    def decode(self, token_ids, skip_special_tokens=True):
        return "OCRTEXT"


class FakeModel:
    def __init__(self, device="cpu", device_map=None, fail_generate=False, fail_forward=False):
        self.device = device
        self.hf_device_map = device_map
        self.dtype = "float16" if device != "cpu" else "float32"
        self.eval_called = False
        self.generate_inputs = None
        self.forward_inputs = None
        self.fail_generate = fail_generate
        self.fail_forward = fail_forward
        self.to_device = None

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        self.to_device = device
        self.device = device
        return self

    def parameters(self):
        yield SimpleNamespace(device=self.device, dtype=self.dtype)

    def generate(self, **inputs):
        self.generate_inputs = inputs
        if self.fail_generate:
            raise RuntimeError("ocr generate boom")
        return [list(range(8))]

    def __call__(self, **inputs):
        self.forward_inputs = inputs
        if self.fail_forward:
            raise RuntimeError("vqa forward boom")
        logits = _FakeLogits()
        return SimpleNamespace(logits=logits)


class _FakeLogits:
    def __getitem__(self, index):
        return self

    def __len__(self):
        return 2

    def item(self):
        return 0.91


class LoadRecorder:
    def __init__(self):
        self.processor_calls: list[tuple[tuple, dict]] = []
        self.model_calls: list[tuple[tuple, dict]] = []
        self.processor = FakeProcessor()
        self.model = FakeModel()
        self.fail_load = False
        self.fail_generate = False
        self.fail_forward = False

    def processor_from_pretrained(self, *_args, **kwargs):
        self.processor_calls.append((_args, kwargs))
        return self.processor

    def model_from_pretrained(self, *_args, **kwargs):
        self.model_calls.append((_args, kwargs))
        if self.fail_load:
            raise RuntimeError("weights unreadable")
        device_map = kwargs.get("device_map")
        model = FakeModel(
            device="cuda:0" if device_map == "auto" or kwargs.get("torch_dtype") == "float16" else "cpu",
            device_map={"model.embed_tokens": 0, "lm_head": 1} if device_map == "auto" else None,
            fail_generate=self.fail_generate,
            fail_forward=self.fail_forward,
        )
        self.model = model
        return model


def _install_fake_ml(
    monkeypatch: pytest.MonkeyPatch,
    recorder: LoadRecorder,
    torch_module: FakeTorch,
    *,
    bitsandbytes: bool = False,
) -> None:
    transformers = types.ModuleType("transformers")

    class AutoProcessor:
        from_pretrained = staticmethod(recorder.processor_from_pretrained)

    class PaliGemmaForConditionalGeneration:
        from_pretrained = staticmethod(recorder.model_from_pretrained)

    class BitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    transformers.AutoProcessor = AutoProcessor
    transformers.PaliGemmaForConditionalGeneration = PaliGemmaForConditionalGeneration
    transformers.BitsAndBytesConfig = BitsAndBytesConfig

    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    if bitsandbytes:
        monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    else:
        monkeypatch.setitem(sys.modules, "bitsandbytes", None)


def _write_fake_paligemma(root: Path) -> Path:
    model_dir = root / "paligemma2-10b-mix-448"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-paligemma")
    return model_dir


@pytest.fixture(autouse=True)
def _reset_paligemma_cache():
    from picgen.eval.paligemma_loader import PALIGEMMA_CACHE

    PALIGEMMA_CACHE.clear()
    yield
    PALIGEMMA_CACHE.clear()


def test_select_cuda_load_mode_prefers_fp16_at_or_above_24gib():
    from picgen.eval.paligemma_loader import select_cuda_load_mode

    assert select_cuda_load_mode(24 * GIB, bitsandbytes_available=True) == "fp16"
    assert select_cuda_load_mode(2 * T4_VRAM_BYTES, bitsandbytes_available=True) == "fp16"
    assert select_cuda_load_mode(2 * T4_VRAM_BYTES, bitsandbytes_available=False) == "fp16"


def test_select_cuda_load_mode_uses_4bit_below_24gib_when_available():
    from picgen.eval.paligemma_loader import select_cuda_load_mode

    assert select_cuda_load_mode(T4_VRAM_BYTES, bitsandbytes_available=True) == "4bit"
    assert select_cuda_load_mode(16 * GIB, bitsandbytes_available=True) == "4bit"
    assert select_cuda_load_mode(T4_VRAM_BYTES, bitsandbytes_available=False) == "fp16"


def test_ocr_and_vqa_share_one_paligemma_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from picgen.eval.ocr import _load_paligemma as load_ocr
    from picgen.eval.paligemma_loader import PALIGEMMA_CACHE
    from picgen.eval.vqa import _load_paligemma as load_vqa

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)

    ocr_bundle = load_ocr(tmp_path)
    vqa_bundle = load_vqa(tmp_path)

    assert ocr_bundle is not None
    assert vqa_bundle is ocr_bundle
    assert ocr_bundle["model"] is vqa_bundle["model"]
    assert len(recorder.model_calls) == 1
    assert len(recorder.processor_calls) == 1
    assert any(isinstance(value, dict) for value in PALIGEMMA_CACHE.values())


def test_cuda_dual_t4_loads_fp16_with_device_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from picgen.eval.paligemma_loader import load_paligemma

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module, bitsandbytes=True)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "fp16"
    assert len(recorder.model_calls) == 1
    kwargs = recorder.model_calls[0][1]
    assert kwargs["local_files_only"] is True
    assert kwargs["device_map"] == "auto"
    assert kwargs["torch_dtype"] == "float16"
    assert "quantization_config" not in kwargs


def test_cuda_single_t4_loads_4bit_when_bitsandbytes_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.paligemma_loader import load_paligemma

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module, bitsandbytes=True)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "4bit"
    kwargs = recorder.model_calls[0][1]
    assert kwargs["device_map"] == "auto"
    assert kwargs["local_files_only"] is True
    quant = kwargs["quantization_config"]
    assert quant.load_in_4bit is True
    assert quant.bnb_4bit_compute_dtype == "float16"


def test_cuda_single_t4_falls_back_to_fp16_without_bitsandbytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.paligemma_loader import load_paligemma

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module, bitsandbytes=False)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "fp16"
    kwargs = recorder.model_calls[0][1]
    assert kwargs["device_map"] == "auto"
    assert kwargs["torch_dtype"] == "float16"
    assert "quantization_config" not in kwargs


def test_prepare_model_inputs_moves_tensors_to_mapped_device():
    from picgen.eval.paligemma_loader import prepare_model_inputs

    model = FakeModel(device="cpu", device_map={"model.embed_tokens": 0, "lm_head": 1})
    inputs = {
        "input_ids": FakeTensor([[1, 2, 3]], dtype="int64", floating=False),
        "pixel_values": FakeTensor([[0.5, 0.25]], dtype="float32", floating=True),
    }
    moved = prepare_model_inputs(inputs, model, dtype="float16")
    assert moved["input_ids"].device == "cuda:0"
    assert moved["input_ids"].dtype == "int64"
    assert moved["pixel_values"].device == "cuda:0"
    assert moved["pixel_values"].dtype == "float16"


def test_ocr_and_vqa_move_inputs_before_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from picgen.eval.ocr import paligemma_ocr_text
    from picgen.eval.vqa import paligemma_question_score

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)

    image = Image.new("RGB", (32, 32), "white")
    text = paligemma_ocr_text(image, weights_dir=tmp_path)
    score = paligemma_question_score(
        image,
        {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"},
        weights_dir=tmp_path,
    )

    assert text == "OCRTEXT"
    assert score == 0.91
    assert recorder.model.generate_inputs is not None
    assert recorder.model.forward_inputs is not None
    for payload in (recorder.model.generate_inputs, recorder.model.forward_inputs):
        assert payload["input_ids"].device == "cuda:0"
        assert payload["pixel_values"].device == "cuda:0"
        assert payload["pixel_values"].dtype == "float16"
    assert len(recorder.model_calls) == 1


def test_load_failure_logs_error_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from picgen.eval.ocr import _load_paligemma as load_ocr
    from picgen.eval.vqa import _load_paligemma as load_vqa

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    recorder.fail_load = True
    torch_module = FakeTorch(cuda_available=False)
    _install_fake_ml(monkeypatch, recorder, torch_module)

    with caplog.at_level(logging.ERROR, logger="picgen.eval.paligemma"):
        assert load_ocr(tmp_path) is None
        assert load_vqa(tmp_path) is None

    assert "Failed to load PaliGemma" in caplog.text
    assert len(recorder.model_calls) == 1


def test_ocr_inference_failure_logs_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from picgen.eval.ocr import detect_text, paligemma_ocr_text

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    recorder.fail_generate = True
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)
    monkeypatch.setattr("picgen.eval.ocr.missing_ocr_models", lambda weights_dir=None: [])

    image = Image.new("RGB", (32, 32), "white")
    with caplog.at_level(logging.ERROR, logger="picgen.eval.ocr"):
        assert paligemma_ocr_text(image, weights_dir=tmp_path) is None
        result = detect_text(image, weights_dir=tmp_path)

    assert "PaliGemma OCR inference failed" in caplog.text
    assert result["source"] == "proxy"


def test_vqa_inference_failure_logs_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from picgen.eval.vqa import paligemma_question_score, score_vqa

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    recorder.fail_forward = True
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)
    monkeypatch.setattr("picgen.eval.vqa.missing_vqa_models", lambda weights_dir=None: [])

    image = Image.new("RGB", (32, 32), "white")
    item = {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"}
    with caplog.at_level(logging.ERROR, logger="picgen.eval.vqa"):
        assert paligemma_question_score(image, item, weights_dir=tmp_path) is None
        result = score_vqa(image, [item], weights_dir=tmp_path)

    assert "PaliGemma VQA inference failed" in caplog.text
    assert result["source"] == "proxy"


def test_release_paligemma_clears_cache_and_frees_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.ocr import release_paligemma as release_from_ocr
    from picgen.eval.ocr import unload_paligemma as unload_from_ocr
    from picgen.eval.paligemma_loader import PALIGEMMA_CACHE, load_paligemma, release_paligemma
    from picgen.eval.vqa import release_paligemma as release_from_vqa
    from picgen.eval.vqa import unload_paligemma as unload_from_vqa

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert PALIGEMMA_CACHE

    release_paligemma()
    assert PALIGEMMA_CACHE == {}
    assert torch_module.cuda.empty_cache_calls >= 1
    assert bundle.get("model") is None

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert len(recorder.model_calls) == 2

    unload_from_ocr()
    assert PALIGEMMA_CACHE == {}
    load_paligemma(tmp_path)
    release_from_ocr()
    assert PALIGEMMA_CACHE == {}
    load_paligemma(tmp_path)
    unload_from_vqa()
    assert PALIGEMMA_CACHE == {}
    load_paligemma(tmp_path)
    release_from_vqa()
    assert PALIGEMMA_CACHE == {}
    assert torch_module.cuda.empty_cache_calls >= 5


def test_cpu_load_skips_cuda_kwargs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from picgen.eval.paligemma_loader import load_paligemma

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=False, mps_available=False)
    _install_fake_ml(monkeypatch, recorder, torch_module)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "cpu"
    kwargs = recorder.model_calls[0][1]
    assert kwargs == {"local_files_only": True}


def test_mps_load_moves_model_and_falls_back_to_cpu_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from picgen.eval.paligemma_loader import load_paligemma, release_paligemma

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=False, mps_available=True)
    _install_fake_ml(monkeypatch, recorder, torch_module)

    bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "mps"
    assert recorder.model.to_device == "mps"

    release_paligemma()
    calls = {"count": 0}

    def flaky_from_pretrained(*_args, **kwargs):
        calls["count"] += 1
        if kwargs.get("torch_dtype") == "float16":
            raise RuntimeError("mps unsupported")
        return recorder.model_from_pretrained(*_args, **kwargs)

    recorder.model_from_pretrained_original = recorder.model_from_pretrained
    monkeypatch.setattr(
        sys.modules["transformers"].PaliGemmaForConditionalGeneration,
        "from_pretrained",
        staticmethod(flaky_from_pretrained),
    )
    with caplog.at_level(logging.WARNING, logger="picgen.eval.paligemma"):
        bundle = load_paligemma(tmp_path)
    assert bundle is not None
    assert bundle["load_mode"] == "cpu"
    assert "MPS load failed" in caplog.text


def test_disable_flag_and_missing_weights_keep_proxy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.ocr import detect_text
    from picgen.eval.paligemma_loader import load_paligemma
    from picgen.eval.vqa import score_vqa

    _write_fake_paligemma(tmp_path)
    recorder = LoadRecorder()
    torch_module = FakeTorch(cuda_available=True, cuda_memories=[T4_VRAM_BYTES, T4_VRAM_BYTES])
    _install_fake_ml(monkeypatch, recorder, torch_module)

    monkeypatch.setenv("PICGEN_DISABLE_PALIGEMMA", "1")
    assert load_paligemma(tmp_path) is None
    assert recorder.model_calls == []

    image = Image.new("RGB", (64, 64), "white")
    ocr = detect_text(image, weights_dir=tmp_path)
    vqa = score_vqa(
        image,
        [{"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"}],
        weights_dir=tmp_path,
    )
    assert ocr["source"] == "proxy"
    assert vqa["source"] == "proxy"

    monkeypatch.delenv("PICGEN_DISABLE_PALIGEMMA", raising=False)
    empty = tmp_path / "empty-weights"
    empty.mkdir()
    assert load_paligemma(empty) is None
    assert recorder.model_calls == []


def test_missing_torch_logs_warning_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from picgen.eval.paligemma_loader import load_paligemma

    _write_fake_paligemma(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)

    with caplog.at_level(logging.WARNING, logger="picgen.eval.paligemma"):
        assert load_paligemma(tmp_path) is None
    assert "torch/transformers are unavailable" in caplog.text
