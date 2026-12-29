from __future__ import annotations

import gc
import time

from picgen.eval import aesthetic
from picgen.model import Model, release_accelerator_memory
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG


LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)


class _FakeTensor:
    def __init__(self, label: str) -> None:
        self.label = label

    def detach(self):
        return self


def test_predict_cleanup_runs_on_success(monkeypatch):
    calls = {"cleanup": 0, "release": 0}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.cleared = 0

        def generate(self, description: str, questions=None) -> str:
            aesthetic._TEXT_FEATURE_CACHE[("prompt", "weights")] = _FakeTensor("cached")
            return LOW_SVG

        def clear_prompt_state(self) -> None:
            self.cleared += 1

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)

    real_release = release_accelerator_memory

    def tracking_release() -> None:
        calls["release"] += 1
        real_release()

    monkeypatch.setattr("picgen.model.release_accelerator_memory", tracking_release)
    model = Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=False)
    original_cleanup = model._cleanup_after_predict

    def tracking_cleanup() -> None:
        calls["cleanup"] += 1
        original_cleanup()

    model._cleanup_after_predict = tracking_cleanup  # type: ignore[method-assign]
    svg = model.predict("a red circle")

    assert svg == LOW_SVG
    assert calls["cleanup"] == 1
    assert calls["release"] >= 1
    assert aesthetic._TEXT_FEATURE_CACHE == {}
    assert model._backend.cleared == 1


def test_predict_cleanup_runs_on_exception(monkeypatch):
    calls = {"cleanup": 0}

    class BoomBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.cleared = 0

        def generate(self, description: str, questions=None) -> str:
            aesthetic._TEXT_FEATURE_CACHE[("boom", "weights")] = _FakeTensor("cached")
            raise RuntimeError("predict-backend-failed")

        def clear_prompt_state(self) -> None:
            self.cleared += 1

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", BoomBackend)
    model = Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=False)
    original_cleanup = model._cleanup_after_predict

    def tracking_cleanup() -> None:
        calls["cleanup"] += 1
        original_cleanup()

    model._cleanup_after_predict = tracking_cleanup  # type: ignore[method-assign]
    svg = model.predict("a snowy plain")

    SVGConstraints().validate_svg(svg)
    assert svg == DEFAULT_SVG
    assert calls["cleanup"] == 1
    assert aesthetic._TEXT_FEATURE_CACHE == {}
    assert model._backend.cleared == 1


def test_predict_cleanup_runs_when_backend_breaks(monkeypatch):
    calls = {"cleanup": 0}
    model = Model(backend="template", timeout_seconds=5)
    original_cleanup = model._cleanup_after_predict

    def tracking_cleanup() -> None:
        calls["cleanup"] += 1
        original_cleanup()

    def explode(*_args, **_kwargs):
        raise ValueError("backend-broken")

    model._cleanup_after_predict = tracking_cleanup  # type: ignore[method-assign]
    monkeypatch.setattr(model, "_call_backend", explode)
    svg = model.predict("a purple forest at dusk")

    SVGConstraints().validate_svg(svg)
    assert svg == DEFAULT_SVG
    assert calls["cleanup"] == 1


def test_repeated_predict_does_not_accumulate_prompt_state():
    model = Model(backend="template", timeout_seconds=5)
    aesthetic._TEXT_FEATURE_CACHE[("seed", "weights")] = _FakeTensor("seed")
    first = model.predict("a purple forest at dusk")
    SVGConstraints().validate_svg(first)
    assert aesthetic._TEXT_FEATURE_CACHE == {}

    rss_before = _rss_kb()
    fd_before = _fd_count()
    _thread_count_baseline = _thread_count()
    for index in range(12):
        svg = model.predict(f"a snowy plain variant {index}")
        SVGConstraints().validate_svg(svg)
        aesthetic._TEXT_FEATURE_CACHE[(f"prompt-{index}", "weights")] = _FakeTensor(str(index))
        model.predict("cleanup follow-up")
        assert aesthetic._TEXT_FEATURE_CACHE == {}
    gc.collect()
    rss_after = _rss_kb()
    fd_after = _fd_count()
    threads_after = _thread_count()
    # Template predict should not leak dozens of descriptors or hundreds of MB.
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after <= fd_before + 8
    if rss_before > 0 and rss_after > 0:
        assert rss_after <= rss_before + 80_000
    assert threads_after <= _thread_count_baseline + 1


def test_predict_accepts_empty_unicode_and_bytes_prompts():
    model = Model(backend="template", timeout_seconds=5)
    constraints = SVGConstraints()
    for prompt in ("", "日本語の灯台", b"a red circle", None):
        svg = model.predict(prompt)  # type: ignore[arg-type]
        constraints.validate_svg(svg)
        assert isinstance(svg, str)


def test_release_accelerator_memory_is_safe_without_cuda():
    release_accelerator_memory()


def _rss_kb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _fd_count() -> int:
    try:
        import os

        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


def _thread_count() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0
