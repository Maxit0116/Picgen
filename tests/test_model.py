from __future__ import annotations

import time

from picgen.model import Model, _DIFFUSION_BACKEND_KEYS
from picgen.runtime.timeout import run_with_timeout_status
from picgen.svg.fallback import DEFAULT_SVG


LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)


def test_require_paligemma_rerank_is_a_diffusion_backend_key():
    assert "require_paligemma_rerank" in _DIFFUSION_BACKEND_KEYS


def test_model_forwards_require_paligemma_rerank_to_diffusion_backend(monkeypatch):
    seen: dict = {}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            seen.clear()
            seen.update(kwargs)
            self.require_paligemma_rerank = bool(kwargs.get("require_paligemma_rerank", False))
            self.paligemma_rerank = bool(kwargs.get("paligemma_rerank", False))

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    model = Model(
        backend="diffusion",
        timeout_seconds=5,
        paligemma_rerank=True,
        require_paligemma_rerank=True,
    )
    assert seen.get("paligemma_rerank") is True
    assert seen.get("require_paligemma_rerank") is True
    assert model._backend.require_paligemma_rerank is True

    Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=True)
    assert seen.get("require_paligemma_rerank") in {None, False}


def test_model_init_does_not_preload_paligemma(monkeypatch):
    called = {"preload": 0}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.paligemma_rerank = bool(kwargs.get("paligemma_rerank", False))

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

        def preload_reranker(self) -> bool:
            called["preload"] += 1
            return True

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=True)
    assert called["preload"] == 0


def test_predict_preloads_reranker_before_per_item_timeout(monkeypatch):
    order: list[str] = []

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.paligemma_rerank = bool(kwargs.get("paligemma_rerank", False))

        def generate(self, description: str, questions=None) -> str:
            order.append("generate")
            return LOW_SVG

        def preload_reranker(self) -> bool:
            order.append("preload")
            time.sleep(0.25)
            return True

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)

    def tracking_timeout(fn, timeout_seconds, fallback):
        order.append("timeout")
        return run_with_timeout_status(fn, timeout_seconds, fallback)

    monkeypatch.setattr("picgen.model.run_with_timeout_status", tracking_timeout)
    model = Model(backend="diffusion", timeout_seconds=0.15, paligemma_rerank=True)
    svg = model.predict("a red circle")

    assert order == ["preload", "timeout", "generate"]
    assert svg == LOW_SVG
    assert svg != DEFAULT_SVG
    assert model.last_fallback is False


def test_predict_skips_preload_when_paligemma_rerank_is_off(monkeypatch):
    called = {"preload": 0}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self.paligemma_rerank = bool(kwargs.get("paligemma_rerank", False))

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

        def preload_reranker(self) -> bool:
            called["preload"] += 1
            return True

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    model = Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=False)
    assert model.predict("a blue square") == LOW_SVG
    assert called["preload"] == 0


def test_preload_reranker_returns_immediately_without_weights(monkeypatch):
    from picgen.generate.pipeline import DiffusionSvgBackend

    class FakeDiffusion:
        def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
            self.weights_dir = weights_dir
            self.weights_root = weights_dir
            self.seed = seed
            self.candidates = candidates

        def generate_candidates(self, description: str):
            raise AssertionError("preload must not generate images")

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", FakeDiffusion)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True)
    started = time.perf_counter()
    loaded = backend.preload_reranker()
    elapsed = time.perf_counter() - started
    assert loaded is False
    assert elapsed < 1.0

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            self._inner_backend = backend
            self.paligemma_rerank = True

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

        def preload_reranker(self) -> bool:
            return self._inner_backend.preload_reranker()

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    model = Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=True)
    started = time.perf_counter()
    assert model.preload_reranker() is False
    assert time.perf_counter() - started < 1.0


def test_preload_reranker_skips_when_score_item_is_patched(monkeypatch):
    from picgen.generate.pipeline import DiffusionSvgBackend

    class FakeDiffusion:
        def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
            self.weights_dir = weights_dir
            self.weights_root = weights_dir
            self.seed = seed
            self.candidates = candidates

    def _boom(*_args, **_kwargs):
        raise AssertionError("patched score_item must not load PaliGemma")

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", FakeDiffusion)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", lambda *_args, **_kwargs: {})
    monkeypatch.setattr("picgen.eval.paligemma_loader.load_paligemma", _boom)
    backend = DiffusionSvgBackend(candidates=1, paligemma_rerank=True)
    started = time.perf_counter()
    assert backend.preload_reranker() is False
    assert time.perf_counter() - started < 1.0
