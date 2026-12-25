from __future__ import annotations

from picgen.model import Model, _DIFFUSION_BACKEND_KEYS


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
