"""hybrid_llm_svg must not fall back to geometric templates without local LLM weights."""

from __future__ import annotations

from picgen.model import Model
from picgen.svg.constraints import SVGConstraints

LOW_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#111111"/>'
    "</svg>"
)
HIGH_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#eeeeee"/>'
    '<circle cx="192" cy="192" r="64" fill="#336699"/>'
    "</svg>"
)
ABSTRACT_PROMPT = "crimson rectangles forming a chaotic grid"


class RecordingDiffusionBackend:
    def __init__(self, weights_dir=None, **kwargs):
        self.weights_dir = weights_dir
        self.kwargs = kwargs
        self.svg = LOW_SVG
        self.released = False

    def generate(self, description: str, questions=None) -> str:
        return self.svg

    def release(self) -> None:
        self.released = True

    def unload(self) -> None:
        self.release()


def test_hybrid_llm_svg_skips_llm_when_weights_are_absent(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    monkeypatch.setattr("picgen.model.llm_svg_available", lambda weights_dir=None: False)
    called = {"llm": 0, "fallback": 0}

    def _generate(self, description, questions=None):
        called["llm"] += 1
        return HIGH_SVG

    def _fallback(description, category=None):
        called["fallback"] += 1
        return HIGH_SVG

    monkeypatch.setattr("picgen.generate.llm_svg.LLMSVGBackend.generate", _generate)
    monkeypatch.setattr("picgen.model.fallback_svg_for_prompt", _fallback)

    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True)
    svg = model.predict(ABSTRACT_PROMPT)
    SVGConstraints().validate_svg(svg)
    assert svg == LOW_SVG
    assert called["llm"] == 0
    assert called["fallback"] == 0
    assert model.last_hybrid is not None
    assert model.last_hybrid["routed"] is False
    assert model.last_hybrid["selected"] == "diffusion"
    assert model.last_hybrid["reason"] == "missing_llm_weights"


def test_hybrid_llm_svg_routes_when_local_weights_exist(monkeypatch):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingDiffusionBackend)
    monkeypatch.setattr("picgen.model.llm_svg_available", lambda weights_dir=None: True)
    def _available_llm(self, *args, **kwargs):
        self.available = True

    monkeypatch.setattr("picgen.generate.llm_svg.LLMSVGBackend.__init__", _available_llm)
    monkeypatch.setattr(
        "picgen.generate.llm_svg.LLMSVGBackend.generate",
        lambda self, description, questions=None: HIGH_SVG,
    )
    monkeypatch.setattr(
        "picgen.postprocess.metric_opt.score_generation_candidate",
        lambda svg, **kwargs: {
            "final": 0.91 if svg == HIGH_SVG else 0.22,
            "aesthetic": 0.91 if svg == HIGH_SVG else 0.22,
            "vqa": 0.91 if svg == HIGH_SVG else 0.22,
            "vqa_adjusted": 0.91 if svg == HIGH_SVG else 0.22,
            "ocr_penalty": 1.0,
        },
    )

    model = Model(backend="diffusion", timeout_seconds=5, hybrid_llm_svg=True)
    model._backend._inner.svg = LOW_SVG
    svg = model.predict(ABSTRACT_PROMPT)
    assert svg == HIGH_SVG
    assert model.last_hybrid["routed"] is True
    assert model.last_hybrid["selected"] == "llm_svg"


def test_model_forwards_paligemma_rerank_flag(monkeypatch):
    seen = {}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            seen.update(kwargs)

        def generate(self, description: str, questions=None) -> str:
            return LOW_SVG

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    Model(backend="diffusion", timeout_seconds=5, paligemma_rerank=True)
    assert seen["paligemma_rerank"] is True
    Model(backend="diffusion", timeout_seconds=5)
    assert seen["paligemma_rerank"] is False
