import importlib.util
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from picgen.generate.pipeline import DEFAULT_CANDIDATES, DiffusionSvgBackend
from picgen.model import DEFAULT_DIFFUSION_CANDIDATES, Model, diffusion_available
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.vectorize import image_to_svg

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


class FakeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.seed = seed
        self.candidates = candidates
        self.calls = 0
        self.sleep_after_first = 0.0
        self.fail_first = False

    def generate_candidates(self, description: str):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            time.sleep(2.0)
        if self.calls == 1:
            return [Image.new("RGB", (32, 32), "#111111")]
        if self.sleep_after_first:
            time.sleep(self.sleep_after_first)
        return [Image.new("RGB", (32, 32), "#eeeeee")]


def _fake_image_to_svg(image: Image.Image) -> str:
    pixel = image.getpixel((0, 0))
    return LOW_SVG if pixel[0] < 128 else HIGH_SVG


def _fake_score(svg_code: str, description: str = "", questions=None, item_id: str = "", **_kwargs):
    _fake_score.seen_questions.append(questions)
    final = 0.25 if svg_code == LOW_SVG else 0.9
    return {"final": final, "svg_bytes": len(svg_code.encode("utf-8"))}


_fake_score.seen_questions = []


def _load_infer_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "infer.py"
    spec = importlib.util.spec_from_file_location("picgen_infer_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_auto_backend_runs_without_diffusion_weights():
    model = Model(backend="auto", timeout_seconds=60)
    svg = model.predict("a snowy plain")
    SVGConstraints().validate_svg(svg)
    if not diffusion_available():
        assert model.backend_name == "template"


def test_vectorized_image_is_accepted_by_model_sanitizer():
    image = Image.new("RGB", (384, 384), "#88aacc")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 200, 220), fill="#224466")
    draw.ellipse((220, 80, 340, 200), fill="#dd7744")
    svg = image_to_svg(image)
    SVGConstraints().validate_svg(svg)


def test_pipeline_passes_optional_questions_to_score_item(monkeypatch):
    fake = FakeDiffusion(candidates=1)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)
    _fake_score.seen_questions = []

    backend = DiffusionSvgBackend(candidates=1)
    questions = [{"question": "Is the shape black?", "answer": "yes"}]
    svg = backend.generate("a black square", questions=questions)

    SVGConstraints().validate_svg(svg)
    assert svg == LOW_SVG
    assert _fake_score.seen_questions
    assert all(item == questions for item in _fake_score.seen_questions)


def test_pipeline_generate_without_questions_keeps_existing_signature(monkeypatch):
    fake = FakeDiffusion(candidates=1)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)
    _fake_score.seen_questions = []

    backend = DiffusionSvgBackend(candidates=1)
    svg = backend.generate("a black square")

    assert svg == LOW_SVG
    assert _fake_score.seen_questions
    assert all(item is None for item in _fake_score.seen_questions)


def test_timeout_returns_best_completed_candidate(monkeypatch):
    class SlowFirstThenHang(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.35)
                return [Image.new("RGB", (32, 32), "#111111")]
            time.sleep(2.0)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = SlowFirstThenHang(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    model = Model(backend="diffusion", timeout_seconds=0.3, candidates=2)
    started = time.perf_counter()
    svg = model.predict("a snowy plain")
    elapsed = time.perf_counter() - started

    SVGConstraints().validate_svg(svg)
    assert elapsed < 1.0
    assert svg == LOW_SVG
    assert svg != DEFAULT_SVG
    assert fake.calls == 1


def test_timeout_without_completed_candidate_returns_default_svg(monkeypatch):
    class EmptyFirst(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            return []

    fake = EmptyFirst(candidates=2)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    model = Model(backend="diffusion", timeout_seconds=0.2, candidates=2)
    started = time.perf_counter()
    svg = model.predict("a snowy plain")
    elapsed = time.perf_counter() - started

    SVGConstraints().validate_svg(svg)
    assert elapsed < 1.0
    assert svg == DEFAULT_SVG


def test_timeout_picks_higher_scoring_completed_candidate(monkeypatch):
    class TwoThenHang(FakeDiffusion):
        def generate_candidates(self, description: str):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.12)
                return [Image.new("RGB", (32, 32), "#111111")]
            if self.calls == 2:
                time.sleep(0.12)
                return [Image.new("RGB", (32, 32), "#eeeeee")]
            time.sleep(2.0)
            return [Image.new("RGB", (32, 32), "#eeeeee")]

    fake = TwoThenHang(candidates=3)
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", _fake_image_to_svg)
    monkeypatch.setattr("picgen.generate.pipeline.score_item", _fake_score)

    model = Model(backend="diffusion", timeout_seconds=0.2, candidates=3)
    svg = model.predict("a snowy plain")

    SVGConstraints().validate_svg(svg)
    assert svg == HIGH_SVG
    assert fake.calls == 2


def test_model_and_cli_default_candidates_match(monkeypatch):
    seen = {}

    class RecordingBackend:
        def __init__(self, weights_dir=None, **kwargs):
            seen["candidates"] = kwargs.get("candidates")
            seen["weights_dir"] = weights_dir

        def generate(self, description: str, questions=None) -> str:
            return DEFAULT_SVG

    monkeypatch.setattr("picgen.generate.pipeline.DiffusionSvgBackend", RecordingBackend)
    Model(backend="diffusion")
    assert seen["candidates"] == DEFAULT_DIFFUSION_CANDIDATES
    assert DEFAULT_DIFFUSION_CANDIDATES == DEFAULT_CANDIDATES == 2

    infer = _load_infer_module()
    monkeypatch.setattr(sys, "argv", ["infer.py", "--prompt", "a snowy plain"])
    args = infer.parse_args()
    assert args.candidates == DEFAULT_DIFFUSION_CANDIDATES

    monkeypatch.setattr(sys, "argv", ["infer.py", "--prompt", "a snowy plain", "--candidates", "4"])
    override = infer.parse_args()
    assert override.candidates == 4
