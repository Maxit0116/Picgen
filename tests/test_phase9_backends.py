from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from picgen.generate.llm_svg import (
    LLMSVGBackend,
    extract_svg_from_text,
    find_local_llm_dir,
    llm_svg_available,
    sanitize_llm_svg,
)
from picgen.generate.prompts import (
    NEGATIVE_PROMPT,
    build_negative_prompt,
    build_prompt,
    classify_category,
)
from picgen.model import Model
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.vectorize.to_svg import image_to_svg
from picgen.vectorize.vtracer_backend import (
    image_to_svg_vtracer,
    trim_svg_to_budget,
    vtracer_available,
)


def _synthetic_shapes() -> Image.Image:
    image = Image.new("RGB", (384, 384), (236, 232, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 40, 168, 188), fill=(204, 64, 52))
    draw.ellipse((200, 56, 348, 210), fill=(42, 92, 168))
    draw.rectangle((72, 236, 312, 332), fill=(46, 132, 78))
    return image


def _assert_legal_svg(svg: str, byte_budget: int = 10000) -> None:
    SVGConstraints().validate_svg(svg)
    assert svg.lstrip().startswith("<svg")
    assert len(svg.encode("utf-8")) <= byte_budget
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered


def test_vtracer_falls_back_to_opencv_when_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("picgen.vectorize.vtracer_backend._import_vtracer", lambda: None)
    image = _synthetic_shapes()
    svg = image_to_svg_vtracer(image)
    expected = image_to_svg(image)
    _assert_legal_svg(svg)
    assert svg == expected


def test_vtracer_output_meets_constraints_and_budget():
    svg = image_to_svg_vtracer(_synthetic_shapes(), byte_budget=9500)
    _assert_legal_svg(svg, byte_budget=9500)


def test_vtracer_noisy_image_stays_under_hard_limit():
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(384, 384, 3), dtype=np.uint8)
    svg = image_to_svg_vtracer(noisy, byte_budget=9500)
    _assert_legal_svg(svg)


def test_vtracer_sanitizes_illegal_markup_and_trims(monkeypatch: pytest.MonkeyPatch):
    huge_paths = "".join(
        f'<path d="M{i} 0 L{i} 10 L{i+1} 10 Z" fill="#112233"/>' for i in range(400)
    )
    illegal = (
        '<?xml version="1.0"?>'
        '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="384" height="384">'
        "<text>hello</text>"
        f"{huge_paths}"
        "</svg>"
    )

    class FakeVtracer:
        class Config:
            def __init__(self, **_kwargs):
                pass

        @staticmethod
        def convert_bytes(_data, config=None):
            return illegal

    monkeypatch.setattr(
        "picgen.vectorize.vtracer_backend._import_vtracer",
        lambda: FakeVtracer,
    )
    svg = image_to_svg_vtracer(_synthetic_shapes(), byte_budget=9500)
    _assert_legal_svg(svg, byte_budget=9500)
    assert "hello" not in svg.lower()


def test_trim_svg_to_budget_drops_trailing_nodes():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#000"/>' * 400)
        + "</svg>"
    )
    assert len(svg.encode("utf-8")) > 10000
    trimmed = trim_svg_to_budget(svg, 9500)
    assert len(trimmed.encode("utf-8")) <= 9500
    SVGConstraints().validate_svg(trimmed)


@pytest.mark.skipif(not vtracer_available(), reason="vtracer is not installed")
def test_real_vtracer_backend_when_installed():
    svg = image_to_svg_vtracer(_synthetic_shapes())
    _assert_legal_svg(svg)


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("a purple forest at dusk", "landscapes"),
        ("crimson rectangles forming a chaotic grid", "abstract"),
        ("gray wool coat with a faux fur collar", "fashion"),
        ("a red fox curled asleep on a mossy fallen log", "animals"),
        ("a potted fern with long arching green fronds", "plants"),
        ("a white bowl of tomato soup topped with basil", "food"),
        ("a claw hammer with a worn wooden handle on a bench", "tools"),
        ("a red city bicycle leaning against a brick wall", "vehicles"),
        ("an oak writing desk with a single brass-handled drawer", "furniture"),
    ],
)
def test_classify_category_from_description_keywords(description: str, expected: str):
    assert classify_category(description) == expected


def test_explicit_category_overrides_keywords():
    assert classify_category("a purple forest at dusk", category="fashion") == "fashion"
    assert classify_category("ignored", category="animal") == "animals"


@pytest.mark.parametrize(
    ("description", "category", "needle"),
    [
        ("a lighthouse overlooking the ocean", None, "wide establishing landscape"),
        ("purple pyramids spiraling around a bronze cone", None, "geometric abstract composition"),
        ("orange corduroy overalls", None, "isolated garment only"),
        ("a barn owl perched quietly on a wooden fence post", None, "single animal as the clear subject"),
        ("a tall sunflower turning toward a bright window", None, "botanical illustration"),
        ("a loaf of crusty sourdough bread on a wooden board", None, "plated food still life"),
        ("a steel open-end wrench lying beside a hex bolt", None, "isolated tool product shot"),
        ("a small wooden sailboat with a white triangular sail", None, "side view of the vehicle"),
        ("a woven wicker armchair with a faded blue cushion", None, "isolated furniture piece"),
        ("plain object study", "landscapes", "wide establishing landscape"),
    ],
)
def test_build_prompt_routes_category_hints(description: str, category: str | None, needle: str):
    prompt = build_prompt(description, category=category)
    lowered = prompt.lower()
    assert description in prompt
    assert "flat vector illustration" in lowered
    assert "no text" in lowered
    assert "no watermark" in lowered
    assert "unmarked clean surfaces" not in lowered
    assert needle in lowered
    assert len(prompt.split()) <= 55


def test_prompt_builder_keeps_backward_compatible_signature():
    description = "a purple forest at dusk"
    prompt = build_prompt(description)
    assert description in prompt
    negative = build_negative_prompt()
    assert negative == NEGATIVE_PROMPT
    assert "text" in negative.lower()
    assert "letters" in negative.lower()
    assert "watermark" in negative.lower()


def test_extract_svg_from_fenced_and_prose_outputs():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
        "</svg>"
    )
    fenced = f"Sure, here you go:\n```svg\n{svg}\n```\nThanks"
    prose = f"The drawing is {svg} and nothing else."
    assert extract_svg_from_text(fenced) == svg
    assert extract_svg_from_text(prose) == svg
    assert extract_svg_from_text("no markup here") is None


def test_sanitize_llm_svg_strips_text_and_enforces_budget():
    dirty = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384">'
        "<text>caption</text>"
        '<rect x="0" y="0" width="384" height="384" fill="#88aacc"/>'
        '<circle cx="192" cy="192" r="40" fill="#224466"/>'
        "</svg>"
    )
    cleaned = sanitize_llm_svg(dirty)
    _assert_legal_svg(cleaned)
    assert "caption" not in cleaned.lower()

    huge = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#000"/>' * 400)
        + "</svg>"
    )
    trimmed = sanitize_llm_svg(huge)
    _assert_legal_svg(trimmed)


def _write_dummy_llm_snapshot(root: Path, name: str = "gemma-2-2b-it") -> Path:
    model_dir = root / name
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights")
    return model_dir


def test_find_local_llm_dir_prefers_gemma_folder(tmp_path: Path):
    snapshot = _write_dummy_llm_snapshot(tmp_path)
    assert find_local_llm_dir(tmp_path) == snapshot
    assert find_local_llm_dir(tmp_path / "missing") is None


def test_llm_backend_without_weights_falls_back_safely(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    missing = tmp_path / "no-llm-weights"
    with caplog.at_level("WARNING"):
        backend = LLMSVGBackend(weights_dir=missing)
        svg = backend.generate("a snowy plain")
    assert backend.available is False
    assert "not found" in backend.unavailable_reason.lower() or "weights" in backend.unavailable_reason.lower()
    _assert_legal_svg(svg)
    assert llm_svg_available(missing) is False


def test_model_llm_backend_without_weights_returns_valid_svg(tmp_path: Path):
    model = Model(backend="llm", timeout_seconds=5, weights_dir=tmp_path / "absent")
    assert model.backend_name == "llm"
    svg = model.predict("a purple forest at dusk")
    _assert_legal_svg(svg)
    assert svg != ""


def test_model_default_vectorizer_keeps_opencv_and_existing_backends():
    model = Model(backend="template", timeout_seconds=5)
    assert model.vectorizer == "opencv"
    _assert_legal_svg(model.predict("a snowy plain"))

    auto = Model(backend="auto", timeout_seconds=5)
    assert auto.vectorizer == "opencv"
    _assert_legal_svg(auto.predict("a snowy plain"))


def test_model_accepts_vtracer_vectorizer_without_changing_template():
    model = Model(backend="template", timeout_seconds=5, vectorizer="vtracer")
    assert model.vectorizer == "vtracer"
    _assert_legal_svg(model.predict("a lighthouse overlooking the ocean"))


def test_unknown_vectorizer_raises():
    with pytest.raises(ValueError, match="Unknown vectorizer"):
        Model(backend="template", vectorizer="diffvg")


def test_llm_module_never_downloads_weights():
    source = Path(__file__).resolve().parents[1] / "src" / "picgen" / "generate" / "llm_svg.py"
    text = source.read_text(encoding="utf-8")
    assert "local_files_only=True" in text
    assert "snapshot_download" not in text
    assert "huggingface_hub" not in text
    assert "download_weights" not in text


def test_llm_generate_uses_extracted_svg_when_model_is_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    snapshot = _write_dummy_llm_snapshot(tmp_path)
    backend = LLMSVGBackend.__new__(LLMSVGBackend)
    backend.weights_root = tmp_path
    backend.model_dir = snapshot
    backend.max_new_tokens = 32
    backend.category = None
    backend._template = __import__("picgen.generate.template", fromlist=["TemplateBackend"]).TemplateBackend()
    backend._tokenizer = object()
    backend._model = object()
    backend._torch = object()
    backend.available = True
    backend.unavailable_reason = ""

    legal = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
        '<circle cx="192" cy="168" r="48" fill="#d96c4f"/>'
        "</svg>"
    )
    monkeypatch.setattr(
        backend,
        "_generate_text",
        lambda _description: f"```svg\n{legal}\n```",
    )
    svg = backend.generate("a red circle")
    _assert_legal_svg(svg)
    assert svg != DEFAULT_SVG
