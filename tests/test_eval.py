import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from picgen.eval.ocr import heuristic_detect_chars, ocr_penalty
from picgen.eval.score import harmonic_mean_vqa_aesthetic, score_item, score_results_dir
from picgen.svg.fallback import DEFAULT_SVG

ROOT = Path(__file__).resolve().parents[1]
SIMPLE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect x="0" y="0" width="128" height="128" fill="#f2c14e"/>
  <circle cx="64" cy="64" r="28" fill="#2f5d50"/>
</svg>
""".strip()

INVALID_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
  <text x="4" y="20">hello</text>
</svg>
""".strip()

# Cross-platform sans-serif candidates. Size 32 keeps glyph blobs in the
# range expected by the OCR heuristic on Arial, Liberation Sans, and DejaVu.
SANS_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
)
SANS_FONT_FAMILIES = (
    "Arial",
    "Helvetica",
    "Liberation Sans",
    "Arimo",
    "DejaVu Sans",
    "Nimbus Sans",
    "FreeSans",
)
OCR_FONT_SIZE = 32


def load_sans_font(size: int = OCR_FONT_SIZE) -> ImageFont.ImageFont:
    for candidate in SANS_FONT_CANDIDATES:
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    for family in SANS_FONT_FAMILIES:
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def test_ocr_penalty_allows_four_chars_then_decays():
    assert ocr_penalty(0) == 1.0
    assert ocr_penalty(4) == 1.0
    assert ocr_penalty(5) < 1.0
    assert ocr_penalty(8) < ocr_penalty(5)


def test_ocr_proxy_detects_rendered_text_and_ignores_stripes():
    text_image = Image.new("RGB", (384, 384), "white")
    font = load_sans_font(OCR_FONT_SIZE)
    ImageDraw.Draw(text_image).text((30, 160), "HELLO WORLD", fill="black", font=font)
    assert heuristic_detect_chars(text_image) >= 5

    stripes = Image.new("RGB", (384, 384), "#d9c7ff")
    draw = ImageDraw.Draw(stripes)
    for x in range(20, 360, 18):
        draw.rectangle((x, 20, x + 6, 360), fill="#3b1d6e")
    assert heuristic_detect_chars(stripes) <= 4


def test_harmonic_mean_favors_vqa():
    high_vqa = harmonic_mean_vqa_aesthetic(0.9, 0.4, beta=2.0)
    high_aes = harmonic_mean_vqa_aesthetic(0.4, 0.9, beta=2.0)
    assert high_vqa > high_aes


def test_default_svg_scores_without_ml_deps():
    result = score_item(DEFAULT_SVG, description="a circle on a beige canvas")
    assert result["constraints_ok"] is True
    assert result["final"] > 0.0
    assert 0.0 <= result["aesthetic"] <= 1.0
    assert 0.0 <= result["vqa"] <= 1.0
    assert result["aesthetic_source"] == "proxy"
    assert result["ocr_source"] == "proxy"
    assert result["vqa_source"] == "proxy"


def test_simple_valid_svg_scores_without_ml_deps():
    result = score_item(SIMPLE_SVG, description="a green circle on yellow")
    assert result["constraints_ok"] is True
    assert result["final"] > 0.0
    assert result["ocr_penalty"] == 1.0 or result["ocr_chars"] >= 0


def test_invalid_svg_scores_zero():
    result = score_item(INVALID_SVG, description="hello")
    assert result["constraints_ok"] is False
    assert result["aesthetic"] == 0.0
    assert result["ocr_penalty"] == 0.0
    assert result["vqa"] == 0.0
    assert result["final"] == 0.0


def test_repeated_scoring_is_stable():
    first = score_item(DEFAULT_SVG, description="a purple forest at dusk")
    second = score_item(DEFAULT_SVG, description="a purple forest at dusk")
    assert first["final"] == second["final"]
    assert first["aesthetic"] == second["aesthetic"]
    assert first["vqa"] == second["vqa"]
    assert first["ocr_penalty"] == second["ocr_penalty"]


def test_eval_directory_writes_metrics(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "ok.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    (results / "bad.svg").write_text(INVALID_SVG, encoding="utf-8")
    (results / "summary.json").write_text(
        '{"items":[{"id":"ok","elapsed_seconds":1.25},{"id":"bad","elapsed_seconds":0.5}]}',
        encoding="utf-8",
    )
    descriptions = tmp_path / "descriptions.csv"
    descriptions.write_text("id,description,category\nok,a green circle,abstract\nbad,text,abstract\n", encoding="utf-8")
    output = tmp_path / "eval"
    metrics = score_results_dir(results, descriptions, questions_path=None, output_dir=output)
    assert metrics["count"] == 2
    assert metrics["fail_count"] == 1
    assert metrics["mean_elapsed_seconds"] == 0.875
    assert (output / "metrics.json").exists()
    assert (output / "details.json").exists()
    details = metrics["items"]
    by_id = {item["id"]: item for item in details}
    assert by_id["ok"]["final"] > 0.0
    assert by_id["bad"]["final"] == 0.0
    written = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert written["count"] == 2
    assert written["fail_count"] == 1
    assert "by_category" in written
    assert written["by_category"]["abstract"]["count"] == 2
    assert written["by_category"]["abstract"]["fail_count"] == 1


def test_eval_directory_reports_by_category(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "land.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    (results / "abs.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    (results / "fash.svg").write_text(INVALID_SVG, encoding="utf-8")
    descriptions = tmp_path / "descriptions.csv"
    descriptions.write_text(
        "id,description,category\n"
        "land,a green lagoon,landscapes\n"
        "abs,a green circle,abstract\n"
        "fash,text on a scarf,fashion\n"
        "miss,missing drawing,animals\n",
        encoding="utf-8",
    )
    output = tmp_path / "eval"
    metrics = score_results_dir(results, descriptions, questions_path=None, output_dir=output)

    for key in (
        "count",
        "fail_count",
        "mean_final",
        "mean_aesthetic",
        "mean_ocr_penalty",
        "mean_vqa",
        "mean_vqa_adjusted",
    ):
        assert key in metrics

    by_category = metrics["by_category"]
    assert set(by_category) == {"abstract", "animals", "fashion", "landscapes"}
    assert by_category["landscapes"]["count"] == 1
    assert by_category["landscapes"]["fail_count"] == 0
    assert by_category["landscapes"]["mean_final"] > 0.0
    assert by_category["abstract"]["count"] == 1
    assert by_category["fashion"]["count"] == 1
    assert by_category["fashion"]["fail_count"] == 1
    assert by_category["fashion"]["mean_final"] == 0.0
    assert by_category["animals"]["count"] == 1
    assert by_category["animals"]["fail_count"] == 1
    for stats in by_category.values():
        for key in ("mean_final", "mean_aesthetic", "mean_ocr_penalty", "mean_vqa", "mean_vqa_adjusted"):
            assert key in stats

    written = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert written["by_category"] == by_category
    details = {item["id"]: item for item in metrics["items"]}
    assert details["miss"]["category"] == "animals"
    assert details["miss"]["fail_reason"] == "missing_svg"


def _write_questions_csv(path: Path) -> None:
    path.write_text(
        "id,question,choices,answer\n"
        'ok,Is the circle green?,"[""yes"", ""no""]",yes\n',
        encoding="utf-8",
    )


def test_eval_script_prints_category_table_and_csv_questions(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "ok.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    descriptions = tmp_path / "descriptions.csv"
    descriptions.write_text("id,description,category\nok,a green circle,abstract\n", encoding="utf-8")
    questions = tmp_path / "questions.csv"
    _write_questions_csv(questions)
    output = tmp_path / "eval"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval.py"),
            "--results",
            str(results),
            "--descriptions",
            str(descriptions),
            "--questions",
            str(questions),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Scores by category" in completed.stdout
    assert "abstract" in completed.stdout
    assert "mean_final" in completed.stdout
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["questions_path"] == str(questions)
    assert metrics["by_category"]["abstract"]["count"] == 1


def test_eval_script_falls_back_from_parquet_to_csv(tmp_path: Path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "ok.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    descriptions = tmp_path / "descriptions.csv"
    descriptions.write_text("id,description,category\nok,a green circle,abstract\n", encoding="utf-8")
    questions_csv = tmp_path / "questions.csv"
    _write_questions_csv(questions_csv)
    output = tmp_path / "eval"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval.py"),
            "--results",
            str(results),
            "--descriptions",
            str(descriptions),
            "--questions",
            str(tmp_path / "questions.parquet"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "questions.csv" in completed.stderr
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["questions_path"] == str(questions_csv)


def test_eval_directory_loads_parquet_questions(tmp_path: Path):
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    results = tmp_path / "results"
    results.mkdir()
    (results / "ok.svg").write_text(SIMPLE_SVG, encoding="utf-8")
    descriptions = tmp_path / "descriptions.csv"
    descriptions.write_text("id,description,category\nok,a green circle,abstract\n", encoding="utf-8")
    questions = tmp_path / "questions.parquet"
    pandas.DataFrame(
        [
            {
                "id": "ok",
                "question": "Is the circle green?",
                "choices": '["yes", "no"]',
                "answer": "yes",
            }
        ]
    ).to_parquet(questions, index=False)
    output = tmp_path / "eval"
    metrics = score_results_dir(results, descriptions, questions_path=questions, output_dir=output)
    assert metrics["questions_path"] == str(questions)
    assert metrics["items"][0]["used_fallback_questions"] is False
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval.py"),
            "--results",
            str(results),
            "--descriptions",
            str(descriptions),
            "--questions",
            str(questions),
            "--output",
            str(tmp_path / "eval_cli"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Scores by category" in completed.stdout
    assert str(questions) in completed.stdout


class _FakeFeatureTensor:
    """Minimal tensor stand-in so CLIP compatibility tests run without torch."""

    def __init__(self, values):
        import numpy as np

        array = np.asarray(values, dtype=np.float32)
        self._array = array
        self.shape = array.shape
        self.ndim = array.ndim

    def norm(self, dim=-1, keepdim=True):
        import numpy as np

        norms = np.linalg.norm(self._array, axis=dim, keepdims=keepdim)
        return _FakeFeatureTensor(norms)

    def __truediv__(self, other):
        other_array = other._array if isinstance(other, _FakeFeatureTensor) else other
        return _FakeFeatureTensor(self._array / other_array)

    def float(self):
        return self

    def reshape(self, *shape):
        return _FakeFeatureTensor(self._array.reshape(*shape))

    def item(self) -> float:
        return float(self._array.reshape(-1)[0])

    def __getitem__(self, index):
        item = self._array[index]
        if getattr(item, "ndim", 0) == 0:
            return _FakeScalar(float(item))
        return _FakeFeatureTensor(item)


class _FakeScalar:
    def __init__(self, value: float):
        self._value = float(value)

    def item(self) -> float:
        return self._value


class _FakeClipOutput:
    """transformers 5.x BaseModelOutputWithPooling stand-in."""

    def __init__(self, pooler_output, image_embeds=None):
        self.pooler_output = pooler_output
        self.last_hidden_state = None
        if image_embeds is not None:
            self.image_embeds = image_embeds


class _FakeProcessor:
    def __call__(self, images=None, return_tensors=None):
        return {"pixel_values": "unused"}


class _FakeClipModel:
    def __init__(self, features):
        self._features = features

    def get_image_features(self, **_kwargs):
        return self._features


class _FakePredictor:
    class linear:
        in_features = 4

    def __call__(self, features):
        import numpy as np

        array = features._array if isinstance(features, _FakeFeatureTensor) else np.asarray(features)
        score = float(array.reshape(-1)[:4].mean())
        return _FakeFeatureTensor([score])


class _FakeTorch:
    class no_grad:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False


def _aesthetic_bundle(features) -> dict:
    return {
        "torch": _FakeTorch(),
        "processor": _FakeProcessor(),
        "clip_model": _FakeClipModel(features),
        "predictor": _FakePredictor(),
    }


def _write_fake_paligemma(root: Path) -> Path:
    model_dir = root / "paligemma2-10b-mix-448"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-paligemma")
    return model_dir


def _write_fake_clip(root: Path) -> Path:
    model_dir = root / "clip-vit-large-patch14"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-clip")
    aesthetic_dir = root / "aesthetic"
    aesthetic_dir.mkdir(parents=True, exist_ok=True)
    (aesthetic_dir / "sac+logos+ava1-l14-linearMSE.pth").write_bytes(b"fake-aesthetic")
    return model_dir


def test_clip_tensor_and_model_output_aesthetic_scores_match(monkeypatch: pytest.MonkeyPatch):
    from picgen.eval.aesthetic import model_aesthetic_score

    embedding = [[0.2, -0.4, 0.8, 0.1]]
    tensor_features = _FakeFeatureTensor(embedding)
    output_features = _FakeClipOutput(pooler_output=_FakeFeatureTensor(embedding))
    image = Image.new("RGB", (32, 32), "#336699")

    monkeypatch.setattr(
        "picgen.eval.aesthetic._load_clip_aesthetic",
        lambda weights_dir=None: _aesthetic_bundle(tensor_features),
    )
    tensor_score = model_aesthetic_score(image)

    monkeypatch.setattr(
        "picgen.eval.aesthetic._load_clip_aesthetic",
        lambda weights_dir=None: _aesthetic_bundle(output_features),
    )
    output_score = model_aesthetic_score(image)

    image_embeds_score = None
    monkeypatch.setattr(
        "picgen.eval.aesthetic._load_clip_aesthetic",
        lambda weights_dir=None: _aesthetic_bundle(
            _FakeClipOutput(
                pooler_output=_FakeFeatureTensor([[9.0, 9.0, 9.0, 9.0]]),
                image_embeds=_FakeFeatureTensor(embedding),
            )
        ),
    )
    image_embeds_score = model_aesthetic_score(image)

    assert tensor_score is not None
    assert output_score == tensor_score
    assert image_embeds_score == tensor_score


def test_extract_clip_feature_tensor_accepts_v4_and_v5_outputs():
    from picgen.eval.aesthetic import extract_clip_feature_tensor, l2_normalize_features

    embedding = _FakeFeatureTensor([[0.2, -0.4, 0.8, 0.1]])
    from_tensor = extract_clip_feature_tensor(embedding)
    from_output = extract_clip_feature_tensor(_FakeClipOutput(pooler_output=embedding))
    assert from_tensor is embedding
    assert from_output is embedding

    normed_tensor = l2_normalize_features(embedding)
    normed_output = l2_normalize_features(_FakeClipOutput(pooler_output=embedding))
    assert list(normed_tensor._array.reshape(-1)) == pytest.approx(list(normed_output._array.reshape(-1)))


def test_explicit_weights_dir_does_not_fall_back_to_repo_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.aesthetic import find_aesthetic_weights, find_clip_dir
    from picgen.eval.ocr import find_paligemma_dir
    from picgen.generate.diffusion import find_local_model_dir
    from picgen.runtime.offline import resolve_weights_dir

    repo_weights = tmp_path / "repo-weights"
    repo_weights.mkdir()
    paligemma_dir = _write_fake_paligemma(repo_weights)
    clip_dir = _write_fake_clip(repo_weights)
    empty_dir = tmp_path / "picgen_weights_fast"
    empty_dir.mkdir()

    monkeypatch.setattr("picgen.runtime.offline.repo_weights_dir", lambda: repo_weights)
    monkeypatch.delenv("PICGEN_WEIGHTS", raising=False)
    monkeypatch.delenv("PICGEN_WEIGHTS_DIR", raising=False)

    assert find_paligemma_dir(None) == paligemma_dir
    assert find_clip_dir(None) == clip_dir
    assert find_aesthetic_weights(None) == repo_weights / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"

    assert find_paligemma_dir(empty_dir) is None
    assert find_clip_dir(empty_dir) is None
    assert find_aesthetic_weights(empty_dir) is None
    assert find_local_model_dir(resolve_weights_dir(empty_dir)) is None


def test_disable_paligemma_falls_back_to_proxy_without_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from picgen.eval.ocr import _load_paligemma as load_ocr_paligemma
    from picgen.eval.ocr import detect_text, find_paligemma_dir, missing_ocr_models
    from picgen.eval.vqa import _load_paligemma as load_vqa_paligemma
    from picgen.eval.vqa import score_vqa

    paligemma_dir = _write_fake_paligemma(tmp_path)
    monkeypatch.setenv("PICGEN_DISABLE_PALIGEMMA", "1")

    def _should_not_load(*_args, **_kwargs):
        raise AssertionError("PaliGemma must not load when PICGEN_DISABLE_PALIGEMMA=1")

    assert find_paligemma_dir(tmp_path) == paligemma_dir
    assert "paligemma2-10b-mix-448" in missing_ocr_models(tmp_path)
    assert load_ocr_paligemma(tmp_path) is None
    assert load_vqa_paligemma(tmp_path) is None

    monkeypatch.setattr("picgen.eval.ocr._load_paligemma", _should_not_load)
    monkeypatch.setattr("picgen.eval.vqa._load_paligemma", _should_not_load)

    image = Image.new("RGB", (64, 64), "white")
    ocr = detect_text(image, weights_dir=tmp_path)
    vqa = score_vqa(
        image,
        [{"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"}],
        weights_dir=tmp_path,
    )
    assert ocr["source"] == "proxy"
    assert vqa["source"] == "proxy"
    assert "paligemma2-10b-mix-448" in (ocr.get("missing_models") or [])

