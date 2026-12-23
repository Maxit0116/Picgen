import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from picgen.eval.preprocess import PreprocessConfig, preprocess_image
from picgen.eval.score import score_item
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.render import svg_to_png

ROOT = Path(__file__).resolve().parents[1]
SIMPLE_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <rect x="0" y="0" width="128" height="128" fill="#f2c14e"/>
  <circle cx="64" cy="64" r="28" fill="#2f5d50"/>
</svg>
""".strip()


def _textured_image(size: tuple[int, int] = (64, 48), mode: str = "RGB") -> Image.Image:
    width, height = size
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[:, :] = (40, 90, 160)
    array[8:40, 10:50] = (220, 180, 40)
    array[::3, ::2] = (255, 255, 255)
    image = Image.fromarray(array, mode="RGB")
    if mode != "RGB":
        return image.convert(mode)
    return image


def test_preprocess_is_deterministic():
    source = _textured_image()
    first = preprocess_image(source)
    second = preprocess_image(source)
    assert first.tobytes() == second.tobytes()
    assert first.size == source.size
    assert first.mode == "RGB"


def test_preprocess_preserves_size_and_rgb_mode():
    rgb = _textured_image((80, 60), "RGB")
    rgba = _textured_image((80, 60), "RGBA")
    gray = _textured_image((80, 60), "L")
    for source in (rgb, rgba, gray):
        processed = preprocess_image(source)
        assert processed.size == source.size
        assert processed.mode == "RGB"

    rendered = svg_to_png(SIMPLE_SVG, width=384, height=384)
    processed = preprocess_image(rendered)
    assert processed.size == (384, 384)
    assert processed.mode == "RGB"
    assert processed.tobytes() != rendered.convert("RGB").tobytes()


def test_preprocess_respects_disabled_steps():
    source = _textured_image()
    identity = preprocess_image(
        source,
        PreprocessConfig(
            enable_crop_resize=False,
            enable_jpeg=False,
            enable_median=False,
            enable_fft_low_pass=False,
            enable_bilateral=False,
            quantize_colors=None,
        ),
    )
    assert identity.size == source.size
    assert identity.mode == "RGB"
    assert identity.tobytes() == source.convert("RGB").tobytes()


def test_score_item_preprocess_switch_is_backward_compatible():
    default = score_item(DEFAULT_SVG, description="a circle on a beige canvas")
    explicit_off = score_item(
        DEFAULT_SVG,
        description="a circle on a beige canvas",
        apply_preprocess=False,
    )
    assert default["apply_preprocess"] is False
    assert explicit_off["apply_preprocess"] is False
    assert default["final"] == explicit_off["final"]
    assert default["aesthetic"] == explicit_off["aesthetic"]
    assert default["vqa"] == explicit_off["vqa"]
    assert default["ocr_penalty"] == explicit_off["ocr_penalty"]
    assert default["constraints_ok"] is True
    assert default["final"] > 0.0

    processed = score_item(
        DEFAULT_SVG,
        description="a circle on a beige canvas",
        apply_preprocess=True,
    )
    assert processed["apply_preprocess"] is True
    assert processed["constraints_ok"] is True
    assert processed["final"] > 0.0
    assert 0.0 <= processed["aesthetic"] <= 1.0
    assert 0.0 <= processed["vqa"] <= 1.0


def test_invalid_svg_records_preprocess_flag():
    invalid = """
    <svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
      <text x="4" y="20">hello</text>
    </svg>
    """.strip()
    result = score_item(invalid, description="hello", apply_preprocess=True)
    assert result["constraints_ok"] is False
    assert result["final"] == 0.0
    assert result["apply_preprocess"] is True


def test_baseline_report_smoke(tmp_path: Path):
    markdown_path = tmp_path / "baseline_report.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "baseline_report.py"),
            "--backend",
            "template",
            "--datasets",
            "official,val",
            "--limit",
            "2",
            "--timeout",
            "10",
            "--preprocess",
            "--output",
            str(markdown_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    json_path = markdown_path.with_suffix(".json")
    assert markdown_path.exists()
    assert json_path.exists()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Baseline comparison report" in markdown
    assert "Official 15" in markdown
    assert "Validation 80" in markdown
    assert "default_svg" in markdown
    assert "template" in markdown
    assert "by category" in markdown
    assert "Preprocess on vs off" in markdown
    assert "Wrote" in completed.stdout

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["backend"] == "template"
    assert report["preprocess"] is True
    assert report["limit"] == 2
    assert set(report["datasets"]) == {"official", "val"}
    for dataset in report["datasets"].values():
        assert dataset["count"] == 2
        assert set(dataset["modes"]) == {"off", "on"}
        for mode in dataset["modes"].values():
            assert "default_svg" in mode["systems"]
            assert "template" in mode["systems"]
            for payload in mode["systems"].values():
                metrics = payload["metrics"]
                assert metrics["count"] == 2
                assert "by_category" in metrics
                assert "mean_final" in metrics
                assert payload["generation"]["mean_elapsed_seconds"] is not None
            assert "mean_final" in mode["delta"]
        assert dataset["modes"]["off"]["systems"]["default_svg"]["metrics"]["apply_preprocess"] is False
        assert dataset["modes"]["on"]["systems"]["template"]["metrics"]["apply_preprocess"] is True
