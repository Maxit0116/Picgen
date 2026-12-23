from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from picgen.eval.ocr import heuristic_detect_chars, ocr_penalty
from picgen.eval.score import harmonic_mean_vqa_aesthetic, score_item, score_results_dir
from picgen.svg.fallback import DEFAULT_SVG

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


def test_ocr_penalty_allows_four_chars_then_decays():
    assert ocr_penalty(0) == 1.0
    assert ocr_penalty(4) == 1.0
    assert ocr_penalty(5) < 1.0
    assert ocr_penalty(8) < ocr_penalty(5)


def test_ocr_proxy_detects_rendered_text_and_ignores_stripes():
    text_image = Image.new("RGB", (384, 384), "white")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 42)
    except OSError:
        font = ImageFont.load_default()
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
