from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_kaggle_eval = _load_script("run_kaggle_eval")


def test_bottom_scoring_prompts_include_ocr_diagnostics_when_penalized():
    details = [
        {
            "id": "clean",
            "category": "abstract",
            "final": 0.9,
            "vqa_adjusted": 0.9,
            "aesthetic": 0.8,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": 120,
            "description": "clean geometry",
        },
        {
            "id": "texty",
            "category": "fashion",
            "final": 0.2,
            "vqa_adjusted": 0.3,
            "aesthetic": 0.4,
            "ocr_penalty": 0.25,
            "ocr_chars": 11,
            "ocr_text": "SALE 50%",
            "svg_bytes": 800,
            "description": "poster with letters",
        },
    ]
    worst = run_kaggle_eval.bottom_scoring_prompts(details, limit=2)
    assert worst[0]["id"] == "texty"
    assert worst[0]["ocr_pen"] == 0.25
    assert worst[0]["ocr_chars"] == 11
    assert worst[0]["ocr_text"] == "SALE 50%"
    assert "ocr_text" not in worst[1]
    assert "ocr_chars" not in worst[1]


def test_enrich_ocr_diagnostics_keeps_existing_text():
    items = [
        {
            "id": "texty",
            "ocr_penalty": 0.4,
            "ocr_chars": 8,
            "ocr_text": "HELLO",
        },
        {
            "id": "clean",
            "ocr_penalty": 1.0,
            "ocr_chars": 1,
        },
    ]
    enriched = run_kaggle_eval.enrich_ocr_diagnostics(items)
    assert enriched[0]["ocr_text"] == "HELLO"
    assert enriched[0]["ocr_chars"] == 8
    assert "ocr_text" not in enriched[1]


def test_render_markdown_reports_ocr_text_for_penalized_bottom_items():
    report = {
        "datasets_requested": ["custom"],
        "systems": ["template"],
        "vectorizer": "opencv",
        "candidates": 1,
        "ocr_guard": False,
        "metric_opt": False,
        "metric_opt_raster_enhance": False,
        "preprocess": False,
        "weights_dir": "/tmp/weights",
        "limit": 1,
        "gpu": {"message": "CUDA: fake"},
        "score_sources": {"vqa": ["proxy"], "ocr": ["proxy"], "aesthetic": ["proxy"]},
        "real_scores": False,
        "datasets": {
            "custom": {
                "label": "Custom dataset",
                "descriptions": "desc.csv",
                "questions": "q.csv",
                "count": 1,
                "systems": {
                    "template": {
                        "metrics": {
                            "count": 1,
                            "fail_count": 0,
                            "mean_final": 0.2,
                            "mean_vqa": 0.3,
                            "mean_aesthetic": 0.4,
                            "mean_ocr_penalty": 0.25,
                            "by_category": {},
                        },
                        "generation": {"count": 1, "fallback_count": 0, "mean_elapsed_seconds": 0.1},
                        "fallback_count": 0,
                        "bottom5": [
                            {
                                "id": "texty",
                                "category": "fashion",
                                "final": 0.2,
                                "vqa_adj": 0.3,
                                "aesthetic": 0.4,
                                "ocr_pen": 0.25,
                                "ocr_chars": 11,
                                "ocr_text": "SALE 50%",
                                "svg_bytes": 800,
                                "description": "poster with letters",
                            }
                        ],
                    }
                },
            }
        },
    }
    markdown = run_kaggle_eval.render_markdown(report)
    assert "ocr_chars" in markdown
    assert "ocr_text" in markdown
    assert "SALE 50%" in markdown
    assert "11" in markdown


def test_persist_item_diagnostics_writes_ocr_fields(tmp_path: Path):
    details = [
        {
            "id": "texty",
            "ocr_penalty": 0.25,
            "ocr_chars": 11,
            "ocr_text": "SALE 50%",
        }
    ]
    run_kaggle_eval.persist_item_diagnostics(tmp_path, details)
    payload = json.loads((tmp_path / "items" / "texty.json").read_text(encoding="utf-8"))
    assert payload["ocr_text"] == "SALE 50%"
    assert payload["ocr_chars"] == 11
    details_payload = json.loads((tmp_path / "details.json").read_text(encoding="utf-8"))
    assert details_payload[0]["ocr_text"] == "SALE 50%"


def test_release_between_backends_is_safe_without_cuda(monkeypatch):
    calls = {"paligemma": 0, "gc": 0}

    def fake_release():
        calls["paligemma"] += 1

    monkeypatch.setattr(run_kaggle_eval, "release_paligemma", fake_release)
    monkeypatch.setattr(run_kaggle_eval.gc, "collect", lambda: calls.__setitem__("gc", calls["gc"] + 1))
    run_kaggle_eval.release_between_backends()
    run_kaggle_eval.release_scoring_memory()
    assert calls["paligemma"] >= 1
    assert calls["gc"] >= 1


def test_sd_turbo_baseline_cli_recipe_keeps_later_optional_flags_off():
    recipe = run_kaggle_eval.SD_TURBO_BASELINE
    assert recipe["name"] == "sd-turbo-baseline"
    assert recipe["system"] == "sd-turbo"
    assert recipe["candidates"] == 2
    assert recipe["vectorizer"] == "opencv"
    assert recipe["ocr_guard"] is False
    assert recipe["metric_opt"] is False
    assert recipe["metric_opt_raster_enhance"] is False
    assert recipe["preprocess_aware_rerank"] is False
    assert recipe["dual_vectorizer"] is False
    assert recipe["hybrid_llm_svg"] is False

    args = run_kaggle_eval.parse_args(list(run_kaggle_eval.SD_TURBO_BASELINE_FLAGS))
    assert args.systems == "sd-turbo"
    assert args.candidates == 2
    assert args.vectorizer == "opencv"
    assert args.ocr_guard is False
    assert args.metric_opt is False
    assert args.metric_opt_raster_enhance is False
    assert args.preprocess_aware_rerank is False
    assert args.dual_vectorizer is False
    assert args.hybrid_llm_svg is False
    assert run_kaggle_eval.SD_TURBO_BASELINE_CLI_GAPS


def test_parse_args_paligemma_rerank_defaults_off_and_toggles():
    default = run_kaggle_eval.parse_args([])
    assert default.paligemma_rerank is False
    enabled = run_kaggle_eval.parse_args(["--paligemma-rerank"])
    assert enabled.paligemma_rerank is True
    disabled = run_kaggle_eval.parse_args(["--no-paligemma-rerank"])
    assert disabled.paligemma_rerank is False
    assert default.timeout == 240.0
    assert enabled.timeout == 600.0
    both = run_kaggle_eval.parse_args(["--score-both-preprocess"])
    assert both.score_both_preprocess is True
    explicit = run_kaggle_eval.parse_args(["--paligemma-rerank", "--timeout", "480"])
    assert explicit.timeout == 480.0


def test_recover_ocr_diagnostics_preprocesses_png_when_scoring_used_preprocess(tmp_path: Path, monkeypatch):
    from PIL import Image

    svg_path = tmp_path / "item.svg"
    png_path = tmp_path / "item.png"
    svg_path.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
    Image.new("RGB", (24, 24), "white").save(png_path)
    seen = {"preprocess": 0, "detect_sizes": []}

    def fake_preprocess(image, config=None):
        seen["preprocess"] += 1
        return Image.new("RGB", (12, 12), "black")

    def fake_detect(image, weights_dir=None):
        seen["detect_sizes"].append(image.size)
        return {"text": "PREPTEXT", "detected_chars": 8, "penalty": 0.2, "source": "paligemma"}

    monkeypatch.setattr("picgen.eval.preprocess.preprocess_image", fake_preprocess)
    monkeypatch.setattr("picgen.eval.ocr.detect_text", fake_detect)

    recovered = run_kaggle_eval.recover_ocr_diagnostics(
        {
            "id": "item",
            "svg_path": str(svg_path),
            "ocr_penalty": 0.2,
            "ocr_chars": 8,
            "apply_preprocess": True,
        }
    )
    assert seen["preprocess"] == 1
    assert seen["detect_sizes"] == [(12, 12)]
    assert recovered["ocr_text"] == "PREPTEXT"
    assert recovered["ocr_chars"] == 8

    seen["preprocess"] = 0
    seen["detect_sizes"] = []
    raw = run_kaggle_eval.recover_ocr_diagnostics(
        {
            "id": "item",
            "svg_path": str(svg_path),
            "ocr_penalty": 0.2,
            "apply_preprocess": False,
        }
    )
    assert seen["preprocess"] == 0
    assert seen["detect_sizes"] == [(24, 24)]
    assert raw["ocr_text"] == "PREPTEXT"


def test_resolve_weights_dir_searches_tmp_weights():
    source = Path(run_kaggle_eval.__file__).read_text(encoding="utf-8")
    assert '"/tmp/weights"' in source
    candidates_start = source.index("def resolve_weights_dir")
    snippet = source[candidates_start:candidates_start + 800]
    assert snippet.index("/tmp/weights") < snippet.index("/kaggle/working/weights")
