from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
NOTEBOOK = ROOT / "notebooks" / "kaggle_full_eval.ipynb"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_kaggle_eval = _load_script("run_kaggle_eval")
download_weights = _load_script("download_weights")


def _notebook_payload() -> dict:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    return payload


def _notebook_text() -> str:
    chunks = []
    for cell in _notebook_payload()["cells"]:
        source = cell.get("source") or ""
        chunks.append("".join(source) if isinstance(source, list) else str(source))
    return "\n".join(chunks)


def _phase_a_configs() -> list[dict]:
    for cell in _notebook_payload()["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source") or ""
        text = "".join(source) if isinstance(source, list) else str(source)
        if "PHASE_A_CONFIGS" not in text:
            continue
        tree = ast.parse(text)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PHASE_A_CONFIGS":
                    configs = ast.literal_eval(node.value)
                    assert isinstance(configs, list)
                    return configs
    raise AssertionError("PHASE_A_CONFIGS was not found in the eval notebook")


def _cli_flags(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
                    if arg.value.startswith("--"):
                        flags.add("--no-" + arg.value[2:])
    return flags


class _FakeGenerator:
    backend_name = "template"
    last_fallback = False

    def __init__(self, stats):
        self.last_rerank_stats = stats
        self.preload_calls = 0

    def preload_reranker(self):
        self.preload_calls += 1
        return True

    def predict(self, description, questions=None):
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" '
            'viewBox="0 0 384 384"><rect width="384" height="384" fill="#ffffff"/></svg>'
        )

    def release(self):
        return None


def test_eval_logging_is_configured_at_startup():
    source = Path(run_kaggle_eval.__file__).read_text(encoding="utf-8")
    assert 'logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")' in source
    run_kaggle_eval.configure_eval_logging()


def test_normalize_and_fail_fast_when_paligemma_did_not_load():
    stats = {"paligemma_loaded": False, "ocr_source": "heuristic", "clip_loaded": False}
    normalized = run_kaggle_eval.normalize_rerank_stats(stats)
    assert normalized["paligemma_loaded"] is False
    assert normalized["ocr_source"] == "heuristic"
    with pytest.raises(RuntimeError, match="paligemma_loaded=False"):
        run_kaggle_eval.assert_real_paligemma_rerank(stats)


def test_fail_fast_when_ocr_source_is_heuristic():
    stats = [{"paligemma_loaded": True, "ocr_source": "heuristic", "perturbed": True}]
    with pytest.raises(RuntimeError, match="ocr_source='heuristic'"):
        run_kaggle_eval.assert_real_paligemma_rerank(stats)


def test_real_paligemma_rerank_stats_are_accepted():
    stats = {
        "paligemma_loaded": True,
        "clip_loaded": True,
        "ocr_source": "paligemma",
        "ocr_sources": ["paligemma"],
        "perturbed_count": 1,
    }
    normalized = run_kaggle_eval.assert_real_paligemma_rerank(stats)
    assert normalized["paligemma_loaded"] is True
    assert normalized["ocr_source"] == "paligemma"


def _pipeline_rerank_stats(*, paligemma_loaded: bool, ocr_source: str, clip_loaded: bool | None = None):
    from picgen.generate.pipeline import _RerankStats

    loaded_clip = paligemma_loaded if clip_loaded is None else clip_loaded
    return _RerankStats(
        [
            {
                "candidate": 0,
                "vectorizer": "opencv",
                "score": 0.81,
                "perturbed": True,
                "ocr_clean": True,
            }
        ],
        {
            "paligemma_rerank_enabled": True,
            "paligemma_loaded": paligemma_loaded,
            "clip_loaded": loaded_clip,
            "ocr_source": ocr_source,
            "selected_candidate_index": 0,
            "selected_perturbed": True,
            "candidates_total": 1,
            "candidates_clean": 1,
            "selected_ocr_raw_chars": 0,
            "selected_ocr_pre_chars": 0,
            "selected_final_off": 0.81,
            "selected_final_on": 0.77,
        },
    )


def _notebook_preflight_probe(details_item: dict) -> dict:
    """Mirror notebooks/kaggle_full_eval.ipynb first_rerank_stats + assertion."""
    rerank = details_item.get("rerank") if isinstance(details_item.get("rerank"), dict) else {}
    raw = details_item.get("last_rerank_stats")
    paligemma_loaded = rerank.get("paligemma_loaded", details_item.get("paligemma_loaded"))
    ocr_source = rerank.get("ocr_source", details_item.get("ocr_source"))
    if paligemma_loaded is None and isinstance(raw, dict):
        paligemma_loaded = raw.get("paligemma_loaded")
    if ocr_source is None and isinstance(raw, dict):
        ocr_source = raw.get("ocr_source")
    probe = {
        "paligemma_loaded": paligemma_loaded,
        "ocr_source": ocr_source,
        "ocr_sources": rerank.get("ocr_sources") or [],
        "last_rerank_stats": raw,
        "rerank": rerank,
    }
    if paligemma_loaded is not True or ocr_source != "paligemma":
        raise RuntimeError(
            "Pre-flight PaliGemma rerank probe failed: "
            f"paligemma_loaded={paligemma_loaded!r} ocr_source={ocr_source!r}. "
            "Aborting before Phase A."
        )
    return probe


def test_rerank_stats_object_round_trips_through_eval_and_preflight():
    loaded = _pipeline_rerank_stats(paligemma_loaded=True, ocr_source="paligemma")
    normalized = run_kaggle_eval.normalize_rerank_stats(loaded)
    assert normalized["paligemma_loaded"] is True
    assert normalized["ocr_source"] == "paligemma"
    assert normalized["clip_loaded"] is True
    assert normalized["perturbed_count"] >= 1
    assert "paligemma" in (normalized["ocr_sources"] or [])

    serialized = run_kaggle_eval.jsonable(loaded)
    assert isinstance(serialized, dict)
    assert serialized["paligemma_loaded"] is True
    assert serialized["ocr_source"] == "paligemma"
    assert serialized["selected_candidate_index"] == 0
    assert serialized["selected_perturbed"] is True
    assert isinstance(serialized.get("summary"), dict)
    assert serialized["summary"]["paligemma_loaded"] is True
    assert serialized["candidates"][0]["candidate"] == 0
    round_tripped = json.loads(json.dumps(serialized))
    restored = run_kaggle_eval.normalize_rerank_stats(round_tripped)
    assert restored["paligemma_loaded"] is True
    assert restored["ocr_source"] == "paligemma"

    accepted = run_kaggle_eval.assert_real_paligemma_rerank(loaded)
    assert accepted["paligemma_loaded"] is True
    details_item = {
        "id": "p0",
        "last_rerank_stats": serialized,
        "rerank": {key: value for key, value in normalized.items() if key != "raw"},
    }
    probe = _notebook_preflight_probe(details_item)
    assert probe["paligemma_loaded"] is True
    assert probe["ocr_source"] == "paligemma"

    fallback = _pipeline_rerank_stats(paligemma_loaded=False, ocr_source="heuristic")
    fallback_normalized = run_kaggle_eval.normalize_rerank_stats(fallback)
    assert fallback_normalized["paligemma_loaded"] is False
    assert fallback_normalized["ocr_source"] == "heuristic"
    fallback_serialized = run_kaggle_eval.jsonable(fallback)
    assert fallback_serialized["paligemma_loaded"] is False
    assert fallback_serialized["ocr_source"] == "heuristic"
    assert fallback_serialized["candidates"][0]["perturbed"] is True
    with pytest.raises(RuntimeError, match="PaliGemma rerank is not active"):
        run_kaggle_eval.assert_real_paligemma_rerank(fallback)
    with pytest.raises(RuntimeError, match="Pre-flight PaliGemma rerank probe failed"):
        _notebook_preflight_probe(
            {
                "id": "p0",
                "last_rerank_stats": fallback_serialized,
                "rerank": {key: value for key, value in fallback_normalized.items() if key != "raw"},
            }
        )


def test_fail_fast_when_paligemma_fields_are_missing_or_none():
    with pytest.raises(RuntimeError, match="paligemma_loaded=None"):
        run_kaggle_eval.assert_real_paligemma_rerank(None)
    with pytest.raises(RuntimeError, match="paligemma_loaded=None"):
        run_kaggle_eval.assert_real_paligemma_rerank({"ocr_source": None})
    with pytest.raises(RuntimeError, match="ocr_source=None"):
        run_kaggle_eval.assert_real_paligemma_rerank({"paligemma_loaded": True})
    with pytest.raises(RuntimeError, match="ocr_source='heuristic'"):
        run_kaggle_eval.assert_real_paligemma_rerank(
            _pipeline_rerank_stats(paligemma_loaded=True, ocr_source="heuristic")
        )


def test_generate_system_svg_persists_rerank_stats_and_fails_fast(tmp_path: Path, monkeypatch):
    captured = {}

    def fake_model(*_args, **kwargs):
        captured["kwargs"] = kwargs
        return _FakeGenerator({"paligemma_loaded": False, "ocr_source": "heuristic"})

    monkeypatch.setattr(run_kaggle_eval, "Model", fake_model)
    args = run_kaggle_eval.parse_args(
        ["--paligemma-rerank", "--require-real-scores", "--systems", "template"]
    )
    rows = [{"id": "p0", "description": "a red circle", "category": "abstract"}]
    with pytest.raises(RuntimeError, match="PaliGemma rerank is not active"):
        run_kaggle_eval.generate_system_svg(
            rows,
            tmp_path / "gen",
            system="template",
            args=args,
            weights_dir=tmp_path,
            questions_by_id={},
        )
    assert captured["kwargs"].get("paligemma_rerank") is True
    if run_kaggle_eval.generator_supports_require_paligemma_rerank():
        assert captured["kwargs"].get("require_paligemma_rerank") is True


def test_generate_system_svg_preloads_reranker_before_prompt_loop(tmp_path: Path, monkeypatch):
    order: list[str] = []
    holder: dict[str, _FakeGenerator] = {}

    class TrackingGenerator(_FakeGenerator):
        def preload_reranker(self):
            order.append("preload")
            return super().preload_reranker()

        def predict(self, description, questions=None):
            order.append("predict")
            return super().predict(description, questions=questions)

    def fake_model(*_args, **_kwargs):
        generator = TrackingGenerator(
            {"paligemma_loaded": True, "clip_loaded": True, "ocr_source": "paligemma"}
        )
        holder["model"] = generator
        return generator

    monkeypatch.setattr(run_kaggle_eval, "Model", fake_model)
    args = run_kaggle_eval.parse_args(
        ["--paligemma-rerank", "--require-real-scores", "--systems", "template"]
    )
    rows = [
        {"id": "p0", "description": "a red circle", "category": "abstract"},
        {"id": "p1", "description": "a blue square", "category": "abstract"},
    ]
    run_kaggle_eval.generate_system_svg(
        rows,
        tmp_path / "gen",
        system="template",
        args=args,
        weights_dir=tmp_path,
        questions_by_id={},
    )
    assert order == ["preload", "predict", "predict"]
    assert holder["model"].preload_calls == 1


def test_generate_system_svg_skips_preload_when_paligemma_rerank_is_off(tmp_path: Path, monkeypatch):
    holder: dict[str, _FakeGenerator] = {}

    def fake_model(*_args, **_kwargs):
        generator = _FakeGenerator({"paligemma_loaded": False, "ocr_source": "heuristic"})
        holder["model"] = generator
        return generator

    monkeypatch.setattr(run_kaggle_eval, "Model", fake_model)
    args = run_kaggle_eval.parse_args(["--systems", "template"])
    rows = [{"id": "p0", "description": "a red circle", "category": "abstract"}]
    run_kaggle_eval.generate_system_svg(
        rows,
        tmp_path / "gen",
        system="template",
        args=args,
        weights_dir=tmp_path,
        questions_by_id={},
    )
    assert holder["model"].preload_calls == 0


def test_generate_system_svg_writes_last_rerank_stats(tmp_path: Path, monkeypatch):
    stats = {
        "paligemma_loaded": True,
        "clip_loaded": True,
        "ocr_source": "paligemma",
        "perturbed_count": 2,
    }
    monkeypatch.setattr(run_kaggle_eval, "Model", lambda *_args, **_kwargs: _FakeGenerator(stats))
    args = run_kaggle_eval.parse_args(
        ["--paligemma-rerank", "--require-real-scores", "--systems", "template"]
    )
    rows = [{"id": "p0", "description": "a red circle", "category": "abstract"}]
    summary = run_kaggle_eval.generate_system_svg(
        rows,
        tmp_path / "gen",
        system="template",
        args=args,
        weights_dir=tmp_path,
        questions_by_id={},
    )
    details = json.loads((tmp_path / "gen" / "details.json").read_text(encoding="utf-8"))
    persisted = json.loads((tmp_path / "gen" / "summary.json").read_text(encoding="utf-8"))
    assert details[0]["last_rerank_stats"]["paligemma_loaded"] is True
    assert details[0]["rerank"]["ocr_source"] == "paligemma"
    assert summary["paligemma_rerank_loaded_count"] == 1
    assert persisted["clip_rerank_loaded_count"] == 1
    assert persisted["ocr_sources"] == ["paligemma"]
    assert persisted["perturbed_count"] == 2


def test_merge_rerank_stats_into_details_json(tmp_path: Path):
    generation = {
        "items": [
            {
                "id": "holdout01",
                "last_rerank_stats": {"paligemma_loaded": True, "ocr_source": "paligemma"},
                "rerank": {"paligemma_loaded": True, "ocr_source": "paligemma", "ocr_sources": ["paligemma"]},
            }
        ]
    }
    details = [{"id": "holdout01", "ocr_penalty": 1.0, "ocr_chars": 0, "final": 0.8}]
    merged = run_kaggle_eval.merge_generation_rerank_into_details(details, generation)
    run_kaggle_eval.persist_item_diagnostics(tmp_path, merged)
    payload = json.loads((tmp_path / "details.json").read_text(encoding="utf-8"))
    assert payload[0]["last_rerank_stats"]["ocr_source"] == "paligemma"
    aggregate = run_kaggle_eval.aggregate_rerank_stats(merged)
    run_kaggle_eval.persist_rerank_summary(tmp_path, aggregate)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["paligemma_rerank_loaded_count"] == 1
    assert summary["ocr_sources"] == ["paligemma"]


def test_ocr_hit_count_uses_every_details_row_not_worst_five():
    details = []
    for index in range(30):
        hit = index < 7
        details.append(
            {
                "id": f"h{index:02d}",
                "ocr_penalty": 0.4 if hit else 1.0,
                "ocr_pen": 0.4 if hit else 1.0,
                "ocr_chars": 9 if hit else 0,
                "final": 0.1 if hit else 0.9,
            }
        )
    hits, total = run_kaggle_eval.count_ocr_hits(details)
    assert (hits, total) == (7, 30)
    assert run_kaggle_eval.format_ocr_hits(details) == "7/30"
    worst = run_kaggle_eval.bottom_scoring_prompts(details, limit=5)
    assert len(worst) == 5
    markdown = run_kaggle_eval.render_markdown(
        {
            "datasets_requested": ["holdout"],
            "systems": ["sd-turbo"],
            "vectorizer": "opencv",
            "candidates": 4,
            "ocr_guard": False,
            "metric_opt": False,
            "metric_opt_raster_enhance": False,
            "preprocess": True,
            "weights_dir": "/tmp/weights",
            "limit": None,
            "gpu": {"message": "CUDA: fake"},
            "score_sources": {"vqa": ["paligemma"], "ocr": ["paligemma"], "aesthetic": ["clip"]},
            "real_scores": True,
            "datasets": {
                "holdout": {
                    "label": "Holdout 30",
                    "descriptions": "train.csv",
                    "questions": "questions.csv",
                    "count": 30,
                    "systems": {
                        "sd-turbo": {
                            "metrics": {
                                "count": 30,
                                "fail_count": 0,
                                "mean_final": 0.7,
                                "mean_vqa": 0.7,
                                "mean_aesthetic": 0.6,
                                "mean_ocr_penalty": 0.86,
                                "by_category": {},
                                "ocr_hits": "7/30",
                            },
                            "generation": {"count": 30, "fallback_count": 0, "mean_elapsed_seconds": 1.0},
                            "fallback_count": 0,
                            "items": details,
                            "ocr_hits": "7/30",
                            "bottom5": worst,
                        }
                    },
                }
            },
        }
    )
    assert "ocr_hits: `7/30`" in markdown
    assert "ocr_hits: `5/30`" not in markdown


def test_ocr_hit_detects_penalty_or_char_threshold():
    assert run_kaggle_eval.is_ocr_hit({"ocr_pen": 0.98, "ocr_chars": 0}) is True
    assert run_kaggle_eval.is_ocr_hit({"ocr_penalty": 1.0, "ocr_chars": 5}) is True
    assert run_kaggle_eval.is_ocr_hit({"ocr_penalty": 0.99, "ocr_chars": 4}) is False


def test_notebook_json_round6_matrix_and_preflight_probe():
    payload = _notebook_payload()
    assert payload["cells"]
    text = _notebook_text()
    configs = _phase_a_configs()
    assert [cfg["name"] for cfg in configs] == [
        "sd-turbo-r10-c4-pg",
        "sd-turbo-r10-c6-pg",
        "sd-turbo-r10-c8-pg",
    ]
    expected_candidates = {
        "sd-turbo-r10-c4-pg": 4,
        "sd-turbo-r10-c6-pg": 6,
        "sd-turbo-r10-c8-pg": 8,
    }
    for cfg in configs:
        flags = list(cfg["flags"])
        assert cfg["system"] == "sd-turbo"
        assert cfg["candidates"] == expected_candidates[cfg["name"]]
        assert "--paligemma-rerank" in flags
        assert "--no-preprocess-aware-rerank" not in flags
        assert "--vectorizer" in flags
    assert "sdxl-turbo-r6" not in text
    assert "sdxl-turbo-r5" not in text
    assert "Pre-flight PaliGemma rerank probe" in text
    assert '"--limit", "1"' in text
    assert "paligemma_loaded is not True" in text
    assert 'ocr_source != "paligemma"' in text
    assert "Round 10 evaluation complete. No submission.csv was written." in text
    assert "sd-turbo-r10-c6-pg" in text
    assert "--score-both-preprocess" in text
    assert "--require-real-scores" in text
    assert "ocr_hits" in text
    probe_at = text.find("Pre-flight probe: 1 official prompt")
    phase_at = text.find("phase_a_rows = []")
    assert 0 <= probe_at < phase_at
    lowered = text.lower()
    assert "kaggle competitions submit" not in lowered
    assert "competitions.api" not in lowered
    assert "competition_sources" not in text or "competition_sources stays" in text


def test_notebook_cli_flags_exist_on_eval_and_download_scripts():
    text = _notebook_text()
    notebook_flags = set(re.findall(r'"(--[A-Za-z0-9-]+)"', text))
    allowed = _cli_flags(SCRIPTS / "run_kaggle_eval.py") | _cli_flags(SCRIPTS / "download_weights.py")
    unknown = sorted(flag for flag in notebook_flags if flag not in allowed)
    assert unknown == []
    for cfg in _phase_a_configs():
        for flag in cfg["flags"]:
            if str(flag).startswith("--"):
                assert flag in allowed
