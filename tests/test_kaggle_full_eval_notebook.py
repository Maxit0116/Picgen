from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_full_eval.ipynb"


def _notebook_text() -> str:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    chunks = []
    for cell in payload["cells"]:
        source = cell.get("source") or ""
        chunks.append("".join(source) if isinstance(source, list) else str(source))
    return "\n".join(chunks)


def test_kaggle_full_eval_notebook_is_valid_json():
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert payload["cells"]
    for cell in payload["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert "source" in cell


def test_kaggle_full_eval_notebook_bootstraps_tmp_weights_and_retries():
    text = _notebook_text()
    assert 'WEIGHTS_DIR = Path("/tmp/weights")' in text
    assert "/kaggle/working/weights" in text
    assert "25" in text
    assert "vtracer" in text
    assert "download_weights.py" in text
    assert "--verify-only" in text
    assert "DOWNLOAD_ATTEMPTS = 3" in text
    assert "sd-turbo" in text
    assert "sdxl-turbo" in text
    assert "ssd-1b" in text
    assert "clip" in text
    assert "aesthetic" in text
    assert "/kaggle/input/paligemma-2/transformers/paligemma2-10b-mix-448/1" in text
    assert "/kaggle/input/models/google/paligemma-2/transformers/paligemma2-10b-mix-448/1" in text
    assert "paligemma2-10b-mix-448" in text
    assert "ensure_kaggle_paligemma" in text
    assert "WARNING: mounted PaliGemma model is missing" not in text
    assert "PICGEN_OFFLINE" in text
    assert "PICGEN_WEIGHTS" in text
    assert "run_kaggle_eval.py" in text
    assert "--require-real-scores" in text
    assert "CUDA" in text
    helper = (ROOT / "src" / "picgen" / "eval" / "paligemma_mount.py").read_text(encoding="utf-8")
    assert "symlink_to" in helper
    assert "models/google/paligemma-2/transformers/" in helper
    assert "aborting before generation" in helper
    assert "Directories under" in helper


def _phase_a_configs() -> list[dict]:
    payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in payload["cells"]:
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


def test_kaggle_full_eval_notebook_includes_round0_sd_turbo_baseline():
    configs = _phase_a_configs()
    names = [cfg["name"] for cfg in configs]
    assert names[0] == "sd-turbo-baseline"
    assert names[1:] == ["sd-turbo-opt", "sd-turbo-clean", "sdxl-turbo-opt", "ssd-1b-opt"]

    baseline = configs[0]
    assert baseline["system"] == "sd-turbo"
    assert baseline["candidates"] == 2
    flags = list(baseline["flags"])
    assert "--vectorizer" in flags
    assert flags[flags.index("--vectorizer") + 1] == "opencv"
    assert "--no-preprocess-aware-rerank" in flags

    later_optional_flags = {
        "--ocr-guard",
        "--metric-opt",
        "--metric-opt-raster-enhance",
        "--preprocess-aware-rerank",
        "--dual-vectorizer",
        "--hybrid-llm-svg",
    }
    assert later_optional_flags.isdisjoint(flags)

    text = _notebook_text()
    assert "sd-turbo-baseline" in text
    assert "Round 0 control" in text
    assert "--require-real-scores" in text
    assert 'WEIGHTS_DIR = Path("/tmp/weights")' in text
    assert "ensure_kaggle_paligemma" in text
    assert "competition submission: disabled" in text


def test_kaggle_full_eval_notebook_records_failed_configs_and_skips_submission():
    text = _notebook_text()
    assert "try:" in text
    assert "FAILED" in text
    assert "except Exception" in text
    assert "submission.csv" in text
    assert "competition submission: disabled" in text
    lowered = text.lower()
    assert "kaggle competitions submit" not in lowered
    assert "competitions.api" not in lowered
