"""Keep unit tests from auto-loading multi-GB local eval / diffusion weights."""

from __future__ import annotations

import pytest


def _clear_eval_model_caches() -> None:
    from picgen.eval import aesthetic, ocr, vqa

    aesthetic._MODEL_CACHE.clear()
    aesthetic._MISSING_CACHE.clear()
    aesthetic._TEXT_FEATURE_CACHE.clear()
    ocr._OCR_CACHE.clear()
    vqa._VQA_CACHE.clear()


@pytest.fixture(autouse=True)
def isolate_unit_test_weights(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Point default weight lookup at an empty directory unless a test opts in.

    Machines with a full ``weights/`` tree (CLIP, sd-turbo, PaliGemma 2 10B)
    should still run the unit suite in seconds. Tests that need a specific
    snapshot pass ``weights_dir=...`` explicitly.
    """
    empty_weights = tmp_path_factory.mktemp("picgen-empty-weights")
    monkeypatch.setenv("PICGEN_WEIGHTS", str(empty_weights))
    monkeypatch.delenv("PICGEN_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("PICGEN_DISABLE_PALIGEMMA", raising=False)
    monkeypatch.delenv("PICGEN_DISABLE_VQA_MODEL", raising=False)
    _clear_eval_model_caches()
    yield empty_weights
    _clear_eval_model_caches()
