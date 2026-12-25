import sys
from pathlib import Path

import pytest

from picgen.generate.diffusion import DiffusionBackend, ML_INSTALL_HINT
from picgen.generate.prompts import NEGATIVE_PROMPT, build_negative_prompt, build_prompt


def _ml_deps_available() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def test_prompt_builder_includes_description_and_vector_style():
    description = "a purple forest at dusk"
    prompt = build_prompt(description)
    lowered = prompt.lower()

    assert description in prompt
    assert "flat vector illustration" in lowered
    assert "solid fills" in lowered
    assert "hard edges" in lowered
    assert "no people" in lowered
    assert "no text" in lowered
    assert "no letters" in lowered
    assert "no watermark" in lowered
    assert "unmarked clean surfaces" not in lowered
    assert "accurate depiction of" not in lowered
    assert len(prompt.split()) <= 55

    negative = build_negative_prompt().lower()
    assert negative == NEGATIVE_PROMPT.lower()
    assert "text" in negative
    assert "watermark" in negative
    assert "photorealism" in negative or "photorealistic" in negative


def test_missing_weights_raises_filenotfounderror(tmp_path: Path):
    missing = tmp_path / "absent-weights"
    with pytest.raises(FileNotFoundError, match="sd-turbo") as exc_info:
        DiffusionBackend(weights_dir=missing)
    message = str(exc_info.value)
    assert str(missing / "sd-turbo") in message or "sd-turbo" in message
    assert "download" in message.lower()


def test_empty_weights_dir_raises_filenotfounderror(tmp_path: Path):
    tmp_path.mkdir(exist_ok=True)
    with pytest.raises(FileNotFoundError, match="weights not found"):
        DiffusionBackend(weights_dir=tmp_path)


def test_incomplete_snapshot_is_not_treated_as_ready(tmp_path: Path):
    model_dir = tmp_path / "sd-turbo"
    model_dir.mkdir(parents=True)
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="weights not found"):
        DiffusionBackend(weights_dir=tmp_path)


def _write_dummy_snapshot(root: Path) -> Path:
    model_dir = root / "sd-turbo"
    for relative in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "text_encoder/config.json",
        "unet/config.json",
        "vae/config.json",
        "text_encoder/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        path = model_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
    return model_dir


@pytest.mark.skipif(_ml_deps_available(), reason="torch and diffusers are installed")
def test_missing_torch_raises_runtimeerror(tmp_path: Path):
    _write_dummy_snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="requirements-ml.txt") as exc_info:
        DiffusionBackend(weights_dir=tmp_path)
    assert ML_INSTALL_HINT in str(exc_info.value)


def test_missing_ml_deps_raise_runtimeerror_when_imports_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_dummy_snapshot(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "diffusers", None)
    with pytest.raises(RuntimeError, match="requirements-ml.txt"):
        DiffusionBackend(weights_dir=tmp_path)


def test_inference_module_does_not_import_download_helper():
    source = Path(__file__).resolve().parents[1] / "src" / "picgen" / "generate" / "diffusion.py"
    text = source.read_text(encoding="utf-8")
    assert "download_weights" not in text
    assert "snapshot_download" not in text
    assert "huggingface_hub" not in text
    assert "local_files_only" in text
