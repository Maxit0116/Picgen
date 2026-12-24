from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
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


download_weights = _load_script("download_weights")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)


def _write_complete_snapshot(root: Path, model: str, sdxl: bool) -> Path:
    dest = root / ("SSD-1B" if model == "ssd-1b" else model)
    expected = download_weights.EXPECTED_COMPONENT_SIZES[model]
    class_name = "StableDiffusionXLPipeline" if sdxl else "StableDiffusionPipeline"
    _write_json(dest / "model_index.json", {"_class_name": class_name})
    _write_json(dest / "scheduler" / "scheduler_config.json", {"_class_name": "EulerDiscreteScheduler"})
    (dest / "text_encoder").mkdir(parents=True, exist_ok=True)
    _write_json(dest / "text_encoder" / "config.json", {"architectures": ["CLIPTextModel"]})
    _sparse(dest / "unet" / "diffusion_pytorch_model.fp16.safetensors", expected["unet/diffusion_pytorch_model.fp16.safetensors"])
    _write_json(dest / "vae" / "config.json", {"_class_name": "AutoencoderKL"})
    _sparse(dest / "vae" / "diffusion_pytorch_model.fp16.safetensors", expected["vae/diffusion_pytorch_model.fp16.safetensors"])
    if sdxl:
        _write_json(dest / "text_encoder_2" / "config.json", {"architectures": ["CLIPTextModelWithProjection"]})
        _sparse(
            dest / "text_encoder_2" / "model.fp16.safetensors",
            expected["text_encoder_2/model.fp16.safetensors"],
        )
    return dest


def test_verify_diffusion_snapshot_accepts_complete_ssd1b(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "ssd-1b", sdxl=True)
    assert download_weights.verify_diffusion_snapshot(dest, model="ssd-1b") == []
    assert download_weights.diffusion_snapshot_ok(dest, model="SSD-1B")


def test_verify_diffusion_snapshot_rejects_missing_vae_and_truncated_unet(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "ssd-1b", sdxl=True)
    vae_dir = dest / "vae"
    for child in vae_dir.iterdir():
        child.unlink()
    vae_dir.rmdir()
    unet = dest / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    # Round 1 Kaggle crash: SSD-1B unet truncated to ~2.12 GB vs 2.66 GB expected.
    _sparse(unet, 2_120_000_000)
    problems = download_weights.verify_diffusion_snapshot(dest, model="ssd-1b")
    joined = "\n".join(problems)
    assert "missing vae/" in joined
    assert "expected 2662790608" in joined
    assert not download_weights.diffusion_snapshot_ok(dest, model="ssd-1b")


def test_purge_truncated_weight_files_deletes_partial_unet(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "ssd-1b", sdxl=True)
    unet = dest / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    _sparse(unet, 2_120_000_000)
    removed = download_weights.purge_truncated_weight_files(dest, model="ssd-1b")
    assert unet in removed
    assert not unet.exists()
    problems = download_weights.verify_diffusion_snapshot(dest, model="ssd-1b")
    assert any("missing unet" in item for item in problems)


def test_verify_requires_sdxl_text_encoder_2(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "sdxl-turbo", sdxl=True)
    encoder = dest / "text_encoder_2"
    for child in encoder.iterdir():
        child.unlink()
    encoder.rmdir()
    problems = download_weights.verify_diffusion_snapshot(dest, model="sdxl-turbo")
    assert any("text_encoder_2" in item for item in problems)


def test_verify_sd_turbo_does_not_require_text_encoder_2(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "sd-turbo", sdxl=False)
    assert download_weights.verify_diffusion_snapshot(dest, model="sd-turbo") == []


def test_verify_only_cli_exits_nonzero_for_incomplete_snapshot(tmp_path: Path):
    dest = tmp_path / "SSD-1B"
    dest.mkdir()
    _write_json(dest / "model_index.json", {"_class_name": "StableDiffusionXLPipeline"})
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "download_weights.py"),
            "--verify-only",
            "--purge-truncated",
            "--model",
            "ssd-1b",
            "--output",
            str(dest),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert completed.returncode != 0
    assert "Integrity verification failed" in (completed.stderr + completed.stdout)


def test_verify_only_cli_accepts_complete_snapshot(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "sd-turbo", sdxl=False)
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "download_weights.py"),
            "--verify-only",
            "--model",
            "sd-turbo",
            "--output",
            str(dest),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "Integrity verification passed" in completed.stdout


def test_unet_must_exceed_100mb(tmp_path: Path):
    dest = _write_complete_snapshot(tmp_path, "sd-turbo", sdxl=False)
    unet = dest / "unet" / "diffusion_pytorch_model.fp16.safetensors"
    _sparse(unet, download_weights.UNET_MIN_BYTES)
    problems = download_weights.verify_diffusion_snapshot(dest, model="sd-turbo")
    assert problems
