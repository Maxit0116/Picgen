"""Weight-root discovery for shared CLIP / PaliGemma snapshots."""

from __future__ import annotations

from pathlib import Path

from picgen.eval.aesthetic import find_clip_dir
from picgen.eval.ocr import find_paligemma_dir
from picgen.runtime.offline import candidate_weight_roots, looks_like_model_snapshot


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
    return model_dir


def test_looks_like_model_snapshot_detects_sd_turbo_folder(tmp_path: Path):
    snapshot = tmp_path / "weights" / "sd-turbo"
    snapshot.mkdir(parents=True)
    assert looks_like_model_snapshot(snapshot)
    assert not looks_like_model_snapshot(tmp_path / "weights")


def test_explicit_snapshot_root_finds_sibling_clip_and_env_paligemma(
    tmp_path: Path, monkeypatch
):
    weights = tmp_path / "fakew"
    snapshot = weights / "sd-turbo"
    snapshot.mkdir(parents=True)
    clip_dir = _write_fake_clip(weights)
    paligemma_home = tmp_path / "paligemma-home"
    paligemma_home.mkdir()
    paligemma_dir = _write_fake_paligemma(paligemma_home)

    monkeypatch.setenv("PICGEN_WEIGHTS", str(paligemma_home))
    monkeypatch.delenv("PICGEN_WEIGHTS_DIR", raising=False)

    roots = [path.resolve() for path in candidate_weight_roots(snapshot)]
    assert snapshot.resolve() == roots[0]
    assert weights.resolve() in roots
    assert paligemma_home.resolve() in roots
    assert Path("/tmp/weights").resolve() in roots

    assert find_clip_dir(snapshot) == clip_dir.resolve()
    assert find_paligemma_dir(snapshot) == paligemma_dir.resolve()


def test_explicit_snapshot_root_finds_kaggle_mounted_paligemma(
    tmp_path: Path, monkeypatch
):
    snapshot = tmp_path / "weights" / "sd-turbo"
    snapshot.mkdir(parents=True)
    kaggle_root = tmp_path / "kaggle" / "input" / "models"
    mount = (
        kaggle_root
        / "google"
        / "paligemma-2"
        / "transformers"
        / "paligemma2-10b-mix-448"
        / "1"
    )
    mount.mkdir(parents=True)
    (mount / "config.json").write_text('{"model_type": "paligemma"}', encoding="utf-8")
    (mount / "model.safetensors").write_bytes(b"fake-kaggle-paligemma")

    monkeypatch.delenv("PICGEN_WEIGHTS", raising=False)
    monkeypatch.delenv("PICGEN_WEIGHTS_DIR", raising=False)
    monkeypatch.setattr(
        "picgen.runtime.offline.KAGGLE_WEIGHT_ROOTS",
        (kaggle_root, mount),
    )

    roots = [path.resolve() for path in candidate_weight_roots(snapshot)]
    assert mount.resolve() in roots
    assert find_paligemma_dir(snapshot) == mount.resolve()


def test_explicit_shared_root_does_not_require_parent_snapshot_search(tmp_path: Path):
    weights = tmp_path / "weights"
    weights.mkdir()
    roots = candidate_weight_roots(weights)
    assert roots[0] == weights.resolve()
