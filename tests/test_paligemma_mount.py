from __future__ import annotations

from pathlib import Path

import pytest

from picgen.eval.ocr import find_paligemma_dir
from picgen.eval.paligemma_mount import (
    discover_mounted_paligemma,
    discover_paligemma_under,
    ensure_kaggle_paligemma,
    link_paligemma_into_weights,
    list_input_directories,
)


def _write_snapshot(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type": "paligemma"}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"fake-paligemma")
    return path


def test_discovers_nested_kaggle_models_layout(tmp_path: Path):
    kaggle_input = tmp_path / "kaggle" / "input"
    snapshot = _write_snapshot(
        kaggle_input
        / "models"
        / "google"
        / "paligemma-2"
        / "transformers"
        / "paligemma2-10b-mix-448"
        / "1"
    )
    (kaggle_input / "picgen-src").mkdir(parents=True)

    found = discover_mounted_paligemma(kaggle_input=kaggle_input)
    assert found == snapshot.resolve()
    assert discover_paligemma_under(kaggle_input) == snapshot.resolve()
    assert find_paligemma_dir(kaggle_input) == snapshot.resolve()


def test_discovers_older_flat_kaggle_layout(tmp_path: Path):
    kaggle_input = tmp_path / "kaggle" / "input"
    snapshot = _write_snapshot(
        kaggle_input / "paligemma-2" / "transformers" / "paligemma2-10b-mix-448" / "1"
    )

    found = discover_mounted_paligemma(kaggle_input=kaggle_input)
    assert found == snapshot.resolve()


def test_rglob_finds_unexpected_nested_mount(tmp_path: Path):
    kaggle_input = tmp_path / "kaggle" / "input"
    snapshot = _write_snapshot(
        kaggle_input / "models" / "google" / "paligemma-2" / "tf" / "custom-mix-448" / "3"
    )

    found = discover_paligemma_under(kaggle_input)
    assert found == snapshot.resolve()


def test_ensure_symlinks_models_layout_into_weights_root(tmp_path: Path):
    kaggle_input = tmp_path / "kaggle" / "input"
    snapshot = _write_snapshot(
        kaggle_input
        / "models"
        / "google"
        / "paligemma-2"
        / "transformers"
        / "paligemma2-10b-mix-448"
        / "1"
    )
    weights_dir = tmp_path / "tmp" / "weights"
    weights_dir.mkdir(parents=True)

    linked = ensure_kaggle_paligemma(weights_dir, kaggle_input=kaggle_input)
    assert linked == weights_dir / "paligemma2-10b-mix-448"
    assert linked.is_symlink()
    assert linked.resolve() == snapshot.resolve()
    assert find_paligemma_dir(weights_dir) == linked


def test_ensure_fails_fast_and_lists_kaggle_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    kaggle_input = tmp_path / "kaggle" / "input"
    (kaggle_input / "picgen-src" / "src").mkdir(parents=True)
    (kaggle_input / "models" / "google" / "other-model").mkdir(parents=True)
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()

    with pytest.raises(SystemExit, match="aborting before generation"):
        ensure_kaggle_paligemma(weights_dir, kaggle_input=kaggle_input)

    captured = capsys.readouterr().out
    assert "official paligemma2-10b-mix-448/1 present: False" in captured
    assert "Directories under" in captured
    assert str(kaggle_input / "picgen-src") in captured
    assert str(kaggle_input / "models" / "google" / "other-model") in captured
    assert not (weights_dir / "paligemma2-10b-mix-448").exists()


def test_link_leaves_existing_complete_directory(tmp_path: Path):
    snapshot = _write_snapshot(tmp_path / "mounted")
    weights_dir = tmp_path / "weights"
    existing = _write_snapshot(weights_dir / "paligemma2-10b-mix-448")

    linked = link_paligemma_into_weights(snapshot, weights_dir)
    assert linked == existing
    assert not linked.is_symlink()
    assert (linked / "config.json").is_file()


def test_list_input_directories_reports_nested_mounts(tmp_path: Path):
    root = tmp_path / "input"
    nested = root / "models" / "google" / "paligemma-2"
    nested.mkdir(parents=True)
    listed = list_input_directories(root)
    assert str(root / "models") in listed
    assert str(nested) in listed
