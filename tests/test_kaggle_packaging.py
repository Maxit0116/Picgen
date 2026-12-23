from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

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
package_kaggle = _load_script("package_kaggle")
run_kaggle_eval = _load_script("run_kaggle_eval")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _touch(path: Path, content: bytes = b"{}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _write_sd_snapshot(root: Path, name: str, sdxl: bool = False, complete: bool = True) -> Path:
    model_dir = root / name
    files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "text_encoder/config.json",
        "text_encoder/model.fp16.safetensors",
        "unet/config.json",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.fp16.safetensors",
    ]
    if sdxl:
        files.extend(
            [
                "tokenizer_2/tokenizer_config.json",
                "tokenizer_2/vocab.json",
                "text_encoder_2/config.json",
                "text_encoder_2/model.fp16.safetensors",
            ]
        )
    class_name = "StableDiffusionXLPipeline" if sdxl else "StableDiffusionPipeline"
    for relative in files:
        path = model_dir / relative
        if relative == "model_index.json":
            _write_json(path, {"_class_name": class_name})
        else:
            _touch(path)
    if sdxl and not complete:
        missing = model_dir / "text_encoder_2" / "model.fp16.safetensors"
        if missing.exists():
            missing.unlink()
        tokenizer_2 = model_dir / "tokenizer_2"
        if tokenizer_2.exists():
            for child in tokenizer_2.iterdir():
                child.unlink()
            tokenizer_2.rmdir()
    return model_dir


def _write_clip(root: Path) -> Path:
    clip_dir = root / "clip-vit-large-patch14"
    _write_json(clip_dir / "config.json", {"model_type": "clip"})
    _touch(clip_dir / "model.safetensors", b"clip")
    _write_json(clip_dir / "preprocessor_config.json", {"size": 224})
    return clip_dir


def _write_aesthetic(root: Path, size: int = 1_000_001) -> Path:
    path = root / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"
    _touch(path, b"a" * size)
    return path


def _write_paligemma(root: Path, shards: int = 2, complete: bool = True) -> Path:
    model_dir = root / "paligemma2-10b-mix-448"
    _write_json(model_dir / "config.json", {"model_type": "paligemma"})
    names = [f"model-0000{index}-of-0000{shards}.safetensors" for index in range(1, shards + 1)]
    weight_map = {f"layer.{index}": names[index % shards] for index in range(shards)}
    _write_json(model_dir / "model.safetensors.index.json", {"weight_map": weight_map})
    write_names = names if complete else names[:1]
    for name in write_names:
        _touch(model_dir / name, b"shard")
    return model_dir


def test_download_weights_sdxl_patterns_include_second_encoder_and_tokenizer():
    for model in ("sdxl-turbo", "ssd-1b", "SSD-1B"):
        patterns = download_weights.allow_patterns_for_model(model)
        files = download_weights.inference_files_for_model(model)
        assert "tokenizer_2/*" in patterns
        assert "text_encoder_2/config.json" in patterns or "text_encoder_2/*.safetensors" in patterns
        assert any(item.startswith("text_encoder_2/") for item in patterns)
        assert any(path.startswith("tokenizer_2/") for path in files)
        assert any(path.startswith("text_encoder_2/") for path in files)
        for required in (
            "model_index.json",
            "scheduler/*",
            "unet/config.json",
            "vae/config.json",
            "text_encoder/config.json",
            "tokenizer/*",
        ):
            assert required in patterns

    sd_patterns = download_weights.allow_patterns_for_model("sd-turbo")
    assert "tokenizer_2/*" not in sd_patterns
    assert download_weights.is_sdxl_family("sdxl-turbo")
    assert download_weights.is_sdxl_family("ssd-1b")
    assert not download_weights.is_sdxl_family("sd-turbo")


def test_download_weights_sdxl_ready_requires_text_encoder_2(tmp_path: Path):
    complete = _write_sd_snapshot(tmp_path / "complete", "sdxl-turbo", sdxl=True, complete=True)
    incomplete = _write_sd_snapshot(tmp_path / "incomplete", "sdxl-turbo", sdxl=True, complete=False)
    assert download_weights._snapshot_ready(complete, model="sdxl-turbo")
    assert not download_weights._snapshot_ready(incomplete, model="sdxl-turbo")


def test_package_kaggle_builds_bundle_and_manifest(tmp_path: Path):
    output = tmp_path / "kaggle_bundle"
    weights = tmp_path / "empty-weights"
    weights.mkdir()
    package_kaggle.main(
        [
            "--output",
            str(output),
            "--weights-dir",
            str(weights),
            "--repo-root",
            str(ROOT),
        ]
    )
    manifest_path = output / "manifest.json"
    metadata_path = output / "dataset-metadata.json"
    assert manifest_path.is_file()
    assert metadata_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert manifest["name"] == "picgen-kaggle-bundle"
    assert manifest["layout"]["PICGEN_SRC"] == "src"
    assert (output / "src" / "picgen" / "model.py").is_file()
    assert (output / "scripts" / "package_kaggle.py").is_file()
    assert (output / "notebooks" / "submission.ipynb").is_file()
    assert (output / "pyproject.toml").is_file()
    assert (output / "data" / "official" / "train.csv").is_file()
    assert metadata["id"].endswith("/picgen-offline-bundle")
    report = json.loads((output / "readiness_report.json").read_text(encoding="utf-8"))
    assert report["notebook"]["ok"] is True
    assert report["network_findings"] == []
    assert "sdxl-turbo" in report["weights"]["missing_assets"]


def test_package_kaggle_detects_complete_vs_incomplete_weights(tmp_path: Path):
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    _write_sd_snapshot(incomplete, "sd-turbo", sdxl=False)
    _write_sd_snapshot(incomplete, "sdxl-turbo", sdxl=True, complete=False)
    _write_clip(incomplete)
    incomplete_report = package_kaggle.inspect_weights(incomplete)
    assert incomplete_report["diffusion"]["sd-turbo"]["complete"] is True
    assert incomplete_report["diffusion"]["sdxl-turbo"]["complete"] is False
    assert any("text_encoder_2" in item or "tokenizer_2" in item for item in incomplete_report["diffusion"]["sdxl-turbo"]["missing"])
    assert incomplete_report["clip"]["complete"] is True
    assert incomplete_report["aesthetic"]["complete"] is False
    assert incomplete_report["paligemma"]["complete"] is False

    complete = tmp_path / "complete"
    complete.mkdir()
    _write_sd_snapshot(complete, "sd-turbo", sdxl=False)
    _write_sd_snapshot(complete, "sdxl-turbo", sdxl=True, complete=True)
    _write_sd_snapshot(complete, "SSD-1B", sdxl=True, complete=True)
    _write_clip(complete)
    _write_aesthetic(complete)
    _write_paligemma(complete, shards=2, complete=True)
    complete_report = package_kaggle.inspect_weights(complete)
    assert complete_report["diffusion"]["sdxl-turbo"]["complete"] is True
    assert complete_report["diffusion"]["SSD-1B"]["complete"] is True
    assert complete_report["paligemma"]["complete"] is True
    assert complete_report["paligemma"]["shard_count"] == 2
    assert complete_report["missing_assets"] == []

    broken_paligemma = tmp_path / "broken-paligemma"
    broken_paligemma.mkdir()
    _write_paligemma(broken_paligemma, shards=2, complete=False)
    broken = package_kaggle.inspect_paligemma(broken_paligemma)
    assert broken["complete"] is False
    assert broken["missing"]


def test_run_kaggle_eval_cli_parsing():
    args = run_kaggle_eval.parse_args(
        [
            "--datasets",
            "official,val",
            "--systems",
            "default_svg,template,sdxl-turbo",
            "--vectorizer",
            "vtracer",
            "--candidates",
            "3",
            "--ocr-guard",
            "--metric-opt",
            "--preprocess",
            "--limit",
            "2",
            "--dry-run",
            "--smoke",
        ]
    )
    assert args.datasets == "official,val"
    assert args.systems == "default_svg,template,sdxl-turbo"
    assert args.vectorizer == "vtracer"
    assert args.candidates == 3
    assert args.ocr_guard is True
    assert args.metric_opt is True
    assert args.preprocess is True
    assert args.limit == 2
    assert args.dry_run is True
    assert args.smoke is True

    with pytest.raises(SystemExit):
        run_kaggle_eval.parse_args(["--vectorizer", "diffvg"])


def test_run_kaggle_eval_dry_and_smoke_on_tiny_dataset(tmp_path: Path):
    descriptions = tmp_path / "descriptions.csv"
    questions = tmp_path / "questions.csv"
    descriptions.write_text(
        "id,description,category\n"
        "tiny001,a purple forest at dusk,landscapes\n"
        "tiny002,flat geometric triangles in cobalt and gold,abstract\n",
        encoding="utf-8",
    )
    questions.write_text(
        "id,question,choices,answer\n"
        'tiny001,Is the forest purple?,"[""yes"", ""no""]",yes\n'
        'tiny002,Are the shapes triangles?,"[""yes"", ""no""]",yes\n',
        encoding="utf-8",
    )
    weights = tmp_path / "isolated-weights"
    weights.mkdir()
    dry_out = tmp_path / "dry"
    smoke_out = tmp_path / "smoke"

    dry = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_kaggle_eval.py"),
            "--dry-run",
            "--descriptions",
            str(descriptions),
            "--questions",
            str(questions),
            "--weights-dir",
            str(weights),
            "--output",
            str(dry_out),
            "--systems",
            "default_svg,template,sd-turbo",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert "CUDA:" in dry.stdout
    dry_report = json.loads((dry_out / "kaggle_eval_report.json").read_text(encoding="utf-8"))
    assert dry_report["dry_run"] is True
    assert "sd-turbo" in dry_report["skipped_systems"]
    assert (dry_out / "kaggle_eval_report.md").is_file()

    smoke = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_kaggle_eval.py"),
            "--smoke",
            "--descriptions",
            str(descriptions),
            "--questions",
            str(questions),
            "--weights-dir",
            str(weights),
            "--output",
            str(smoke_out),
            "--timeout",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    report = json.loads((smoke_out / "kaggle_eval_report.json").read_text(encoding="utf-8"))
    markdown = (smoke_out / "kaggle_eval_report.md").read_text(encoding="utf-8")
    assert report["smoke"] is True
    assert report["limit"] == 1
    assert report["systems"] == ["default_svg", "template"]
    assert "default_svg" in markdown
    assert "template" in markdown
    assert "score_sources" in report
    assert "Kaggle full evaluation" in smoke.stdout
    custom = report["datasets"]["custom"]
    assert custom["count"] == 1
    assert set(custom["systems"]) == {"default_svg", "template"}
    sources = report["score_sources"]
    assert sources["vqa"]
    assert sources["ocr"]
    assert sources["aesthetic"]


def _assert_notebook(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert isinstance(payload["cells"], list) and payload["cells"]
    for cell in payload["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert "source" in cell
    return payload


def test_kaggle_notebooks_are_valid_ipynb():
    eval_nb = _assert_notebook(ROOT / "notebooks" / "kaggle_full_eval.ipynb")
    submission_nb = _assert_notebook(ROOT / "notebooks" / "submission.ipynb")
    eval_text = package_kaggle.notebook_source_text(eval_nb)
    submission_text = package_kaggle.notebook_source_text(submission_nb)
    assert "PICGEN_OFFLINE" in eval_text
    assert "PICGEN_WEIGHTS" in eval_text
    assert "run_kaggle_eval.py" in eval_text
    assert "--require-real-scores" in eval_text
    assert "CUDA" in eval_text
    assert "--no-index" in submission_text
    assert "PICGEN_SRC" in submission_text
    assert "PICGEN_WEIGHTS" in submission_text
    notebook_check = package_kaggle.check_submission_notebook(ROOT / "notebooks" / "submission.ipynb")
    assert notebook_check["ok"] is True
