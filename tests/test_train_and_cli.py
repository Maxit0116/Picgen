from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from picgen.cli import main_eval, main_infer
from picgen.svg.fallback import DEFAULT_SVG

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_train_pairs = _load_script("build_train_pairs")
train_script = _load_script("train")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _copy_leak_refs(tmp_path: Path) -> tuple[Path, Path]:
    val_csv = tmp_path / "val.csv"
    official_csv = tmp_path / "official.csv"
    val_csv.write_text((ROOT / "data" / "val" / "descriptions.csv").read_text(encoding="utf-8"), encoding="utf-8")
    official_csv.write_text(
        (ROOT / "data" / "official" / "train.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return val_csv, official_csv


def _tiny_train_csv(path: Path, descriptions: list[str] | None = None) -> Path:
    rows = []
    source = descriptions or [
        "a quiet harbor of small boats under a pink dawn sky",
        "an old stone bridge crossing a narrow mountain stream",
        "spiraling cobalt ribbons layered on a pale gray ground",
    ]
    for index, description in enumerate(source, start=1):
        rows.append(
            {
                "id": f"train{index:04d}",
                "description": description,
                "category": "landscapes",
                "split": "train",
            }
        )
    _write_csv(path, ["id", "description", "category", "split"], rows)
    return path


def test_build_train_pairs_writes_manifest_and_pairs(tmp_path: Path):
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    descriptions = _tiny_train_csv(tmp_path / "descriptions.csv")
    output_dir = tmp_path / "pairs"
    exit_code = build_train_pairs.main(
        [
            "--descriptions",
            str(descriptions),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--output",
            str(output_dir),
            "--backend",
            "template",
            "--pair-type",
            "both",
        ]
    )
    assert exit_code == 0
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["accepted_pairs"] == 3
    assert manifest["counts"]["svg_pairs"] == 3
    assert manifest["counts"]["image_pairs"] == 3
    assert manifest["leakage_check"]["status"] == "passed"
    assert manifest["filter_rules"]
    assert manifest["licenses"]
    assert any(item["license"] for item in manifest["licenses"])
    assert (output_dir / "pairs.jsonl").exists()
    assert (output_dir / "pairs.csv").exists()
    assert (output_dir / "svg" / "train0001.svg").exists()
    assert (output_dir / "images" / "train0001.png").exists()
    first = json.loads((output_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["description"]
    assert first["svg_path"]
    assert first["license"]


def test_build_train_pairs_rejects_validation_leakage(tmp_path: Path):
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    leaked = "a misty granite canyon with a thin waterfall and wet moss"
    descriptions = _tiny_train_csv(tmp_path / "descriptions.csv", [leaked])
    output_dir = tmp_path / "pairs"
    exit_code = build_train_pairs.main(
        [
            "--descriptions",
            str(descriptions),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--output",
            str(output_dir),
        ]
    )
    assert exit_code == 2
    assert not (output_dir / "manifest.json").exists()


def test_build_train_pairs_rejects_official_leakage(tmp_path: Path):
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    descriptions = _tiny_train_csv(tmp_path / "descriptions.csv", ["a purple forest at dusk"])
    exit_code = build_train_pairs.main(
        [
            "--descriptions",
            str(descriptions),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--output",
            str(tmp_path / "pairs"),
        ]
    )
    assert exit_code == 2


def test_build_train_pairs_imports_existing_svg(tmp_path: Path):
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    descriptions = _tiny_train_csv(
        tmp_path / "descriptions.csv",
        ["a quiet harbor of small boats under a pink dawn sky"],
    )
    import_dir = tmp_path / "import"
    import_dir.mkdir()
    (import_dir / "train0001.svg").write_text(DEFAULT_SVG, encoding="utf-8")
    output_dir = tmp_path / "pairs"
    exit_code = build_train_pairs.main(
        [
            "--descriptions",
            str(descriptions),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--output",
            str(output_dir),
            "--import-pairs",
            str(import_dir),
            "--import-license",
            "CC0-1.0",
            "--pair-type",
            "svg",
        ]
    )
    assert exit_code == 0
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_mode"] == "import"
    assert any(item.get("license") == "CC0-1.0" for item in manifest["licenses"])
    saved = (output_dir / "svg" / "train0001.svg").read_text(encoding="utf-8")
    assert "<svg" in saved


def _build_pairs_for_train(tmp_path: Path) -> Path:
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    descriptions = _tiny_train_csv(tmp_path / "descriptions.csv")
    output_dir = tmp_path / "pairs"
    assert (
        build_train_pairs.main(
            [
                "--descriptions",
                str(descriptions),
                "--val-descriptions",
                str(val_csv),
                "--official-train",
                str(official_csv),
                "--output",
                str(output_dir),
                "--pair-type",
                "both",
            ]
        )
        == 0
    )
    return output_dir


def test_train_dry_run_writes_checkpoint_metadata(tmp_path: Path):
    pairs_dir = _build_pairs_for_train(tmp_path)
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    output_dir = tmp_path / "trained"
    exit_code = train_script.main(
        [
            "--pairs",
            str(pairs_dir),
            "--mode",
            "svg-sft",
            "--output",
            str(output_dir),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--max-steps",
            "2",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    state = json.loads((output_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["dry_run"] is True
    assert state["step"] == 2
    assert state["mode"] == "svg-sft"
    assert (output_dir / "checkpoint-last" / "trainer_state.json").exists()
    config = json.loads((output_dir / "train_config.json").read_text(encoding="utf-8"))
    assert config["dry_run"] is True
    assert config["n_pairs"] == 3


def test_train_resume_continues_from_checkpoint(tmp_path: Path):
    pairs_dir = _build_pairs_for_train(tmp_path)
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    output_dir = tmp_path / "trained"
    common = [
        "--pairs",
        str(pairs_dir),
        "--mode",
        "diffusion-lora",
        "--output",
        str(output_dir),
        "--val-descriptions",
        str(val_csv),
        "--official-train",
        str(official_csv),
        "--dry-run",
    ]
    assert train_script.main(common + ["--max-steps", "2"]) == 0
    first = json.loads((output_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert first["step"] == 2
    assert train_script.main(common + ["--max-steps", "5", "--resume"]) == 0
    resumed = json.loads((output_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert resumed["resumed_from_step"] == 2
    assert resumed["step"] == 5
    assert resumed["status"] == "completed"


def test_train_dry_run_rejects_leaked_pairs(tmp_path: Path):
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        json.dumps(
            {
                "id": "leak1",
                "description": "a purple forest at dusk",
                "svg": DEFAULT_SVG,
                "svg_path": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    exit_code = train_script.main(
        [
            "--pairs",
            str(pairs_path),
            "--output",
            str(tmp_path / "trained"),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--dry-run",
        ]
    )
    assert exit_code == 2


def test_train_without_ml_deps_prints_install_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pairs_dir = _build_pairs_for_train(tmp_path)
    val_csv, official_csv = _copy_leak_refs(tmp_path)
    monkeypatch.setattr(train_script, "missing_ml_packages", lambda mode: ["torch", "transformers"])
    exit_code = train_script.main(
        [
            "--pairs",
            str(pairs_dir),
            "--mode",
            "svg-sft",
            "--output",
            str(tmp_path / "trained"),
            "--val-descriptions",
            str(val_csv),
            "--official-train",
            str(official_csv),
            "--max-steps",
            "1",
        ]
    )
    assert exit_code == 3


def test_cli_source_does_not_depend_on_scripts_layout():
    source = (ROOT / "src" / "picgen" / "cli.py").read_text(encoding="utf-8")
    assert "parents[2]" not in source
    assert "scripts" not in source
    assert "runpy" not in source


def test_cli_help_from_other_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as infer_exc:
        main_infer(["--help"])
    assert infer_exc.value.code == 0
    infer_help = capsys.readouterr().out
    assert "--prompt" in infer_help
    assert "--backend" in infer_help

    with pytest.raises(SystemExit) as eval_exc:
        main_eval(["--help"])
    assert eval_exc.value.code == 0
    eval_help = capsys.readouterr().out
    assert "--results" in eval_help
    assert "--descriptions" in eval_help


def test_cli_infer_and_eval_run_from_other_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work = tmp_path / "elsewhere"
    work.mkdir()
    monkeypatch.chdir(work)
    infer_out = work / "infer"
    main_infer(
        [
            "--prompt",
            "a purple forest at dusk",
            "--output",
            str(infer_out),
            "--backend",
            "template",
            "--timeout",
            "10",
        ]
    )
    assert (infer_out / "prompt.svg").exists()
    descriptions = work / "descriptions.csv"
    _write_csv(
        descriptions,
        ["id", "description", "category"],
        [{"id": "prompt", "description": "a purple forest at dusk", "category": "landscapes"}],
    )
    eval_out = work / "eval"
    main_eval(
        [
            "--results",
            str(infer_out),
            "--descriptions",
            str(descriptions),
            "--output",
            str(eval_out),
        ]
    )
    metrics = json.loads((eval_out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["count"] == 1
    assert metrics["fail_count"] == 0


def test_installed_cli_layout_works_outside_repo(tmp_path: Path):
    """Simulate pip install . layout: package lives outside the source tree."""
    site_dir = tmp_path / "site"
    shutil.copytree(ROOT / "src" / "picgen", site_dir / "picgen")
    work = tmp_path / "cwd"
    work.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_dir)
    env["PICGEN_OFFLINE"] = "1"

    help_infer = subprocess.run(
        [sys.executable, "-c", "from picgen.cli import main_infer; main_infer(['--help'])"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    help_eval = subprocess.run(
        [sys.executable, "-c", "from picgen.cli import main_eval; main_eval(['--help'])"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_infer.returncode == 0, help_infer.stderr
    assert help_eval.returncode == 0, help_eval.stderr
    assert "--prompt" in help_infer.stdout
    assert "--results" in help_eval.stdout

    infer_out = work / "out"
    run_infer = subprocess.run(
        [
            sys.executable,
            "-c",
            "from picgen.cli import main_infer; import sys; main_infer(sys.argv[1:])",
            "--prompt",
            "a snowy plain",
            "--output",
            str(infer_out),
            "--backend",
            "template",
            "--timeout",
            "10",
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_infer.returncode == 0, run_infer.stderr
    assert (infer_out / "prompt.svg").exists()

    cli_file = site_dir / "picgen" / "cli.py"
    assert "parents[2]" not in cli_file.read_text(encoding="utf-8")
    assert not (site_dir / "scripts").exists()
