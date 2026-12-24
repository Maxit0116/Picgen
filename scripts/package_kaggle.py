#!/usr/bin/env python3
"""Package an offline Kaggle submission bundle and run pre-flight checks.

Copies source, scripts, the submission notebook, pyproject.toml, and official
data into a clean output directory, writes ``manifest.json`` plus a
``dataset-metadata.json`` template, and reports whether local weights are
complete enough for offline diffusion + real PaliGemma / CLIP scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BUNDLE_ENTRIES = (
    "src",
    "scripts",
    "notebooks/submission.ipynb",
    "pyproject.toml",
    "data/official",
    "data/val/kaggle_holdout/train.csv",
    "data/val/kaggle_holdout/questions.csv",
)

IGNORE_DIR_NAMES = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
}
IGNORE_FILE_SUFFIXES = {".pyc", ".pyo", ".so"}

NETWORK_PATTERNS = (
    re.compile(r"\bsnapshot_download\b"),
    re.compile(r"\bhf_hub_download\b"),
    re.compile(r"\bhuggingface_hub\b"),
    re.compile(r"\bmodelscope\b", re.IGNORECASE),
    re.compile(r"\burllib\.request\b"),
    re.compile(r"\brequests\.(get|post|request)\b"),
    re.compile(r"\bhttpx\b"),
    re.compile(r"\bwget\b"),
)

SD_REQUIRED_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "text_encoder/config.json",
    "unet/config.json",
    "vae/config.json",
)
SDXL_REQUIRED_FILES = SD_REQUIRED_FILES + (
    "tokenizer_2/tokenizer_config.json",
    "text_encoder_2/config.json",
)
WEIGHT_COMPONENTS = {
    "text_encoder": ("model.fp16.safetensors", "model.safetensors"),
    "text_encoder_2": ("model.fp16.safetensors", "model.safetensors"),
    "unet": ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"),
    "vae": ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"),
}

DIFFUSION_LAYOUTS = {
    "sd-turbo": {"aliases": ("sd-turbo", "sd_turbo"), "family": "sd"},
    "sdxl-turbo": {"aliases": ("sdxl-turbo", "sdxl_turbo"), "family": "sdxl"},
    "SSD-1B": {"aliases": ("SSD-1B", "ssd-1b", "ssd_1b"), "family": "sdxl"},
}

CLIP_DIR_NAMES = (
    "clip-vit-large-patch14",
    "clip",
    "openai-clip-vit-large-patch14",
)
PALIGEMMA_DIR_NAMES = (
    "paligemma2-10b-mix-448",
    "paligemma-2-10b-mix-448",
    "paligemma2",
    "paligemma",
)
AESTHETIC_NAMES = (
    "sac+logos+ava1-l14-linearMSE.pth",
    "aesthetic.pth",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an offline Kaggle bundle and write a readiness report."
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "outputs" / "kaggle_bundle"),
        help="Bundle output directory (default: outputs/kaggle_bundle)",
    )
    parser.add_argument(
        "--weights-dir",
        default=None,
        help="Local weights root to inspect (default: PICGEN_WEIGHTS or <repo>/weights)",
    )
    parser.add_argument(
        "--repo-root",
        default=str(ROOT),
        help="Repository root that contains src/, scripts/, and notebooks/",
    )
    parser.add_argument(
        "--strict-weights",
        action="store_true",
        help="Exit non-zero when required local weights are incomplete",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run checks against an existing bundle directory without copying",
    )
    parser.add_argument(
        "--include-weights",
        action="store_true",
        help="Copy local weights into the bundle. Off by default so the code bundle stays lightweight.",
    )
    return parser.parse_args(argv)


def _ignore_copy(directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        path = Path(directory) / name
        if name in IGNORE_DIR_NAMES or name.startswith("."):
            ignored.add(name)
            continue
        if path.is_file() and path.suffix in IGNORE_FILE_SUFFIXES:
            ignored.add(name)
    return ignored


def copy_entry(repo_root: Path, relative: str, destination_root: Path) -> list[str]:
    source = repo_root / relative
    target = destination_root / relative
    copied: list[str] = []
    if not source.exists():
        raise FileNotFoundError(f"Bundle source is missing: {source}")
    if source.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target, ignore=_ignore_copy)
        for path in sorted(target.rglob("*")):
            if path.is_file():
                copied.append(str(path.relative_to(destination_root)))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(relative)
    return copied


def write_manifest(bundle_dir: Path, files: list[str], repo_root: Path) -> Path:
    payload = {
        "name": "picgen-kaggle-bundle",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_root": str(repo_root),
        "layout": {
            "PICGEN_SRC": "src",
            "PICGEN_WEIGHTS": "weights (separate Kaggle Dataset)",
            "submission_notebook": "notebooks/submission.ipynb",
            "eval_notebook": "notebooks/kaggle_full_eval.ipynb",
            "official_data": "data/official",
            "holdout_data": "data/val/kaggle_holdout",
            "scripts": "scripts",
        },
        "offline": {
            "PICGEN_OFFLINE": "1",
            "pip": "pip install --no-index --find-links <wheelhouse>",
        },
        "files": files,
        "file_count": len(files),
    }
    path = bundle_dir / "manifest.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_dataset_metadata(bundle_dir: Path) -> Path:
    payload = {
        "title": "picgen-offline-bundle",
        "id": "YOUR_KAGGLE_USERNAME/picgen-offline-bundle",
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": ["picgen", "svg", "offline", "kaggle"],
        "subtitle": "Offline Picgen source bundle for Drawing with LLMs",
        "description": (
            "Mount this dataset so PICGEN_SRC=/kaggle/input/picgen-offline-bundle/src. "
            "Attach a separate weights dataset and set PICGEN_WEIGHTS. "
            "Scoring must run with internet disabled."
        ),
    }
    path = bundle_dir / "dataset-metadata.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def scan_runtime_network_downloads(src_root: Path) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    package_root = src_root / "picgen" if (src_root / "picgen").is_dir() else src_root
    if not package_root.exists():
        return [{"path": str(package_root), "pattern": "missing", "line": "src/picgen is missing"}]
    for path in sorted(package_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pattern in NETWORK_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "path": str(path),
                            "pattern": pattern.pattern,
                            "line": stripped,
                            "line_number": str(line_number),
                        }
                    )
        if "from_pretrained(" in text and "local_files_only" not in text:
            findings.append(
                {
                    "path": str(path),
                    "pattern": "from_pretrained_without_local_files_only",
                    "line": "from_pretrained(...) without local_files_only",
                    "line_number": "0",
                }
            )
    return findings


def notebook_source_text(notebook: dict[str, Any]) -> str:
    chunks: list[str] = []
    for cell in notebook.get("cells") or []:
        source = cell.get("source") or ""
        if isinstance(source, list):
            chunks.append("".join(source))
        else:
            chunks.append(str(source))
    return "\n".join(chunks)


def check_submission_notebook(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "valid_json": False,
        "has_no_index": False,
        "mentions_picgen_src": False,
        "mentions_picgen_weights": False,
        "ok": False,
        "error": None,
    }
    if not path.is_file():
        result["error"] = "submission notebook is missing"
        return result
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        result["error"] = f"invalid JSON: {exc}"
        return result
    result["valid_json"] = isinstance(payload, dict) and isinstance(payload.get("cells"), list)
    if not result["valid_json"]:
        result["error"] = "notebook JSON is missing a cells list"
        return result
    text = notebook_source_text(payload)
    result["has_no_index"] = "pip install --no-index" in text or "--no-index" in text
    result["mentions_picgen_src"] = "PICGEN_SRC" in text
    result["mentions_picgen_weights"] = "PICGEN_WEIGHTS" in text
    result["ok"] = bool(
        result["valid_json"]
        and result["has_no_index"]
        and result["mentions_picgen_src"]
        and result["mentions_picgen_weights"]
    )
    if not result["ok"] and result["error"] is None:
        missing = []
        if not result["has_no_index"]:
            missing.append("pip install --no-index")
        if not result["mentions_picgen_src"]:
            missing.append("PICGEN_SRC")
        if not result["mentions_picgen_weights"]:
            missing.append("PICGEN_WEIGHTS")
        result["error"] = "notebook is missing: " + ", ".join(missing)
    return result


def _has_any_file(directory: Path, names: tuple[str, ...]) -> bool:
    return any((directory / name).is_file() for name in names)


def inspect_diffusion_snapshot(path: Path, family: str) -> dict[str, Any]:
    required = SDXL_REQUIRED_FILES if family == "sdxl" else SD_REQUIRED_FILES
    missing: list[str] = []
    present: list[str] = []
    if not path.is_dir():
        return {
            "path": str(path),
            "family": family,
            "complete": False,
            "missing": ["<directory>"],
            "present": [],
        }
    for relative in required:
        if (path / relative).is_file():
            present.append(relative)
        else:
            # tokenizer_config.json may be replaced by tokenizer.json on some snapshots
            if relative.endswith("tokenizer_config.json"):
                folder = path / Path(relative).parent
                if folder.is_dir() and any(folder.iterdir()):
                    present.append(relative)
                    continue
            missing.append(relative)
    components = ["text_encoder", "unet", "vae"]
    if family == "sdxl":
        components.append("text_encoder_2")
        if not (path / "tokenizer_2").is_dir() or not any((path / "tokenizer_2").iterdir()):
            if "tokenizer_2/" not in missing:
                missing.append("tokenizer_2/")
        else:
            present.append("tokenizer_2/")
    for component in components:
        names = WEIGHT_COMPONENTS[component]
        if _has_any_file(path / component, names):
            present.append(f"{component}/weights")
        else:
            missing.append(f"{component}/{{{','.join(names)}}}")
    return {
        "path": str(path),
        "family": family,
        "complete": not missing,
        "missing": missing,
        "present": present,
    }


def find_diffusion_dir(weights_dir: Path, aliases: tuple[str, ...]) -> Path | None:
    if not weights_dir.exists():
        return None
    if weights_dir.is_dir() and weights_dir.name in aliases:
        return weights_dir
    for alias in aliases:
        candidate = weights_dir / alias
        if candidate.is_dir():
            return candidate
    if weights_dir.is_dir():
        for child in sorted(weights_dir.iterdir()):
            if not child.is_dir():
                continue
            for alias in aliases:
                nested = child / alias
                if nested.is_dir():
                    return nested
    return None


def inspect_clip(weights_dir: Path) -> dict[str, Any]:
    candidates = [weights_dir / name for name in CLIP_DIR_NAMES]
    candidates.append(weights_dir)
    found = None
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        has_config = (candidate / "config.json").is_file()
        has_weights = any(
            (candidate / name).is_file()
            for name in ("pytorch_model.bin", "model.safetensors", "model.safetensors.index.json")
        )
        has_processor = (candidate / "preprocessor_config.json").is_file() or (
            candidate / "processor_config.json"
        ).is_file()
        if has_config or has_weights or has_processor:
            found = {
                "path": str(candidate),
                "complete": bool(has_config and has_weights and has_processor),
                "missing": [
                    name
                    for name, ok in (
                        ("config.json", has_config),
                        ("model weights", has_weights),
                        ("preprocessor_config.json", has_processor),
                    )
                    if not ok
                ],
            }
            if found["complete"]:
                return found
    if found is not None:
        return found
    return {
        "path": str(weights_dir / "clip-vit-large-patch14"),
        "complete": False,
        "missing": ["clip-vit-large-patch14"],
    }


def inspect_aesthetic(weights_dir: Path) -> dict[str, Any]:
    search = [
        weights_dir / "aesthetic",
        weights_dir / "improved-aesthetic-predictor",
        weights_dir,
    ]
    for folder in search:
        if not folder.exists():
            continue
        for name in AESTHETIC_NAMES:
            path = folder / name if folder.is_dir() else folder
            if path.is_file() and path.stat().st_size > 0:
                complete = path.stat().st_size > 1_000_000
                return {
                    "path": str(path),
                    "complete": complete,
                    "missing": [] if complete else ["aesthetic head is smaller than 1MB"],
                    "bytes": path.stat().st_size,
                }
        if folder.is_dir():
            for path in folder.glob("*.pth"):
                lowered = path.name.lower()
                if "aesthetic" in lowered or "ava1" in lowered or "linearmse" in lowered:
                    complete = path.stat().st_size > 1_000_000
                    return {
                        "path": str(path),
                        "complete": complete,
                        "missing": [] if complete else ["aesthetic head is smaller than 1MB"],
                        "bytes": path.stat().st_size,
                    }
    return {
        "path": str(weights_dir / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"),
        "complete": False,
        "missing": ["sac+logos+ava1-l14-linearMSE.pth"],
    }


def inspect_paligemma(weights_dir: Path) -> dict[str, Any]:
    candidates = [weights_dir / name for name in PALIGEMMA_DIR_NAMES]
    if weights_dir.is_dir() and "paligemma" in weights_dir.name.lower():
        candidates.append(weights_dir)
    found_dir = None
    for candidate in candidates:
        if candidate.is_dir():
            found_dir = candidate
            break
    if found_dir is None and weights_dir.is_dir():
        for child in weights_dir.iterdir():
            if child.is_dir() and "paligemma" in child.name.lower():
                found_dir = child
                break
    if found_dir is None:
        return {
            "path": str(weights_dir / "paligemma2-10b-mix-448"),
            "complete": False,
            "missing": ["paligemma2-10b-mix-448"],
            "shards": [],
        }
    shards = sorted(
        str(path.name)
        for path in list(found_dir.glob("*.safetensors")) + list(found_dir.glob("*.bin"))
    )
    index_files = sorted(path.name for path in found_dir.glob("*.safetensors.index.json"))
    missing: list[str] = []
    if not (found_dir / "config.json").is_file():
        missing.append("config.json")
    if not shards:
        missing.append("*.safetensors shards")
    if index_files:
        try:
            payload = json.loads((found_dir / index_files[0]).read_text(encoding="utf-8"))
            weight_map = payload.get("weight_map") or {}
            expected = sorted({str(name) for name in weight_map.values()})
            absent = [name for name in expected if not (found_dir / name).is_file()]
            if absent:
                missing.append("missing shards: " + ", ".join(absent[:8]))
        except (OSError, json.JSONDecodeError):
            missing.append(index_files[0])
    return {
        "path": str(found_dir),
        "complete": not missing,
        "missing": missing,
        "shards": shards,
        "shard_count": len(shards),
    }


def inspect_weights(weights_dir: Path | None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "weights_dir": str(weights_dir) if weights_dir else None,
        "exists": bool(weights_dir and weights_dir.exists()),
        "diffusion": {},
        "clip": None,
        "aesthetic": None,
        "paligemma": None,
        "complete_assets": [],
        "missing_assets": [],
    }
    if weights_dir is None or not weights_dir.exists():
        report["missing_assets"] = [
            "sd-turbo",
            "sdxl-turbo",
            "SSD-1B",
            "clip-vit-large-patch14",
            "aesthetic",
            "paligemma2-10b-mix-448",
        ]
        return report

    for name, spec in DIFFUSION_LAYOUTS.items():
        snapshot = find_diffusion_dir(weights_dir, spec["aliases"])
        if snapshot is None:
            info = {
                "path": str(weights_dir / spec["aliases"][0]),
                "family": spec["family"],
                "complete": False,
                "missing": ["<directory>"],
                "present": [],
            }
        else:
            info = inspect_diffusion_snapshot(snapshot, spec["family"])
        report["diffusion"][name] = info
        if info["complete"]:
            report["complete_assets"].append(name)
        else:
            report["missing_assets"].append(name)

    report["clip"] = inspect_clip(weights_dir)
    report["aesthetic"] = inspect_aesthetic(weights_dir)
    report["paligemma"] = inspect_paligemma(weights_dir)
    for key, label in (
        ("clip", "clip-vit-large-patch14"),
        ("aesthetic", "aesthetic"),
        ("paligemma", "paligemma2-10b-mix-448"),
    ):
        if report[key]["complete"]:
            report["complete_assets"].append(label)
        else:
            report["missing_assets"].append(label)
    return report


def resolve_weights_dir(explicit: str | None, repo_root: Path) -> Path:
    raw = explicit or os.environ.get("PICGEN_WEIGHTS") or os.environ.get("PICGEN_WEIGHTS_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    return (repo_root / "weights").resolve()


def render_readiness_markdown(report: dict[str, Any]) -> str:
    weights = report.get("weights") or {}
    lines = [
        "# Kaggle bundle readiness",
        "",
        f"- Bundle: `{report.get('bundle_dir')}`",
        f"- Manifest: `{report.get('manifest_path')}`",
        f"- Runtime network findings: `{len(report.get('network_findings') or [])}`",
        f"- Submission notebook ok: `{'yes' if (report.get('notebook') or {}).get('ok') else 'no'}`",
        f"- Weights dir: `{weights.get('weights_dir')}`",
        "",
        "## Complete assets",
        "",
    ]
    complete = weights.get("complete_assets") or []
    missing = weights.get("missing_assets") or []
    if complete:
        lines.extend(f"- `{name}`" for name in complete)
    else:
        lines.append("- none")
    lines.extend(["", "## Missing or incomplete assets", ""])
    if missing:
        lines.extend(f"- `{name}`" for name in missing)
    else:
        lines.append("- none")
    lines.extend(["", "## Diffusion snapshots", ""])
    for name, info in (weights.get("diffusion") or {}).items():
        status = "complete" if info.get("complete") else "incomplete"
        lines.append(f"- `{name}`: {status} (`{info.get('path')}`)")
        for item in info.get("missing") or []:
            lines.append(f"  - missing `{item}`")
    paligemma = weights.get("paligemma") or {}
    lines.extend(
        [
            "",
            "## Eval models",
            "",
            f"- CLIP complete: `{'yes' if (weights.get('clip') or {}).get('complete') else 'no'}`",
            f"- Aesthetic head complete: `{'yes' if (weights.get('aesthetic') or {}).get('complete') else 'no'}`",
            (
                f"- PaliGemma complete: `{'yes' if paligemma.get('complete') else 'no'}` "
                f"(shards={paligemma.get('shard_count', 0)})"
            ),
            "",
        ]
    )
    if report.get("network_findings"):
        lines.extend(["## Runtime network findings", ""])
        for item in report["network_findings"]:
            lines.append(f"- `{item.get('path')}`:{item.get('line_number')} {item.get('line')}")
        lines.append("")
    notebook = report.get("notebook") or {}
    if notebook.get("error"):
        lines.extend(["## Notebook", "", f"- {notebook['error']}", ""])
    lines.append(f"Ready for offline scoring: `{'yes' if report.get('ready') else 'no'}`")
    lines.append("")
    return "\n".join(lines)


def build_bundle(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).expanduser().resolve()
    bundle_dir = Path(args.output).expanduser().resolve()
    weights_dir = resolve_weights_dir(args.weights_dir, repo_root)

    files: list[str] = []
    if args.preflight_only:
        if not bundle_dir.is_dir():
            raise SystemExit(f"Bundle directory does not exist: {bundle_dir}")
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                files.append(str(path.relative_to(bundle_dir)))
    else:
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for relative in BUNDLE_ENTRIES:
            files.extend(copy_entry(repo_root, relative, bundle_dir))
        # Keep the GPU eval notebook with the source bundle when it exists.
        eval_notebook = repo_root / "notebooks" / "kaggle_full_eval.ipynb"
        if eval_notebook.is_file():
            files.extend(copy_entry(repo_root, "notebooks/kaggle_full_eval.ipynb", bundle_dir))
        if getattr(args, "include_weights", False) and weights_dir.exists():
            target = bundle_dir / "weights"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(weights_dir, target, ignore=_ignore_copy)
            for path in sorted(target.rglob("*")):
                if path.is_file():
                    files.append(str(path.relative_to(bundle_dir)))

    manifest_path = write_manifest(bundle_dir, files, repo_root)
    metadata_path = write_dataset_metadata(bundle_dir)

    src_root = bundle_dir / "src" if (bundle_dir / "src").is_dir() else repo_root / "src"
    notebook_path = bundle_dir / "notebooks" / "submission.ipynb"
    if not notebook_path.is_file():
        notebook_path = repo_root / "notebooks" / "submission.ipynb"

    network_findings = scan_runtime_network_downloads(src_root)
    notebook = check_submission_notebook(notebook_path)
    weights = inspect_weights(weights_dir if weights_dir.exists() else weights_dir)

    blocking = bool(network_findings) or not notebook.get("ok")
    weights_ready = not weights.get("missing_assets")
    report = {
        "bundle_dir": str(bundle_dir),
        "manifest_path": str(manifest_path),
        "dataset_metadata_path": str(metadata_path),
        "file_count": len(files),
        "network_findings": network_findings,
        "notebook": notebook,
        "weights": weights,
        "blocking_errors": blocking,
        "weights_ready": weights_ready,
        "ready": (not blocking) and weights_ready,
    }
    markdown_path = bundle_dir / "readiness_report.md"
    json_path = bundle_dir / "readiness_report.json"
    markdown_path.write_text(render_readiness_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["readiness_markdown"] = str(markdown_path)
    report["readiness_json"] = str(json_path)
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = build_bundle(args)
    print(f"Bundle: {report['bundle_dir']}")
    print(f"Wrote {report['manifest_path']}")
    print(f"Wrote {report['dataset_metadata_path']}")
    print(f"Wrote {report['readiness_markdown']}")
    print(render_readiness_markdown(report))
    if report["blocking_errors"]:
        raise SystemExit("Pre-flight failed: runtime network downloads or invalid submission notebook.")
    if args.strict_weights and not report["weights_ready"]:
        raise SystemExit("Pre-flight failed: local weights are incomplete.")


if __name__ == "__main__":
    main()
