#!/usr/bin/env python3
"""DEVELOPMENT-ONLY helper: download public diffusion and eval snapshots into weights/.

Inference code must not import this script. Runtime generation loads local
folders only and never calls the Hugging Face Hub or ModelScope.

Eval destinations match the directory names read by
``src/picgen/eval/aesthetic.py``, ``ocr.py``, and ``vqa.py``:
``clip-vit-large-patch14``, ``aesthetic/sac+logos+ava1-l14-linearMSE.pth``,
and ``paligemma2-10b-mix-448``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MODELS = {
    "sd-turbo": {
        "repo_id": "stabilityai/sd-turbo",
        "modelscope_id": "stabilityai/sd-turbo",
        "dirname": "sd-turbo",
    },
    "sdxl-turbo": {
        "repo_id": "stabilityai/sdxl-turbo",
        "modelscope_id": "AI-ModelScope/sdxl-turbo",
        "dirname": "sdxl-turbo",
    },
    "ssd-1b": {
        "repo_id": "segmind/SSD-1B",
        "modelscope_id": "AI-ModelScope/SSD-1B",
        "dirname": "SSD-1B",
    },
}

SD_FAMILY_MODELS = frozenset({"sd-turbo"})
SDXL_FAMILY_MODELS = frozenset({"sdxl-turbo", "ssd-1b"})

INFERENCE_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)

# SDXL pipelines also need the second tokenizer / text encoder pair.
SDXL_INFERENCE_FILES = INFERENCE_FILES + (
    "tokenizer_2/merges.txt",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
)

HF_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/*.safetensors",
    "unet/config.json",
    "unet/*.safetensors",
    "vae/config.json",
    "vae/*.safetensors",
]

SDXL_HF_ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "tokenizer_2/*",
    "text_encoder/config.json",
    "text_encoder/*.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/*.safetensors",
    "unet/config.json",
    "unet/*.safetensors",
    "vae/config.json",
    "vae/*.safetensors",
]

SDXL_COMPONENT_PREFIXES = (
    "scheduler/",
    "tokenizer/",
    "tokenizer_2/",
    "text_encoder/",
    "text_encoder_2/",
    "unet/",
    "vae/",
)

_FP16_FALLBACKS = {
    "text_encoder/model.fp16.safetensors": "text_encoder/model.safetensors",
    "text_encoder_2/model.fp16.safetensors": "text_encoder_2/model.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors": "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors": "vae/diffusion_pytorch_model.safetensors",
}

_OPTIONAL_WEIGHT_FILES = frozenset(_FP16_FALLBACKS)

USER_AGENT = "picgen-weight-downloader/0.1"

# Integrity thresholds for runtime Kaggle downloads. Truncated files below
# these sizes (or not matching a known Hub size) must be deleted and retried.
UNET_MIN_BYTES = 100 * 1024 * 1024
VAE_MIN_BYTES = 50 * 1024 * 1024
COMPONENT_WEIGHT_NAMES = {
    "text_encoder": ("model.fp16.safetensors", "model.safetensors"),
    "text_encoder_2": ("model.fp16.safetensors", "model.safetensors"),
    "unet": (
        "diffusion_pytorch_model.fp16.safetensors",
        "diffusion_pytorch_model.safetensors",
    ),
    "vae": (
        "diffusion_pytorch_model.fp16.safetensors",
        "diffusion_pytorch_model.safetensors",
    ),
}

# Exact Hub sizes for the inference snapshots downloaded by this helper.
# SSD-1B unet fp16 is 2,662,790,608 bytes (~2.66 GB); a 2.12 GB file is truncated.
EXPECTED_COMPONENT_SIZES: dict[str, dict[str, int]] = {
    "sd-turbo": {
        "text_encoder/model.fp16.safetensors": 680820392,
        "unet/diffusion_pytorch_model.fp16.safetensors": 1731904736,
        "unet/diffusion_pytorch_model.safetensors": 3463726504,
        "vae/diffusion_pytorch_model.fp16.safetensors": 167335342,
        "vae/diffusion_pytorch_model.safetensors": 334643268,
    },
    "sdxl-turbo": {
        "text_encoder/model.fp16.safetensors": 246144152,
        "text_encoder_2/model.fp16.safetensors": 1389382176,
        "unet/diffusion_pytorch_model.fp16.safetensors": 5135149760,
        "unet/diffusion_pytorch_model.safetensors": 10270077736,
        "vae/diffusion_pytorch_model.fp16.safetensors": 167335342,
        "vae/diffusion_pytorch_model.safetensors": 334643268,
    },
    "ssd-1b": {
        "text_encoder/model.fp16.safetensors": 246144864,
        "text_encoder_2/model.fp16.safetensors": 1389382880,
        "unet/diffusion_pytorch_model.fp16.safetensors": 2662790608,
        "unet/diffusion_pytorch_model.safetensors": 5325459760,
        "vae/diffusion_pytorch_model.fp16.safetensors": 167335342,
        "vae/diffusion_pytorch_model.safetensors": 334643268,
    },
}
EXPECTED_COMPONENT_SIZES["SSD-1B"] = EXPECTED_COMPONENT_SIZES["ssd-1b"]
EXPECTED_COMPONENT_SIZES["sdxl_turbo"] = EXPECTED_COMPONENT_SIZES["sdxl-turbo"]
EXPECTED_COMPONENT_SIZES["sd_turbo"] = EXPECTED_COMPONENT_SIZES["sd-turbo"]

# Canonical names must match src/picgen/eval/{aesthetic,ocr,vqa}.py lookups.
EVAL_MODELS = {
    "clip-vit-large-patch14": {
        "kind": "snapshot",
        "repo_id": "openai/clip-vit-large-patch14",
        "modelscope_ids": (
            "AI-ModelScope/clip-vit-large-patch14",
            "openai-mirror/clip-vit-large-patch14",
        ),
        "dirname": "clip-vit-large-patch14",
        "ready": "clip",
    },
    "sac+logos+ava1-l14-linearMSE": {
        "kind": "file",
        "filename": "sac+logos+ava1-l14-linearMSE.pth",
        "dirname": "aesthetic",
        "urls": (
            "https://huggingface.co/camenduru/improved-aesthetic-predictor/resolve/main/sac%2Blogos%2Bava1-l14-linearMSE.pth",
            "https://huggingface.co/haor/aesthetics/resolve/main/sac%2Blogos%2Bava1-l14-linearMSE.pth",
            "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth",
        ),
        "sha256": "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0",
        "size": 3714759,
        "ready": "aesthetic",
    },
    "paligemma2-10b-mix-448": {
        "kind": "snapshot",
        "repo_id": "google/paligemma2-10b-mix-448",
        "modelscope_ids": ("google/paligemma2-10b-mix-448",),
        "dirname": "paligemma2-10b-mix-448",
        "ready": "vlm",
        "gated": True,
    },
}

EVAL_ALIASES = {
    "clip": "clip-vit-large-patch14",
    "clip-vit-large-patch14": "clip-vit-large-patch14",
    "aesthetic": "sac+logos+ava1-l14-linearMSE",
    "sac+logos+ava1-l14-linearMSE": "sac+logos+ava1-l14-linearMSE",
    "paligemma": "paligemma2-10b-mix-448",
    "paligemma2": "paligemma2-10b-mix-448",
    "paligemma2-10b-mix-448": "paligemma2-10b-mix-448",
    "all": "all",
}

EVAL_SKIP_SUFFIXES = (".msgpack", ".h5", ".ot", ".onnx", ".jpg", ".jpeg", ".png", ".gif", ".md")
EVAL_SKIP_NAMES = {
    "flax_model.msgpack",
    "tf_model.h5",
    "rust_model.ot",
    "README.md",
    ".gitattributes",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download public diffusion and/or local evaluation weights into weights/ "
            "(dev only, needs network)."
        )
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default=None,
        help="Public diffusion model to download (default: sd-turbo when no --eval flag is set)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination directory for the diffusion snapshot (default: weights/<model>)",
    )
    parser.add_argument("--revision", default=None, help="Optional Hub revision")
    parser.add_argument(
        "--source",
        choices=["auto", "modelscope", "huggingface"],
        default="auto",
        help="Download source (default: auto, ModelScope first)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download the full snapshot, including fp32 copies and combined checkpoints",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help=(
            "Download all local evaluation weights: clip-vit-large-patch14, "
            "sac+logos+ava1-l14-linearMSE, paligemma2-10b-mix-448"
        ),
    )
    parser.add_argument(
        "--eval-model",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Download one evaluation asset. Repeatable. "
            "Choices: clip-vit-large-patch14 (clip), "
            "sac+logos+ava1-l14-linearMSE (aesthetic), "
            "paligemma2-10b-mix-448 (paligemma), all"
        ),
    )
    parser.add_argument(
        "--weights-root",
        default=None,
        help="Root directory for evaluation weights (default: <repo>/weights)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help=(
            "Skip downloads and verify local diffusion / eval snapshots. "
            "Exit non-zero if any required component is missing or truncated."
        ),
    )
    parser.add_argument(
        "--purge-truncated",
        action="store_true",
        help="Delete truncated or undersized weight files before verifying or retrying",
    )
    return parser.parse_args()


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    merged = {"User-Agent": USER_AGENT}
    if headers:
        merged.update(headers)
    return urllib.request.Request(url, headers=merged)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _modelscope_files(repo_id: str) -> list[dict]:
    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True"
    with urllib.request.urlopen(_request(url), timeout=60) as response:
        payload = json.load(response)
    files = payload.get("Data", {}).get("Files", [])
    return [item for item in files if item.get("Type") == "blob"]


def _download_url(url: str, destination: Path, expected_size: int | None, expected_sha: str | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = destination.stat().st_size if destination.is_file() else 0
    if expected_size and existing == expected_size:
        if not expected_sha or _sha256(destination) == expected_sha:
            print(f"skip {destination.name} ({existing} bytes)")
            return
        destination.unlink()
        existing = 0

    headers = {}
    mode = "wb"
    if existing and expected_size and existing < expected_size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"resume {destination} from {existing} bytes")
    else:
        print(f"get {url}")

    try:
        with urllib.request.urlopen(_request(url, headers), timeout=120) as response:
            with destination.open(mode) as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_size and destination.is_file() and destination.stat().st_size == expected_size:
            return
        raise

    size = destination.stat().st_size
    if expected_size and size != expected_size:
        raise SystemExit(f"Size mismatch for {destination}: got {size}, expected {expected_size}")
    if expected_sha and _sha256(destination) != expected_sha:
        raise SystemExit(f"Checksum mismatch for {destination}")
    print(f"saved {destination} ({size} bytes)")


def is_sdxl_family(model: str | None) -> bool:
    return str(model or "").strip().lower() in SDXL_FAMILY_MODELS


def inference_files_for_model(model: str | None) -> tuple[str, ...]:
    if is_sdxl_family(model):
        return SDXL_INFERENCE_FILES
    return INFERENCE_FILES


def allow_patterns_for_model(model: str | None) -> list[str]:
    if is_sdxl_family(model):
        return list(SDXL_HF_ALLOW_PATTERNS)
    return list(HF_ALLOW_PATTERNS)


def _keep_sdxl_inference_file(path: str) -> bool:
    if path == "model_index.json":
        return True
    if not path.startswith(SDXL_COMPONENT_PREFIXES):
        return False
    name = Path(path).name.lower()
    return not name.endswith((".bin", ".ckpt", ".onnx", ".msgpack", ".h5", ".ot", ".jpg", ".jpeg", ".png", ".md"))


def _prefer_fp16_paths(paths: list[str], available: set[str]) -> list[str]:
    selected: list[str] = []
    for path in paths:
        if path.endswith("/model.safetensors"):
            fp16 = path[: -len("model.safetensors")] + "model.fp16.safetensors"
            if fp16 in available:
                continue
        if path.endswith("/diffusion_pytorch_model.safetensors"):
            fp16 = path[: -len("diffusion_pytorch_model.safetensors")] + "diffusion_pytorch_model.fp16.safetensors"
            if fp16 in available:
                continue
        selected.append(path)
    return selected


def download_from_modelscope(repo_id: str, destination: Path, full: bool, model: str | None = None) -> None:
    files = _modelscope_files(repo_id)
    by_path = {item["Path"]: item for item in files}
    available = set(by_path)
    inference_files = inference_files_for_model(model)
    if full:
        wanted = list(by_path)
    elif is_sdxl_family(model):
        wanted = _prefer_fp16_paths(
            [path for path in by_path if _keep_sdxl_inference_file(path)],
            available,
        )
        # tokenizer_2 / text_encoder_2 directories must exist even if filenames vary.
        if "model_index.json" not in available:
            raise SystemExit(f"ModelScope repo {repo_id} is missing model_index.json")
        if not any(path.startswith("tokenizer_2/") for path in available):
            raise SystemExit(f"ModelScope repo {repo_id} is missing tokenizer_2/")
        if not any(path.startswith("text_encoder_2/") for path in available):
            raise SystemExit(f"ModelScope repo {repo_id} is missing text_encoder_2/")
    else:
        wanted = [path for path in inference_files if path in by_path]
        missing = [path for path in inference_files if path not in by_path]
        for path in missing:
            replacement = _FP16_FALLBACKS.get(path)
            if replacement and replacement in by_path:
                wanted.append(replacement)
            elif path in _OPTIONAL_WEIGHT_FILES:
                raise SystemExit(f"ModelScope repo {repo_id} is missing {path}")

    print(f"Downloading {len(wanted)} files from ModelScope {repo_id} -> {destination}")
    for path in wanted:
        meta = by_path[path]
        url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{path}"
        sha = meta.get("Sha256") or None
        size = int(meta.get("Size") or 0) or None
        _download_url(url, destination / path, size, sha)


def download_from_huggingface(
    repo_id: str,
    destination: Path,
    revision: str | None,
    full: bool,
    model: str | None = None,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to download weights. "
            "Install ML extras with: pip install -r requirements-ml.txt"
        ) from exc

    kwargs = {
        "repo_id": repo_id,
        "local_dir": str(destination),
        "revision": revision,
    }
    if not full:
        kwargs["allow_patterns"] = allow_patterns_for_model(model)
        kwargs["ignore_patterns"] = ["*.bin", "*.ckpt", "sd_turbo.safetensors", "*.jpg", "*.png"]
    snapshot_download(**kwargs)


def _component_weights_ready(destination: Path, component: str) -> bool:
    folder = destination / component
    names = (
        "model.fp16.safetensors",
        "model.safetensors",
        "diffusion_pytorch_model.fp16.safetensors",
        "diffusion_pytorch_model.safetensors",
    )
    return any((folder / name).is_file() for name in names)


def _sdxl_snapshot_ready(destination: Path) -> bool:
    if not (destination / "tokenizer_2").is_dir():
        return False
    if not any((destination / "tokenizer_2").iterdir()):
        return False
    if not (destination / "text_encoder_2" / "config.json").is_file():
        return False
    return _component_weights_ready(destination, "text_encoder_2")


def _looks_like_sdxl_snapshot(destination: Path) -> bool:
    index_path = destination / "model_index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        class_name = str(payload.get("_class_name") or "")
        if "XL" in class_name or "xl" in class_name.lower():
            return True
    return (destination / "text_encoder_2").exists() or (destination / "tokenizer_2").exists()


def _snapshot_ready(destination: Path, model: str | None = None) -> bool:
    if not (destination / "model_index.json").is_file():
        return False
    checks = [
        destination / "unet" / "diffusion_pytorch_model.fp16.safetensors",
        destination / "unet" / "diffusion_pytorch_model.safetensors",
    ]
    if not any(path.is_file() for path in checks):
        return False
    if is_sdxl_family(model) or _looks_like_sdxl_snapshot(destination):
        return _sdxl_snapshot_ready(destination)
    return True


def canonical_diffusion_key(model: str | None, destination: Path | None = None) -> str | None:
    raw = str(model or "").strip()
    if raw in MODELS:
        return raw
    lowered = raw.lower().replace("_", "-")
    aliases = {
        "sd-turbo": "sd-turbo",
        "sdxl-turbo": "sdxl-turbo",
        "ssd-1b": "ssd-1b",
        "ssd1b": "ssd-1b",
    }
    if lowered in aliases:
        return aliases[lowered]
    if destination is not None:
        folder = destination.name.lower().replace("_", "-")
        if folder in aliases:
            return aliases[folder]
        if folder == "ssd-1b":
            return "ssd-1b"
    return raw or None


def expected_sizes_for_model(model: str | None, destination: Path | None = None) -> dict[str, int]:
    key = canonical_diffusion_key(model, destination)
    if not key:
        return {}
    return dict(EXPECTED_COMPONENT_SIZES.get(key) or EXPECTED_COMPONENT_SIZES.get(str(key).lower()) or {})


def _component_weight_path(destination: Path, component: str) -> Path | None:
    folder = destination / component
    if not folder.is_dir():
        return None
    for name in COMPONENT_WEIGHT_NAMES.get(component, ()):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    safetensors = sorted(path for path in folder.glob("*.safetensors") if path.is_file())
    return safetensors[0] if safetensors else None


def _size_problem(path: Path, minimum: int, expected: int | None) -> str | None:
    size = path.stat().st_size
    if size <= minimum:
        return f"{path}: {size} bytes is not greater than {minimum}"
    if expected is not None and size != expected:
        return f"{path}: {size} bytes, expected {expected}"
    return None


def verify_diffusion_snapshot(destination: Path, model: str | None = None) -> list[str]:
    """Return integrity problems for a local diffusers snapshot.

    An empty list means the folder has model_index.json, scheduler config,
    text_encoder/, a sufficiently large unet safetensors file, vae/config.json
    plus a sufficiently large vae safetensors file, and text_encoder_2/ for
    SDXL-family models.
    """
    destination = Path(destination)
    problems: list[str] = []
    if not destination.is_dir():
        return [f"missing model directory: {destination}"]

    if not (destination / "model_index.json").is_file():
        problems.append("missing model_index.json")
    if not (destination / "scheduler" / "scheduler_config.json").is_file():
        problems.append("missing scheduler/scheduler_config.json")
    if not (destination / "text_encoder").is_dir():
        problems.append("missing text_encoder/")
    elif not any((destination / "text_encoder").iterdir()):
        problems.append("empty text_encoder/")

    expected = expected_sizes_for_model(model, destination)
    unet_dir = destination / "unet"
    if not unet_dir.is_dir():
        problems.append("missing unet/")
    else:
        weight = _component_weight_path(destination, "unet")
        if weight is None:
            problems.append("missing unet/*.safetensors")
        else:
            relative = f"unet/{weight.name}"
            problem = _size_problem(weight, UNET_MIN_BYTES, expected.get(relative))
            if problem:
                problems.append(problem)

    vae_dir = destination / "vae"
    if not vae_dir.is_dir():
        problems.append("missing vae/")
    else:
        if not (vae_dir / "config.json").is_file():
            problems.append("missing vae/config.json")
        weight = _component_weight_path(destination, "vae")
        if weight is None:
            problems.append("missing vae/*.safetensors")
        else:
            relative = f"vae/{weight.name}"
            problem = _size_problem(weight, VAE_MIN_BYTES, expected.get(relative))
            if problem:
                problems.append(problem)

    sdxl = is_sdxl_family(canonical_diffusion_key(model, destination)) or _looks_like_sdxl_snapshot(destination)
    if sdxl:
        encoder_2 = destination / "text_encoder_2"
        if not encoder_2.is_dir():
            problems.append("missing text_encoder_2/")
        else:
            if not (encoder_2 / "config.json").is_file():
                problems.append("missing text_encoder_2/config.json")
            weight = _component_weight_path(destination, "text_encoder_2")
            if weight is None:
                problems.append("missing text_encoder_2/*.safetensors")
            else:
                relative = f"text_encoder_2/{weight.name}"
                expected_size = expected.get(relative)
                if expected_size is not None and weight.stat().st_size != expected_size:
                    problems.append(
                        f"{weight}: {weight.stat().st_size} bytes, expected {expected_size}"
                    )
                elif weight.stat().st_size <= 0:
                    problems.append(f"{weight}: empty text_encoder_2 weights")
    return problems


def purge_truncated_weight_files(destination: Path, model: str | None = None) -> list[Path]:
    """Delete truncated, undersized, or incomplete partial weight files."""
    destination = Path(destination)
    removed: list[Path] = []
    if not destination.exists():
        return removed

    expected = expected_sizes_for_model(model, destination)
    minima = {
        "unet": UNET_MIN_BYTES,
        "vae": VAE_MIN_BYTES,
        "text_encoder": 1,
        "text_encoder_2": 1,
    }
    for component, minimum in minima.items():
        folder = destination / component
        if not folder.is_dir():
            continue
        for path in folder.glob("*.safetensors"):
            if not path.is_file():
                continue
            relative = f"{component}/{path.name}"
            size = path.stat().st_size
            expected_size = expected.get(relative)
            truncated = size <= minimum or (expected_size is not None and size != expected_size)
            if truncated:
                path.unlink()
                removed.append(path)
                print(f"deleted truncated {path} ({size} bytes)")

    for partial in destination.rglob("*"):
        if not partial.is_file():
            continue
        name = partial.name.lower()
        if name.endswith((".incomplete", ".tmp", ".partial")):
            partial.unlink()
            removed.append(partial)
            print(f"deleted partial {partial}")
    return removed


def diffusion_snapshot_ok(destination: Path, model: str | None = None) -> bool:
    return not verify_diffusion_snapshot(destination, model=model)


def _wanted_eval_models(args: argparse.Namespace) -> list[str]:
    names: list[str] = []
    if args.eval:
        names.extend(
            [
                "clip-vit-large-patch14",
                "sac+logos+ava1-l14-linearMSE",
                "paligemma2-10b-mix-448",
            ]
        )
    for raw in args.eval_model:
        key = raw.strip()
        canonical = EVAL_ALIASES.get(key)
        if canonical is None:
            allowed = ", ".join(sorted(EVAL_ALIASES))
            raise SystemExit(f"Unknown --eval-model {raw!r}. Allowed: {allowed}")
        if canonical == "all":
            names.extend(
                [
                    "clip-vit-large-patch14",
                    "sac+logos+ava1-l14-linearMSE",
                    "paligemma2-10b-mix-448",
                ]
            )
        else:
            names.append(canonical)
    unique: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _clip_ready(destination: Path) -> bool:
    has_config = (destination / "config.json").is_file()
    has_weights = any(
        (destination / name).is_file()
        for name in ("pytorch_model.bin", "model.safetensors", "model.safetensors.index.json")
    )
    has_processor = (destination / "preprocessor_config.json").is_file() or (
        destination / "processor_config.json"
    ).is_file()
    return has_config and has_weights and has_processor


def _vlm_ready(destination: Path) -> bool:
    if not (destination / "config.json").is_file():
        return False
    return any(destination.glob("*.safetensors")) or any(destination.glob("*.bin"))


def _aesthetic_ready(destination: Path) -> bool:
    path = destination / "sac+logos+ava1-l14-linearMSE.pth"
    return path.is_file() and path.stat().st_size > 1_000_000


def _eval_ready(kind: str, destination: Path) -> bool:
    if kind == "clip":
        return _clip_ready(destination)
    if kind == "vlm":
        return _vlm_ready(destination)
    if kind == "aesthetic":
        return _aesthetic_ready(destination)
    return destination.exists()


def _keep_eval_file(path: str) -> bool:
    name = Path(path).name
    if name in EVAL_SKIP_NAMES:
        return False
    lowered = name.lower()
    return not any(lowered.endswith(suffix) for suffix in EVAL_SKIP_SUFFIXES)


def download_eval_snapshot_from_modelscope(repo_id: str, destination: Path, full: bool) -> None:
    files = _modelscope_files(repo_id)
    by_path = {item["Path"]: item for item in files}
    wanted = [path for path in by_path if full or _keep_eval_file(path)]
    if not wanted:
        raise SystemExit(f"ModelScope repo {repo_id} has no downloadable files")
    print(f"Downloading {len(wanted)} files from ModelScope {repo_id} -> {destination}")
    for path in wanted:
        meta = by_path[path]
        url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{path}"
        sha = meta.get("Sha256") or None
        size = int(meta.get("Size") or 0) or None
        _download_url(url, destination / path, size, sha)


def download_eval_snapshot_from_huggingface(
    repo_id: str, destination: Path, revision: str | None, full: bool
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to download weights. "
            "Install ML extras with: pip install -r requirements-ml.txt"
        ) from exc

    kwargs: dict = {
        "repo_id": repo_id,
        "local_dir": str(destination),
        "revision": revision,
    }
    if not full:
        kwargs["ignore_patterns"] = [
            "*.msgpack",
            "*.h5",
            "*.ot",
            "*.onnx",
            "*.jpg",
            "*.png",
            "flax_model*",
            "tf_model*",
            "rust_model*",
        ]
    snapshot_download(**kwargs)


def download_aesthetic_head(spec: dict, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / spec["filename"]
    errors: list[str] = []
    for url in spec["urls"]:
        try:
            _download_url(url, target, spec.get("size"), spec.get("sha256"))
            if _aesthetic_ready(destination):
                print(f"Ready: {target}")
                return
            errors.append(f"{url}: file is incomplete")
        except Exception as exc:  # noqa: BLE001 - try the next public mirror
            errors.append(f"{url}: {exc}")
            print(f"aesthetic download failed from {url}: {exc}")
            if target.is_file() and target.stat().st_size != spec.get("size"):
                target.unlink()
    raise SystemExit("Aesthetic head download failed:\n" + "\n".join(errors))


def download_eval_model(
    name: str,
    weights_root: Path,
    source: str,
    revision: str | None,
    full: bool,
) -> None:
    spec = EVAL_MODELS[name]
    destination = (weights_root / spec["dirname"]).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading eval asset {name} -> {destination}")

    if spec["kind"] == "file":
        download_aesthetic_head(spec, destination)
        return

    errors: list[str] = []
    sources = [source] if source != "auto" else ["modelscope", "huggingface"]
    for current in sources:
        try:
            if current == "modelscope":
                last_error = None
                downloaded = False
                for repo_id in spec["modelscope_ids"]:
                    try:
                        download_eval_snapshot_from_modelscope(repo_id, destination, full=full)
                        downloaded = True
                        break
                    except Exception as exc:  # noqa: BLE001 - try the next ModelScope mirror
                        last_error = exc
                        print(f"ModelScope {repo_id} failed: {exc}")
                if not downloaded:
                    raise RuntimeError(last_error or "no ModelScope repo succeeded")
            else:
                download_eval_snapshot_from_huggingface(
                    spec["repo_id"], destination, revision=revision, full=full
                )
            if _eval_ready(spec["ready"], destination):
                print(f"Ready: {destination}")
                return
            errors.append(f"{current}: download finished but {name} is incomplete")
        except Exception as exc:  # noqa: BLE001 - try the next public source
            errors.append(f"{current}: {exc}")
            print(f"{current} download failed: {exc}")

    hint = ""
    if spec.get("gated"):
        hint = (
            "\nPaliGemma 2 is gated on Hugging Face: accept the license and set HF_TOKEN, "
            "or retry with --source modelscope."
        )
    raise SystemExit(f"Download failed for {name}:\n" + "\n".join(errors) + hint)


def resolve_diffusion_destination(args: argparse.Namespace, repo_root: Path) -> Path:
    spec = MODELS[args.model]
    if args.output:
        destination = Path(args.output)
    elif args.weights_root:
        destination = Path(args.weights_root) / spec["dirname"]
    else:
        destination = repo_root / "weights" / spec["dirname"]
    return destination.expanduser().resolve()


def verify_requested_assets(args: argparse.Namespace, repo_root: Path) -> list[str]:
    problems: list[str] = []
    eval_names = _wanted_eval_models(args)
    check_diffusion = args.model is not None or not eval_names
    if check_diffusion:
        model = args.model or "sd-turbo"
        args.model = model
        destination = resolve_diffusion_destination(args, repo_root)
        if args.purge_truncated or args.verify_only:
            purge_truncated_weight_files(destination, model=model)
        found = verify_diffusion_snapshot(destination, model=model)
        if found:
            problems.extend(f"{model}: {item}" for item in found)
        else:
            print(f"Verified diffusion snapshot: {destination}")

    if eval_names:
        weights_root = (
            Path(args.weights_root).expanduser().resolve()
            if args.weights_root
            else (repo_root / "weights")
        )
        for name in eval_names:
            spec = EVAL_MODELS[name]
            destination = (weights_root / spec["dirname"]).expanduser().resolve()
            target = destination / spec["filename"] if spec["kind"] == "file" else destination
            if not _eval_ready(spec["ready"], destination):
                problems.append(f"{name}: incomplete or missing at {target}")
            else:
                print(f"Verified eval asset: {destination}")
    return problems


def download_diffusion_model(args: argparse.Namespace, repo_root: Path) -> None:
    spec = MODELS[args.model]
    destination = resolve_diffusion_destination(args, repo_root)
    destination.mkdir(parents=True, exist_ok=True)

    if diffusion_snapshot_ok(destination, model=args.model):
        print(f"Ready: {destination}")
        return

    purge_truncated_weight_files(destination, model=args.model)
    print(f"Downloading {spec['repo_id']} -> {destination}")
    errors: list[str] = []
    sources = [args.source] if args.source != "auto" else ["modelscope", "huggingface"]
    for source in sources:
        try:
            if source == "modelscope":
                download_from_modelscope(
                    spec["modelscope_id"], destination, full=args.full, model=args.model
                )
            else:
                download_from_huggingface(
                    spec["repo_id"],
                    destination,
                    revision=args.revision,
                    full=args.full,
                    model=args.model,
                )
            problems = verify_diffusion_snapshot(destination, model=args.model)
            if not problems:
                print(f"Ready: {destination}")
                return
            errors.append(f"{source}: download finished but weights failed integrity: {problems}")
            print(f"{source} integrity check failed: {problems}")
            purge_truncated_weight_files(destination, model=args.model)
        except Exception as exc:  # noqa: BLE001 - try the next public source
            errors.append(f"{source}: {exc}")
            print(f"{source} download failed: {exc}")
            purge_truncated_weight_files(destination, model=args.model)

    raise SystemExit("Download failed:\n" + "\n".join(errors))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    eval_names = _wanted_eval_models(args)
    download_diffusion = args.model is not None or not eval_names
    if download_diffusion and args.model is None:
        args.model = "sd-turbo"

    if args.verify_only:
        problems = verify_requested_assets(args, repo_root)
        if problems:
            raise SystemExit("Integrity verification failed:\n" + "\n".join(problems))
        print("Integrity verification passed")
        return

    if download_diffusion:
        download_diffusion_model(args, repo_root)
        problems = verify_diffusion_snapshot(
            resolve_diffusion_destination(args, repo_root),
            model=args.model,
        )
        if problems:
            purge_truncated_weight_files(
                resolve_diffusion_destination(args, repo_root),
                model=args.model,
            )
            raise SystemExit("Integrity verification failed:\n" + "\n".join(problems))

    if eval_names:
        weights_root = (
            Path(args.weights_root).expanduser().resolve()
            if args.weights_root
            else (repo_root / "weights")
        )
        weights_root.mkdir(parents=True, exist_ok=True)
        for name in eval_names:
            download_eval_model(
                name,
                weights_root=weights_root,
                source=args.source,
                revision=args.revision,
                full=args.full,
            )
            spec = EVAL_MODELS[name]
            destination = (weights_root / spec["dirname"]).expanduser().resolve()
            if not _eval_ready(spec["ready"], destination):
                raise SystemExit(f"Integrity verification failed for {name} at {destination}")


if __name__ == "__main__":
    # Keep Hub/ModelScope access inside this development helper only.
    os.environ.pop("HF_HUB_OFFLINE", None)
    main()
