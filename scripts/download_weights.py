#!/usr/bin/env python3
"""DEVELOPMENT-ONLY helper: download a public diffusion snapshot into weights/.

Inference code must not import this script. Runtime generation loads local
folders only and never calls the Hugging Face Hub or ModelScope.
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

USER_AGENT = "picgen-weight-downloader/0.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a public diffusion model into weights/ (dev only, needs network)."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        default="sd-turbo",
        help="Public model to download (default: sd-turbo)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination directory (default: weights/<model>)",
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


def download_from_modelscope(repo_id: str, destination: Path, full: bool) -> None:
    files = _modelscope_files(repo_id)
    by_path = {item["Path"]: item for item in files}
    wanted = list(by_path) if full else [path for path in INFERENCE_FILES if path in by_path]
    if not full:
        missing = [path for path in INFERENCE_FILES if path not in by_path]
        # Fall back to fp32 component weights when an fp16 file is absent.
        replacements = {
            "text_encoder/model.fp16.safetensors": "text_encoder/model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors": "unet/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.fp16.safetensors": "vae/diffusion_pytorch_model.safetensors",
        }
        for path in missing:
            replacement = replacements.get(path)
            if replacement and replacement in by_path:
                wanted.append(replacement)
            elif path in {
                "text_encoder/model.fp16.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/diffusion_pytorch_model.fp16.safetensors",
            }:
                raise SystemExit(f"ModelScope repo {repo_id} is missing {path}")

    print(f"Downloading {len(wanted)} files from ModelScope {repo_id} -> {destination}")
    for path in wanted:
        meta = by_path[path]
        url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{path}"
        sha = meta.get("Sha256") or None
        size = int(meta.get("Size") or 0) or None
        _download_url(url, destination / path, size, sha)


def download_from_huggingface(repo_id: str, destination: Path, revision: str | None, full: bool) -> None:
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
        kwargs["allow_patterns"] = HF_ALLOW_PATTERNS
        kwargs["ignore_patterns"] = ["*.bin", "*.ckpt", "sd_turbo.safetensors", "*.jpg", "*.png"]
    snapshot_download(**kwargs)


def _snapshot_ready(destination: Path) -> bool:
    if not (destination / "model_index.json").is_file():
        return False
    checks = [
        destination / "unet" / "diffusion_pytorch_model.fp16.safetensors",
        destination / "unet" / "diffusion_pytorch_model.safetensors",
    ]
    return any(path.is_file() for path in checks)


def main() -> None:
    args = parse_args()
    spec = MODELS[args.model]
    repo_root = Path(__file__).resolve().parents[1]
    destination = Path(args.output) if args.output else repo_root / "weights" / spec["dirname"]
    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {spec['repo_id']} -> {destination}")
    errors: list[str] = []
    sources = [args.source] if args.source != "auto" else ["modelscope", "huggingface"]
    for source in sources:
        try:
            if source == "modelscope":
                download_from_modelscope(spec["modelscope_id"], destination, full=args.full)
            else:
                download_from_huggingface(
                    spec["repo_id"], destination, revision=args.revision, full=args.full
                )
            if _snapshot_ready(destination):
                print(f"Ready: {destination}")
                return
            errors.append(f"{source}: download finished but weights are incomplete")
        except Exception as exc:  # noqa: BLE001 - try the next public source
            errors.append(f"{source}: {exc}")
            print(f"{source} download failed: {exc}")

    raise SystemExit("Download failed:\n" + "\n".join(errors))


if __name__ == "__main__":
    # Keep Hub/ModelScope access inside this development helper only.
    os.environ.pop("HF_HUB_OFFLINE", None)
    main()
