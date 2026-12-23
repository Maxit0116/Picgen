#!/usr/bin/env python3
"""Train or dry-run Picgen models from paired description data, with resume support."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for extra in (SRC, SCRIPTS):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from picgen.runtime.offline import enable_offline_mode  # noqa: E402

DEFAULT_PAIRS = ROOT / "data" / "train" / "pairs" / "pairs.jsonl"
DEFAULT_OUTPUT = ROOT / "weights" / "trained"
DEFAULT_VAL_DESCRIPTIONS = ROOT / "data" / "val" / "descriptions.csv"
DEFAULT_OFFICIAL_TRAIN = ROOT / "data" / "official" / "train.csv"
STATE_FILENAME = "trainer_state.json"
CONFIG_FILENAME = "train_config.json"
LAST_CHECKPOINT_DIRNAME = "checkpoint-last"

ML_INSTALL_HINT = (
    "Training requires local ML packages that are not installed.\n"
    "Install them with:\n"
    "  pip install -r requirements-ml.txt\n"
    "or:\n"
    '  pip install -e ".[ml]"\n'
    "Then place model weights under weights/ (see python scripts/download_weights.py).\n"
    "Use --dry-run to validate data loading, leakage checks, and checkpoint directories "
    "without GPU, torch, diffusers, transformers, or heavy weights."
)

MODE_PACKAGES = {
    "svg-sft": ("torch", "transformers"),
    "diffusion-lora": ("torch", "diffusers", "transformers"),
}


class LeakageError(ValueError):
    """Raised when paired training descriptions overlap held-out files."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_existing(path: Path) -> Path:
    if path.exists():
        return path
    candidate = ROOT / path
    if candidate.exists():
        return candidate
    return path


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            item = json.loads(payload)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            rows.append(item)
    return rows


def resolve_pairs_path(path: Path) -> Path:
    path = resolve_existing(path)
    if path.is_dir():
        for name in ("pairs.jsonl", "pairs.csv", "manifest.json"):
            candidate = path / name
            if candidate.exists() and name != "manifest.json":
                return candidate
        raise FileNotFoundError(f"no pairs.jsonl or pairs.csv in {path}")
    return path


def load_pairs(path: Path) -> list[dict[str, Any]]:
    resolved = resolve_pairs_path(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"paired training data not found: {resolved}. "
            "Build it with: python scripts/build_train_pairs.py"
        )
    if resolved.suffix.lower() == ".jsonl":
        rows = load_jsonl(resolved)
    elif resolved.suffix.lower() == ".csv":
        rows = load_csv(resolved)
    else:
        raise ValueError(f"unsupported pairs file: {resolved}")
    if not rows:
        raise ValueError(f"pairs file is empty: {resolved}")
    return rows


def pair_svg_text(row: dict[str, Any], pairs_path: Path) -> str:
    if row.get("svg"):
        return str(row["svg"])
    svg_path = row.get("svg_path")
    if not svg_path:
        return ""
    path = Path(str(svg_path))
    if not path.is_absolute():
        base = pairs_path.parent if pairs_path.is_file() else pairs_path
        path = base / path
    if not path.exists():
        raise FileNotFoundError(f"SVG for pair {row.get('id')} not found: {path}")
    return path.read_text(encoding="utf-8")


def pair_image_path(row: dict[str, Any], pairs_path: Path) -> Path | None:
    image_path = row.get("image_path")
    if not image_path:
        return None
    path = Path(str(image_path))
    if not path.is_absolute():
        base = pairs_path.parent if pairs_path.is_file() else pairs_path
        path = base / path
    return path


def detect_leakage(
    descriptions: list[str],
    *,
    val_csv: Path,
    official_csv: Path,
) -> list[str]:
    missing = [str(path) for path in (val_csv, official_csv) if not path.exists()]
    if missing:
        raise FileNotFoundError("Leakage reference file(s) missing: " + ", ".join(missing))

    def _index(csv_path: Path, label: str) -> dict[str, str]:
        index: dict[str, str] = {}
        for row in load_csv(csv_path):
            key = normalize_text(row.get("description") or "")
            if key:
                index.setdefault(key, f"{label}:{row.get('id') or key}")
        return index

    val_index = _index(val_csv, "val")
    official_index = _index(official_csv, "official")
    hits: list[str] = []
    seen: set[str] = set()
    for description in descriptions:
        key = normalize_text(description)
        if not key or key in seen:
            continue
        seen.add(key)
        if key in val_index:
            hits.append(f"validation leakage: {description!r} matches {val_index[key]}")
        if key in official_index:
            hits.append(f"official-train leakage: {description!r} matches {official_index[key]}")
    return hits


def assert_no_leakage(descriptions: list[str], *, val_csv: Path, official_csv: Path) -> None:
    hits = detect_leakage(descriptions, val_csv=val_csv, official_csv=official_csv)
    if hits:
        details = "\n".join(f"- {hit}" for hit in hits)
        raise LeakageError(
            "Refusing to train because paired descriptions leak into held-out files:\n" + details
        )


def missing_ml_packages(mode: str) -> list[str]:
    missing: list[str] = []
    for name in MODE_PACKAGES[mode]:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return missing


def format_missing_ml_message(mode: str, missing: list[str]) -> str:
    packages = ", ".join(missing) if missing else ", ".join(MODE_PACKAGES[mode])
    return (
        f"Cannot start {mode} training because these packages are missing: {packages}.\n"
        + ML_INSTALL_HINT
    )


def find_local_base_model(explicit: str | None, weights_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.extend(
        [
            weights_dir / "text-to-svg",
            weights_dir / "svg-sft",
            weights_dir / "llm",
        ]
    )
    for candidate in candidates:
        if candidate.is_dir() and (
            (candidate / "config.json").exists() or (candidate / "tokenizer.json").exists()
        ):
            return candidate
    return None


def find_local_diffusion_dir(weights_dir: Path) -> Path | None:
    try:
        from picgen.generate.diffusion import find_local_model_dir
    except Exception:  # noqa: BLE001
        return None
    return find_local_model_dir(weights_dir)


def state_path(output_dir: Path) -> Path:
    return output_dir / STATE_FILENAME


def last_checkpoint_dir(output_dir: Path) -> Path:
    return output_dir / LAST_CHECKPOINT_DIRNAME


def load_trainer_state(output_dir: Path) -> dict[str, Any] | None:
    path = state_path(output_dir)
    last = last_checkpoint_dir(output_dir) / STATE_FILENAME
    for candidate in (path, last):
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"checkpoint metadata is not an object: {candidate}")
            return payload
    return None


def write_trainer_state(output_dir: Path, state: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = last_checkpoint_dir(output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(state, indent=2)
    path = state_path(output_dir)
    path.write_text(encoded, encoding="utf-8")
    (checkpoint_dir / STATE_FILENAME).write_text(encoded, encoding="utf-8")
    return path


def validate_pairs_for_mode(
    pairs: list[dict[str, Any]],
    pairs_path: Path,
    mode: str,
) -> None:
    for index, row in enumerate(pairs):
        description = str(row.get("description") or row.get("prompt") or "").strip()
        if not description:
            raise ValueError(f"pair {row.get('id') or index} is missing a description")
        if mode == "svg-sft":
            svg = pair_svg_text(row, pairs_path)
            if not svg.strip():
                raise ValueError(f"pair {row.get('id') or index} is missing SVG for svg-sft")
        if mode == "diffusion-lora":
            image_path = pair_image_path(row, pairs_path)
            svg = ""
            try:
                svg = pair_svg_text(row, pairs_path)
            except FileNotFoundError:
                svg = ""
            if image_path is None or not image_path.exists():
                if not svg.strip():
                    raise ValueError(
                        f"pair {row.get('id') or index} needs image_path or svg_path for diffusion-lora"
                    )


def build_config(args: argparse.Namespace, pairs_path: Path, n_pairs: int) -> dict[str, Any]:
    return {
        "mode": args.mode,
        "pairs_path": str(pairs_path),
        "pairs_sha256": sha256_file(pairs_path) if pairs_path.is_file() else None,
        "n_pairs": n_pairs,
        "output_dir": str(Path(args.output)),
        "epochs": int(args.epochs),
        "max_steps": int(args.max_steps) if args.max_steps is not None else None,
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "seed": int(args.seed),
        "save_every": int(args.save_every),
        "weights_dir": args.weights_dir,
        "base_model": args.base_model,
        "dry_run": bool(args.dry_run),
    }


def initial_state(config: dict[str, Any], *, resumed_from_step: int = 0) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "mode": config["mode"],
        "status": "running",
        "dry_run": config["dry_run"],
        "step": resumed_from_step,
        "epoch": 0,
        "max_steps": config["max_steps"],
        "epochs": config["epochs"],
        "seed": config["seed"],
        "pairs_path": config["pairs_path"],
        "pairs_sha256": config["pairs_sha256"],
        "n_pairs": config["n_pairs"],
        "output_dir": config["output_dir"],
        "resumed_from_step": resumed_from_step,
        "updated_at": utc_now(),
    }


def planned_steps(config: dict[str, Any], n_pairs: int) -> int:
    if config["max_steps"] is not None:
        return max(0, int(config["max_steps"]))
    per_epoch = max(1, (n_pairs + config["batch_size"] - 1) // config["batch_size"])
    return per_epoch * max(1, int(config["epochs"]))


def prepare_resume(
    args: argparse.Namespace,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    existing = load_trainer_state(output_dir)
    if args.resume:
        if existing is None:
            raise FileNotFoundError(
                f"--resume requested but no {STATE_FILENAME} found in {output_dir}"
            )
        if existing.get("mode") and existing["mode"] != config["mode"]:
            raise ValueError(
                f"checkpoint mode {existing['mode']!r} does not match --mode {config['mode']!r}"
            )
        if (
            existing.get("pairs_sha256")
            and config.get("pairs_sha256")
            and existing["pairs_sha256"] != config["pairs_sha256"]
        ):
            raise ValueError("checkpoint pairs_sha256 does not match the current pairs file")
        state = dict(existing)
        state["resumed_from_step"] = int(existing.get("step") or 0)
        state["status"] = "running"
        state["dry_run"] = config["dry_run"]
        state["updated_at"] = utc_now()
        return state
    if existing is not None and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} already contains {STATE_FILENAME}. "
            "Pass --resume to continue or --overwrite to start a new run."
        )
    return initial_state(config)


def run_dry_run(
    *,
    pairs: list[dict[str, Any]],
    config: dict[str, Any],
    state: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    total_steps = planned_steps(config, len(pairs))
    start_step = int(state.get("step") or 0)
    save_every = max(1, int(config["save_every"]))
    batch_size = max(1, int(config["batch_size"]))

    for step in range(start_step, total_steps):
        pair_index = step % len(pairs)
        _ = pairs[pair_index]
        state["step"] = step + 1
        state["epoch"] = (step // max(1, (len(pairs) + batch_size - 1) // batch_size)) + 1
        state["last_pair_id"] = pairs[pair_index].get("id")
        state["updated_at"] = utc_now()
        if state["step"] % save_every == 0 or state["step"] == total_steps:
            write_trainer_state(output_dir, state)

    state["status"] = "completed"
    state["updated_at"] = utc_now()
    write_trainer_state(output_dir, state)
    (output_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return state


def _require_training_prereqs(args: argparse.Namespace, weights_dir: Path) -> None:
    missing = missing_ml_packages(args.mode)
    if missing:
        raise RuntimeError(format_missing_ml_message(args.mode, missing))
    if args.mode == "svg-sft":
        model_dir = find_local_base_model(args.base_model, weights_dir)
        if model_dir is None:
            raise FileNotFoundError(
                "SVG SFT needs a local text model snapshot. "
                "Pass --base-model /path/to/local/model or place weights under "
                f"{weights_dir / 'text-to-svg'}. Training will not download models."
            )
    if args.mode == "diffusion-lora":
        model_dir = find_local_diffusion_dir(weights_dir)
        if model_dir is None:
            raise FileNotFoundError(
                "Diffusion LoRA needs a local diffusers snapshot under "
                f"{weights_dir} (for example weights/sd-turbo). "
                "Download on a networked machine with: python scripts/download_weights.py --model sd-turbo. "
                "Training will not download models."
            )


def run_svg_sft(
    *,
    pairs: list[dict[str, Any]],
    pairs_path: Path,
    config: dict[str, Any],
    state: dict[str, Any],
    output_dir: Path,
    weights_dir: Path,
    base_model: str | None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = find_local_base_model(base_model, weights_dir)
    if model_dir is None:
        raise FileNotFoundError("local SVG SFT base model not found")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))

    total_steps = planned_steps(config, len(pairs))
    start_step = int(state.get("step") or 0)
    save_every = max(1, int(config["save_every"]))
    torch.manual_seed(int(config["seed"]))

    for step in range(start_step, total_steps):
        row = pairs[step % len(pairs)]
        description = str(row.get("description") or "")
        svg = pair_svg_text(row, pairs_path)
        text = f"Description: {description}\nSVG: {svg}"
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        outputs = model(**encoded, labels=encoded["input_ids"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        state["step"] = step + 1
        state["epoch"] = (step // max(1, len(pairs))) + 1
        state["last_loss"] = float(loss.detach().cpu())
        state["last_pair_id"] = row.get("id")
        state["updated_at"] = utc_now()
        if state["step"] % save_every == 0 or state["step"] == total_steps:
            model.save_pretrained(last_checkpoint_dir(output_dir))
            tokenizer.save_pretrained(last_checkpoint_dir(output_dir))
            write_trainer_state(output_dir, state)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    state["status"] = "completed"
    state["updated_at"] = utc_now()
    write_trainer_state(output_dir, state)
    return state


def run_diffusion_lora(
    *,
    pairs: list[dict[str, Any]],
    pairs_path: Path,
    config: dict[str, Any],
    state: dict[str, Any],
    output_dir: Path,
    weights_dir: Path,
) -> dict[str, Any]:
    import torch
    from diffusers import DiffusionPipeline
    from PIL import Image

    model_dir = find_local_diffusion_dir(weights_dir)
    if model_dir is None:
        raise FileNotFoundError("local diffusion weights not found")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = DiffusionPipeline.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
    unet = pipe.unet
    unet.train()
    optimizer = torch.optim.AdamW(unet.parameters(), lr=float(config["learning_rate"]))
    noise_scheduler = pipe.scheduler

    total_steps = planned_steps(config, len(pairs))
    start_step = int(state.get("step") or 0)
    save_every = max(1, int(config["save_every"]))
    torch.manual_seed(int(config["seed"]))

    for step in range(start_step, total_steps):
        row = pairs[step % len(pairs)]
        description = str(row.get("description") or "")
        image_path = pair_image_path(row, pairs_path)
        if image_path is not None and image_path.exists():
            image = Image.open(image_path).convert("RGB").resize((384, 384))
        else:
            from picgen.svg.render import svg_to_png

            svg = pair_svg_text(row, pairs_path)
            image = svg_to_png(svg, width=384, height=384)

        pixel_values = pipe.image_processor.preprocess(image).to(device=device, dtype=dtype)
        latents = pipe.vae.encode(pixel_values).latent_dist.sample()
        latents = latents * pipe.vae.config.scaling_factor
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0,
            noise_scheduler.config.num_train_timesteps,
            (latents.shape[0],),
            device=device,
        ).long()
        noisy = noise_scheduler.add_noise(latents, noise, timesteps)
        prompt_embeds = pipe.encode_prompt(
            description,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )[0]
        model_pred = unet(noisy, timesteps, encoder_hidden_states=prompt_embeds).sample
        loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        state["step"] = step + 1
        state["epoch"] = (step // max(1, len(pairs))) + 1
        state["last_loss"] = float(loss.detach().cpu())
        state["last_pair_id"] = row.get("id")
        state["updated_at"] = utc_now()
        if state["step"] % save_every == 0 or state["step"] == total_steps:
            unet.save_pretrained(last_checkpoint_dir(output_dir) / "unet")
            write_trainer_state(output_dir, state)

    unet.save_pretrained(output_dir / "unet")
    state["status"] = "completed"
    state["updated_at"] = utc_now()
    write_trainer_state(output_dir, state)
    return state


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Picgen models from paired data, with --resume and --dry-run."
    )
    parser.add_argument(
        "--pairs",
        default=str(DEFAULT_PAIRS),
        help="pairs.jsonl, pairs.csv, or a directory produced by build_train_pairs.py",
    )
    parser.add_argument(
        "--mode",
        default="svg-sft",
        choices=["svg-sft", "diffusion-lora"],
        help="Training mode: SVG supervised fine-tuning or diffusion LoRA",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Checkpoint directory (default: weights/trained/)",
    )
    parser.add_argument("--val-descriptions", default=str(DEFAULT_VAL_DESCRIPTIONS))
    parser.add_argument("--official-train", default=str(DEFAULT_OFFICIAL_TRAIN))
    parser.add_argument("--weights-dir", default=str(ROOT / "weights"))
    parser.add_argument("--base-model", default=None, help="Local causal LM directory for svg-sft")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Resume from trainer_state.json")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start a new run even if checkpoint metadata already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data, leakage, config, and checkpoint metadata without loading models",
    )
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    pairs_path = resolve_pairs_path(Path(args.pairs))
    pairs = load_pairs(pairs_path)
    val_csv = resolve_existing(Path(args.val_descriptions))
    official_csv = resolve_existing(Path(args.official_train))
    descriptions = [str(row.get("description") or row.get("prompt") or "") for row in pairs]
    assert_no_leakage(descriptions, val_csv=val_csv, official_csv=official_csv)
    validate_pairs_for_mode(pairs, pairs_path, args.mode)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(args, pairs_path, len(pairs))
    state = prepare_resume(args, config, output_dir)
    write_trainer_state(output_dir, state)
    (output_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2), encoding="utf-8")

    if args.dry_run:
        return run_dry_run(pairs=pairs, config=config, state=state, output_dir=output_dir)

    weights_dir = Path(args.weights_dir).expanduser()
    _require_training_prereqs(args, weights_dir)
    if args.mode == "svg-sft":
        state = run_svg_sft(
            pairs=pairs,
            pairs_path=pairs_path,
            config=config,
            state=state,
            output_dir=output_dir,
            weights_dir=weights_dir,
            base_model=args.base_model,
        )
    else:
        state = run_diffusion_lora(
            pairs=pairs,
            pairs_path=pairs_path,
            config=config,
            state=state,
            output_dir=output_dir,
            weights_dir=weights_dir,
        )
    (output_dir / CONFIG_FILENAME).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return state


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        state = train(args)
    except LeakageError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"train.py failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": state.get("status"),
                "mode": state.get("mode"),
                "step": state.get("step"),
                "dry_run": state.get("dry_run"),
                "output_dir": state.get("output_dir"),
                "resumed_from_step": state.get("resumed_from_step"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
