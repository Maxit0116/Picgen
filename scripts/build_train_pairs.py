#!/usr/bin/env python3
"""Build description–SVG / description–image training pairs with license tracing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from picgen.model import Model  # noqa: E402
from picgen.runtime.offline import enable_offline_mode  # noqa: E402
from picgen.svg.constraints import SVGConstraints  # noqa: E402
from picgen.svg.render import svg_to_png  # noqa: E402
from picgen.svg.sanitize import ensure_valid_svg  # noqa: E402

DEFAULT_DESCRIPTIONS = ROOT / "data" / "train" / "descriptions.csv"
DEFAULT_VAL_DESCRIPTIONS = ROOT / "data" / "val" / "descriptions.csv"
DEFAULT_OFFICIAL_TRAIN = ROOT / "data" / "official" / "train.csv"
DEFAULT_OUTPUT = ROOT / "data" / "train" / "pairs"

MAX_DESCRIPTION_LEN = 200
MAX_SVG_BYTES = 10_000
TOKEN_RE = re.compile(r"[A-Za-z]+")
BANNED_TOKENS = (
    "man",
    "woman",
    "person",
    "people",
    "he",
    "she",
    "his",
    "her",
    "boy",
    "girl",
    "child",
    "human",
    "brand",
    "trademark",
    "copyright",
)
BRAND_PLACEHOLDERS = (
    "acme",
    "brandx",
    "brandname",
    "companyx",
    "fakeco",
    "samplebrand",
    "placeholder",
    "lorem",
    "ipsum",
)

FILTER_RULES = (
    "reject empty descriptions",
    "reject descriptions longer than 200 characters",
    "reject descriptions containing people, brand, or trademark tokens",
    "drop duplicate descriptions inside the training CSV",
    "reject any description that matches data/val/descriptions.csv (validation leakage)",
    "reject any description that matches data/official/train.csv (official-sample leakage)",
    "keep only SVG that passes the competition allowlist and 10,000-byte limit",
    "drop pairs whose SVG cannot be rendered when an image pair is requested",
)

LICENSE_CATALOG = {
    "self_built_descriptions": {
        "name": "Picgen self-built training descriptions",
        "license": "original-work",
        "notes": (
            "Descriptions in data/train/descriptions.csv were written for this project. "
            "They are not copied from the official Kaggle train file or the validation set."
        ),
    },
    "official_kaggle_descriptions": {
        "name": "Kaggle Drawing with LLMs official train.csv",
        "license": "Kaggle competition dataset terms",
        "notes": "Official 15-row sample. Used only as a leakage reference unless the user points --descriptions at it.",
    },
    "template_backend": {
        "name": "Picgen TemplateBackend synthetic SVG",
        "license": "generated-locally",
        "notes": "SVG produced offline by src/picgen/generate/template.py. No third-party artwork.",
    },
    "diffusion_backend": {
        "name": "Local diffusion + vectorize synthetic pairs",
        "license": "base-model-license-applies",
        "notes": (
            "Images/SVG generated from locally mounted diffusion weights. "
            "The base model license (for example CreativeML Open RAIL-M or the Stability AI Community License) still applies. "
            "Weights are never downloaded by this script."
        ),
    },
    "imported_pairs": {
        "name": "User-imported paired samples",
        "license": "user-declared",
        "notes": "Imported SVG/image files keep the license string supplied with --import-license.",
    },
    "rendered_png": {
        "name": "cairosvg rasterization of paired SVG",
        "license": "derived-from-paired-svg",
        "notes": "PNG files are rendered locally from the paired SVG with cairosvg.",
    },
}


class LeakageError(ValueError):
    """Raised when training descriptions overlap validation or official samples."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def banned_hits(text: str) -> list[str]:
    tokens = tokenize(text)
    hits = [tok for tok in tokens if tok in BANNED_TOKENS or tok in BRAND_PLACEHOLDERS]
    for marker in ("®", "™", "©", "[brand]", "{brand}", "<brand>"):
        if marker in text.lower() or marker in text:
            hits.append(marker)
    return hits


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
            try:
                item = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object")
            rows.append(item)
    return rows


def description_index(rows: Iterable[dict[str, str]], label: str) -> dict[str, str]:
    index: dict[str, str] = {}
    for row in rows:
        description = row.get("description") or row.get("prompt") or ""
        key = normalize_text(description)
        if not key:
            continue
        index.setdefault(key, f"{label}:{row.get('id') or description}")
    return index


def detect_leakage(
    descriptions: Iterable[str],
    *,
    val_csv: Path,
    official_csv: Path,
) -> list[str]:
    """Return human-readable leakage hits against val and official train files."""
    missing = [str(path) for path in (val_csv, official_csv) if not path.exists()]
    if missing:
        raise FileNotFoundError("Leakage reference file(s) missing: " + ", ".join(missing))

    val_index = description_index(load_csv(val_csv), "val")
    official_index = description_index(load_csv(official_csv), "official")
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


def assert_no_leakage(
    descriptions: Iterable[str],
    *,
    val_csv: Path,
    official_csv: Path,
) -> None:
    hits = detect_leakage(descriptions, val_csv=val_csv, official_csv=official_csv)
    if hits:
        details = "\n".join(f"- {hit}" for hit in hits)
        raise LeakageError(
            "Refusing to build training pairs because descriptions leak into held-out files:\n"
            + details
        )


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


def filter_description(description: str) -> str | None:
    text = description.strip()
    if not text:
        return "empty description"
    if len(text) > MAX_DESCRIPTION_LEN:
        return f"description length {len(text)} exceeds {MAX_DESCRIPTION_LEN}"
    hits = banned_hits(text)
    if hits:
        return "banned tokens: " + ", ".join(hits)
    return None


def _read_svg_from_import(row: dict[str, Any], import_root: Path | None) -> str:
    if row.get("svg"):
        return str(row["svg"])
    svg_path = row.get("svg_path") or row.get("svg_file")
    if not svg_path:
        return ""
    path = Path(str(svg_path))
    if not path.is_absolute() and import_root is not None:
        path = import_root / path
    if not path.exists():
        raise FileNotFoundError(f"imported SVG not found: {path}")
    return path.read_text(encoding="utf-8")


def _read_image_from_import(row: dict[str, Any], import_root: Path | None) -> Path | None:
    image_path = row.get("image_path") or row.get("image") or row.get("png_path")
    if not image_path:
        return None
    path = Path(str(image_path))
    if not path.is_absolute() and import_root is not None:
        path = import_root / path
    if not path.exists():
        raise FileNotFoundError(f"imported image not found: {path}")
    return path


def load_imported_pairs(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        manifest = path / "pairs.jsonl"
        csv_path = path / "pairs.csv"
        if manifest.exists():
            return load_jsonl(manifest)
        if csv_path.exists():
            return load_csv(csv_path)
        rows: list[dict[str, Any]] = []
        for svg_file in sorted(path.glob("*.svg")):
            rows.append({"id": svg_file.stem, "svg_path": str(svg_file)})
        if not rows:
            raise FileNotFoundError(f"no pairs.jsonl, pairs.csv, or *.svg files in {path}")
        return rows
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    raise ValueError(f"unsupported import path: {path}")


def generate_svg_for_description(
    description: str,
    *,
    backend: str,
    weights_dir: str | None,
    seed: int,
) -> tuple[str, Any | None]:
    """Return (svg, optional PIL image). Image is set for the diffusion backend."""
    if backend == "template":
        model = Model(backend="template", timeout_seconds=30, seed=seed)
        return ensure_valid_svg(model.predict(description)), None
    if backend == "diffusion":
        from picgen.generate.diffusion import DiffusionBackend
        from picgen.vectorize import image_to_svg

        diffusion = DiffusionBackend(weights_dir=weights_dir, seed=seed, candidates=1)
        image = diffusion.generate(description)
        svg = ensure_valid_svg(image_to_svg(image))
        return svg, image
    raise ValueError(f"unknown backend: {backend}")


def write_pairs_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_pairs_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "description",
        "category",
        "pair_type",
        "svg_path",
        "image_path",
        "source",
        "license",
        "svg_bytes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def build_manifest(
    *,
    descriptions_csv: Path,
    val_csv: Path,
    official_csv: Path,
    output_dir: Path,
    pair_type: str,
    backend: str,
    source_mode: str,
    import_license: str,
    accepted: list[dict[str, Any]],
    filtered: list[dict[str, str]],
    input_count: int,
) -> dict[str, Any]:
    licenses = [LICENSE_CATALOG["self_built_descriptions"]]
    if source_mode == "generate":
        licenses.append(
            LICENSE_CATALOG["template_backend"]
            if backend == "template"
            else LICENSE_CATALOG["diffusion_backend"]
        )
    else:
        imported = dict(LICENSE_CATALOG["imported_pairs"])
        imported["license"] = import_license or imported["license"]
        licenses.append(imported)
    if pair_type in {"image", "both"}:
        licenses.append(LICENSE_CATALOG["rendered_png"])

    sources = [
        {
            "path": str(descriptions_csv),
            "role": "training descriptions",
            "sha256": sha256_file(descriptions_csv) if descriptions_csv.exists() else None,
            "license": LICENSE_CATALOG["self_built_descriptions"]["license"],
        },
        {
            "path": str(val_csv),
            "role": "validation leakage reference",
            "sha256": sha256_file(val_csv) if val_csv.exists() else None,
        },
        {
            "path": str(official_csv),
            "role": "official train leakage reference",
            "sha256": sha256_file(official_csv) if official_csv.exists() else None,
            "license": LICENSE_CATALOG["official_kaggle_descriptions"]["license"],
        },
    ]
    return {
        "schema_version": 1,
        "created_at": utc_now(),
        "output_dir": str(output_dir),
        "pair_type": pair_type,
        "source_mode": source_mode,
        "backend": backend if source_mode == "generate" else None,
        "sources": sources,
        "counts": {
            "input_descriptions": input_count,
            "accepted_pairs": len(accepted),
            "filtered": len(filtered),
            "svg_pairs": sum(1 for row in accepted if row.get("svg_path")),
            "image_pairs": sum(1 for row in accepted if row.get("image_path")),
        },
        "filter_rules": list(FILTER_RULES),
        "filtered_items": filtered,
        "licenses": licenses,
        "leakage_check": {
            "val_descriptions": str(val_csv),
            "official_train": str(official_csv),
            "status": "passed",
            "overlaps": [],
        },
        "files": {
            "pairs_jsonl": "pairs.jsonl",
            "pairs_csv": "pairs.csv",
            "svg_dir": "svg",
            "image_dir": "images" if pair_type in {"image", "both"} else None,
        },
    }


def build_pairs(args: argparse.Namespace) -> dict[str, Any]:
    enable_offline_mode()
    descriptions_csv = resolve_existing(Path(args.descriptions))
    val_csv = resolve_existing(Path(args.val_descriptions))
    official_csv = resolve_existing(Path(args.official_train))
    output_dir = Path(args.output)
    if not descriptions_csv.exists():
        raise FileNotFoundError(f"descriptions CSV not found: {descriptions_csv}")

    desc_rows = load_csv(descriptions_csv)
    if args.limit is not None:
        desc_rows = desc_rows[: max(0, int(args.limit))]
    if not desc_rows:
        raise ValueError(f"no description rows in {descriptions_csv}")

    descriptions = [row.get("description") or row.get("prompt") or "" for row in desc_rows]
    assert_no_leakage(descriptions, val_csv=val_csv, official_csv=official_csv)

    imported_by_id: dict[str, dict[str, Any]] = {}
    imported_by_desc: dict[str, dict[str, Any]] = {}
    import_root: Path | None = None
    source_mode = "import" if args.import_pairs else "generate"
    if args.import_pairs:
        import_path = resolve_existing(Path(args.import_pairs))
        import_root = import_path if import_path.is_dir() else import_path.parent
        imported_rows = load_imported_pairs(import_path)
        imported_descriptions = [
            str(row.get("description") or row.get("prompt") or "") for row in imported_rows
        ]
        nonempty_imported = [text for text in imported_descriptions if text.strip()]
        if nonempty_imported:
            assert_no_leakage(nonempty_imported, val_csv=val_csv, official_csv=official_csv)
        for row in imported_rows:
            item_id = str(row.get("id") or "").strip()
            if item_id:
                imported_by_id[item_id] = row
            key = normalize_text(str(row.get("description") or row.get("prompt") or ""))
            if key:
                imported_by_desc[key] = row

    constraints = SVGConstraints()
    svg_dir = output_dir / "svg"
    image_dir = output_dir / "images"
    svg_dir.mkdir(parents=True, exist_ok=True)
    if args.pair_type in {"image", "both"}:
        image_dir.mkdir(parents=True, exist_ok=True)

    accepted: list[dict[str, Any]] = []
    filtered: list[dict[str, str]] = []
    seen_desc: set[str] = set()
    pair_license = (
        args.import_license
        if source_mode == "import"
        else (
            LICENSE_CATALOG["template_backend"]["license"]
            if args.backend == "template"
            else LICENSE_CATALOG["diffusion_backend"]["license"]
        )
    )

    for index, row in enumerate(desc_rows):
        item_id = (row.get("id") or f"train{index + 1:04d}").strip()
        description = (row.get("description") or row.get("prompt") or "").strip()
        category = (row.get("category") or "").strip()
        reason = filter_description(description)
        key = normalize_text(description)
        if reason:
            filtered.append({"id": item_id, "description": description, "reason": reason})
            continue
        if key in seen_desc:
            filtered.append(
                {"id": item_id, "description": description, "reason": "duplicate description"}
            )
            continue
        seen_desc.add(key)

        image_obj = None
        imported_image: Path | None = None
        try:
            if source_mode == "import":
                imported = imported_by_id.get(item_id) or imported_by_desc.get(key)
                if imported is None:
                    filtered.append(
                        {
                            "id": item_id,
                            "description": description,
                            "reason": "no imported pair for this id/description",
                        }
                    )
                    continue
                svg = _read_svg_from_import(imported, import_root)
                imported_image = _read_image_from_import(imported, import_root)
            else:
                svg, image_obj = generate_svg_for_description(
                    description,
                    backend=args.backend,
                    weights_dir=args.weights_dir,
                    seed=args.seed,
                )
        except Exception as exc:  # noqa: BLE001 - record and continue filtering
            filtered.append(
                {"id": item_id, "description": description, "reason": f"generation failed: {exc}"}
            )
            continue

        svg = ensure_valid_svg(svg)
        encoded = svg.encode("utf-8")
        if not constraints.is_valid(svg) or len(encoded) > MAX_SVG_BYTES:
            filtered.append(
                {
                    "id": item_id,
                    "description": description,
                    "reason": "SVG failed constraint or byte-limit checks",
                }
            )
            continue

        svg_path = svg_dir / f"{item_id}.svg"
        svg_path.write_text(svg, encoding="utf-8")
        image_rel = ""
        if args.pair_type in {"image", "both"}:
            image_path = image_dir / f"{item_id}.png"
            try:
                if imported_image is not None:
                    image_path.write_bytes(imported_image.read_bytes())
                elif image_obj is not None:
                    image_obj.convert("RGB").save(image_path)
                else:
                    svg_to_png(svg, output_path=image_path)
            except Exception as exc:  # noqa: BLE001
                filtered.append(
                    {
                        "id": item_id,
                        "description": description,
                        "reason": f"image render failed: {exc}",
                    }
                )
                svg_path.unlink(missing_ok=True)
                continue
            image_rel = str(Path("images") / f"{item_id}.png")

        accepted.append(
            {
                "id": item_id,
                "description": description,
                "category": category,
                "pair_type": args.pair_type,
                "svg": svg if args.inline_svg else "",
                "svg_path": str(Path("svg") / f"{item_id}.svg"),
                "image_path": image_rel,
                "source": source_mode if source_mode == "import" else args.backend,
                "license": pair_license,
                "svg_bytes": len(encoded),
            }
        )

    if not accepted:
        raise RuntimeError("no training pairs survived filtering; nothing written")

    jsonl_rows = []
    for row in accepted:
        payload = dict(row)
        if not args.inline_svg:
            payload.pop("svg", None)
        jsonl_rows.append(payload)

    write_pairs_jsonl(output_dir / "pairs.jsonl", jsonl_rows)
    write_pairs_csv(output_dir / "pairs.csv", accepted)
    manifest = build_manifest(
        descriptions_csv=descriptions_csv,
        val_csv=val_csv,
        official_csv=official_csv,
        output_dir=output_dir,
        pair_type=args.pair_type,
        backend=args.backend,
        source_mode=source_mode,
        import_license=args.import_license,
        accepted=accepted,
        filtered=filtered,
        input_count=len(desc_rows),
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-checked description–SVG/image training pairs and a license manifest."
    )
    parser.add_argument(
        "--descriptions",
        default=str(DEFAULT_DESCRIPTIONS),
        help="CSV with id,description[,category] (default: data/train/descriptions.csv)",
    )
    parser.add_argument(
        "--val-descriptions",
        default=str(DEFAULT_VAL_DESCRIPTIONS),
        help="Validation CSV used for leakage checks",
    )
    parser.add_argument(
        "--official-train",
        default=str(DEFAULT_OFFICIAL_TRAIN),
        help="Official train CSV used for leakage checks",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Directory for pairs and manifest.json")
    parser.add_argument(
        "--pair-type",
        default="both",
        choices=["svg", "image", "both"],
        help="Write description–SVG pairs, description–image pairs, or both",
    )
    parser.add_argument(
        "--backend",
        default="template",
        choices=["template", "diffusion"],
        help="Local generator used when synthesizing pairs",
    )
    parser.add_argument("--weights-dir", default=None, help="Local diffusion weights directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on input rows")
    parser.add_argument(
        "--import-pairs",
        default=None,
        help="Existing JSONL/CSV/directory of paired samples to import instead of generating",
    )
    parser.add_argument(
        "--import-license",
        default="user-declared",
        help="License string recorded for imported pairs",
    )
    parser.add_argument(
        "--inline-svg",
        action="store_true",
        help="Also store the SVG string inside pairs.jsonl",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = build_pairs(args)
    except LeakageError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"build_train_pairs failed: {exc}", file=sys.stderr)
        return 1

    counts = manifest["counts"]
    print(
        "built training pairs: "
        f"accepted={counts['accepted_pairs']} filtered={counts['filtered']} "
        f"output={manifest['output_dir']}"
    )
    print(f"manifest: {Path(manifest['output_dir']) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
