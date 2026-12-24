"""Discover a mounted Kaggle PaliGemma 2 10B snapshot and link it into the weights root."""

from __future__ import annotations

import json
from pathlib import Path

PALIGEMMA_INSTANCE = "paligemma2-10b-mix-448"
PALIGEMMA_LINK_NAME = "paligemma2-10b-mix-448"
DEFAULT_KAGGLE_INPUT = Path("/kaggle/input")

# Kaggle has used both the nested Models layout and the older flat mount.
KNOWN_MOUNT_SUFFIXES = (
    f"models/google/paligemma-2/transformers/{PALIGEMMA_INSTANCE}/1",
    f"models/google/paligemma-2/Transformers/{PALIGEMMA_INSTANCE}/1",
    f"paligemma-2/transformers/{PALIGEMMA_INSTANCE}/1",
    f"paligemma-2/Transformers/{PALIGEMMA_INSTANCE}/1",
    f"models/google/paligemma-2/transformers/{PALIGEMMA_INSTANCE}",
    f"paligemma-2/transformers/{PALIGEMMA_INSTANCE}",
    f"google/paligemma-2/transformers/{PALIGEMMA_INSTANCE}/1",
    f"google/paligemma-2/transformers/{PALIGEMMA_INSTANCE}",
    PALIGEMMA_INSTANCE,
    "paligemma-2-10b-mix-448",
    "paligemma2",
    "paligemma",
)


def looks_like_paligemma_snapshot(path: Path) -> bool:
    """Return True when ``path`` is a local PaliGemma snapshot directory."""
    if not path.is_dir():
        return False
    config_path = path / "config.json"
    if not config_path.is_file():
        return False
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
    if not has_weights:
        return False
    if "paligemma" in str(path).lower():
        return True
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    model_type = str(payload.get("model_type") or "").lower()
    architectures = " ".join(str(item) for item in (payload.get("architectures") or [])).lower()
    return "paligemma" in model_type or "paligemma" in architectures


def _preference_key(path: Path) -> tuple[int, int, str]:
    text = str(path).lower()
    mix_rank = 0 if PALIGEMMA_INSTANCE in text else 1
    models_rank = 0 if "/models/" in text.replace("\\", "/") else 1
    return (mix_rank, models_rank, text)


def discover_paligemma_under(root: str | Path | None) -> Path | None:
    """Find a PaliGemma snapshot under ``root``, including nested Kaggle mounts."""
    if root is None:
        return None
    base = Path(root).expanduser()
    if not base.exists():
        return None
    if looks_like_paligemma_snapshot(base):
        return base.resolve()
    for suffix in KNOWN_MOUNT_SUFFIXES:
        candidate = base / suffix
        if looks_like_paligemma_snapshot(candidate):
            return candidate.resolve()
    matches: list[Path] = []
    try:
        config_files = base.rglob("config.json")
    except OSError:
        return None
    for config_path in config_files:
        parent = config_path.parent
        if looks_like_paligemma_snapshot(parent):
            matches.append(parent)
    if not matches:
        return None
    matches.sort(key=_preference_key)
    return matches[0].resolve()


def discover_mounted_paligemma(
    *roots: str | Path | None,
    kaggle_input: str | Path | None = DEFAULT_KAGGLE_INPUT,
) -> Path | None:
    """Search weights roots and ``/kaggle/input`` for the official scorer."""
    search_roots: list[Path] = []
    seen: set[Path] = set()
    for raw in (*roots, kaggle_input):
        if raw is None:
            continue
        path = Path(raw).expanduser()
        marker = path.resolve() if path.exists() else path
        if marker in seen:
            continue
        seen.add(marker)
        search_roots.append(path)
    for root in search_roots:
        found = discover_paligemma_under(root)
        if found is not None:
            return found
    return None


def list_input_directories(root: str | Path, max_depth: int = 6) -> list[str]:
    """Return directory paths under ``root`` for missing-model diagnostics."""
    base = Path(root)
    found: list[str] = []
    if not base.is_dir():
        return found

    def _walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            children = sorted(
                (child for child in path.iterdir() if child.is_dir()),
                key=lambda child: child.name.lower(),
            )
        except OSError:
            return
        for child in children:
            found.append(str(child))
            _walk(child, depth + 1)

    _walk(base, 1)
    return found


def link_paligemma_into_weights(model_dir: str | Path, weights_dir: str | Path) -> Path:
    """Symlink ``model_dir`` to ``weights_dir/paligemma2-10b-mix-448``."""
    destination_root = Path(weights_dir)
    destination_root.mkdir(parents=True, exist_ok=True)
    link = destination_root / PALIGEMMA_LINK_NAME
    source = Path(model_dir).expanduser().resolve()
    if link.is_symlink() or link.exists():
        try:
            already_linked = link.resolve() == source
        except OSError:
            already_linked = False
        if already_linked:
            print("PaliGemma already available at", link)
            return link
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir() and not link.is_symlink():
            print("Leaving existing PaliGemma directory:", link)
            return link
    if not link.exists():
        link.symlink_to(source, target_is_directory=True)
        print("Symlinked", source, "->", link)
    return link


def ensure_kaggle_paligemma(
    weights_dir: str | Path,
    kaggle_input: str | Path | None = DEFAULT_KAGGLE_INPUT,
) -> Path:
    """Find the mounted scorer, symlink it, or fail before generation."""
    input_root = Path(kaggle_input) if kaggle_input is not None else DEFAULT_KAGGLE_INPUT
    found = discover_mounted_paligemma(weights_dir, kaggle_input=input_root)
    print("official paligemma2-10b-mix-448/1 present:", found is not None)
    if found is not None:
        print("mounted PaliGemma path:", found)
        linked = link_paligemma_into_weights(found, weights_dir)
        if looks_like_paligemma_snapshot(linked) or looks_like_paligemma_snapshot(linked.resolve()):
            return linked
        print("PaliGemma link exists but is incomplete:", linked)
    print("Mounted PaliGemma 2 10B is missing; aborting before generation.")
    print(f"Directories under {input_root}:")
    directories = list_input_directories(input_root)
    if not input_root.exists():
        print(f"  {input_root} is not mounted")
    elif not directories:
        print("  (none)")
    else:
        for directory in directories:
            print(" ", directory)
    raise SystemExit(
        "Mounted PaliGemma 2 10B model is missing; aborting before generation."
    )
