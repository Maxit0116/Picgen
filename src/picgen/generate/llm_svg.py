"""Offline local LLM backend that asks a causal LM to emit SVG."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from picgen.generate.prompts import build_negative_prompt, build_prompt, classify_category
from picgen.generate.template import TemplateBackend
from picgen.runtime.device import detect_device
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg, sanitize_svg
from picgen.vectorize.vtracer_backend import extract_svg_fragment, finalize_svg, trim_svg_to_budget

LOGGER = logging.getLogger("picgen.generate.llm_svg")

PREFERRED_LLM_DIRS: tuple[str, ...] = (
    "gemma-2-2b-it",
    "gemma-2-9b-it",
    "gemma-2-2b",
    "gemma-2-9b",
    "gemma-2",
    "gemma2",
    "gemma",
    "qwen2.5-7b-instruct",
    "qwen2.5",
    "qwen2",
    "qwen",
    "llama-3.1-8b-instruct",
    "llama-3",
    "llama3",
    "llama",
)

_LLM_NAME_HINTS = ("gemma", "qwen", "llama", "mistral", "phi")
_LLM_NAME_BLOCKLIST = (
    "paligemma",
    "clip",
    "aesthetic",
    "sd-turbo",
    "sdxl",
    "ssd-1b",
    "ssd_1b",
)
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
)
_WEIGHT_GLOBS = (
    "*.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
_SVG_BLOCK_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:svg|xml)?\s*([\s\S]*?)```", re.IGNORECASE)
_ESCAPED_SVG_RE = re.compile(r"&lt;svg\b[\s\S]*?&lt;/svg&gt;", re.IGNORECASE)
_JSON_SVG_RE = re.compile(
    r"""["'](?:svg|svg_code|markup)["']\s*:\s*["'](<svg\b[\s\S]*?</svg>)["']""",
    re.IGNORECASE,
)

ML_INSTALL_HINT = (
    "Local LLM SVG generation requires transformers and torch. "
    "Install ML extras with: pip install -r requirements-ml.txt"
)
DEFAULT_MAX_NEW_TOKENS = 768
BYTE_BUDGET = 9500
HARD_MAX_BYTES = 10000
CANVAS_SIZE = 384

_COLOR_WORDS: dict[str, str] = {
    "red": "#d64545",
    "orange": "#e07a3d",
    "yellow": "#e2c044",
    "green": "#3f8f5a",
    "blue": "#3d6fb6",
    "purple": "#7a4ea3",
    "pink": "#d978a0",
    "black": "#222222",
    "white": "#f7f4ee",
    "gray": "#8a8f98",
    "grey": "#8a8f98",
    "brown": "#8a5a3b",
    "gold": "#c6a15b",
    "silver": "#c0c5ce",
    "navy": "#243656",
    "teal": "#2f7f7a",
    "maroon": "#7a2e3a",
    "crimson": "#b4233a",
    "azure": "#3d8fd1",
    "khaki": "#b7a36a",
    "magenta": "#c43d8d",
    "burgundy": "#7c2d3a",
    "bronze": "#b08d57",
    "cyan": "#3cb8b8",
    "ivory": "#f3ead7",
    "cream": "#f4efe6",
    "charcoal": "#2c3138",
    "indigo": "#3b3f8c",
    "amber": "#d4922a",
    "coral": "#e07a6a",
    "mint": "#7dcaa5",
    "lilac": "#b48ad4",
    "ochre": "#c4923a",
    "sage": "#8aa37a",
    "copper": "#b56a3c",
    "pearl": "#efe8dc",
    "saffron": "#e0a325",
    "emerald": "#2f9d6a",
    "violet": "#7b4bb3",
    "rose": "#d46a86",
    "lime": "#8fbf3a",
    "rust": "#b5522a",
    "sand": "#e4d2a8",
}

_HARMONIOUS_PALETTES: tuple[tuple[str, str, str, str], ...] = (
    ("#f4efe6", "#243656", "#d96c4f", "#2f7f7a"),
    ("#1b2433", "#e2c044", "#3d8fd1", "#f4efe6"),
    ("#f7f1de", "#7a4ea3", "#c6a15b", "#2f5d50"),
    ("#eef3f8", "#b4233a", "#243656", "#c0c5ce"),
    ("#2c3138", "#d4922a", "#7dcaa5", "#f3ead7"),
    ("#f4efe6", "#3b3f8c", "#e07a6a", "#8aa37a"),
    ("#efe8dc", "#b56a3c", "#3d6fb6", "#222222"),
    ("#10182a", "#c43d8d", "#3cb8b8", "#e2c044"),
)

_GEOMETRIC_KEYWORDS = (
    "abstract",
    "geometric",
    "minimalist",
    "minimal",
    "shapes",
    "shape",
    "pattern",
    "grid",
    "spiral",
    "concentric",
    "lattice",
    "polygon",
    "rectangles",
    "rectangle",
    "circles",
    "circle",
    "triangles",
    "triangle",
    "hexagons",
    "hexagon",
    "diamonds",
    "diamond",
    "crescents",
    "crescent",
    "trapezoids",
    "trapezoid",
    "pyramids",
    "pyramid",
    "cubes",
    "cube",
    "rings",
    "dots",
    "chevrons",
    "shards",
    "checker",
    "checkered",
)

_ROUTE_CATEGORIES = {"abstract"}


def transformers_available() -> bool:
    """Return True when transformers and torch can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _name_blocked(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in _LLM_NAME_BLOCKLIST)


def _name_looks_like_llm(name: str) -> bool:
    lowered = name.lower()
    if _name_blocked(lowered):
        return False
    return any(token in lowered for token in _LLM_NAME_HINTS)


def _has_weight_files(path: Path) -> bool:
    for pattern in _WEIGHT_GLOBS:
        if any(path.glob(pattern)):
            return True
    return False


def is_local_llm_dir(path: Path) -> bool:
    """Return True when a folder looks like a local causal LM snapshot."""
    if not path.is_dir():
        return False
    if (path / "model_index.json").is_file():
        return False
    if not (path / "config.json").is_file():
        return False
    has_tokenizer = any((path / name).is_file() for name in _TOKENIZER_FILES)
    return has_tokenizer and _has_weight_files(path)


def find_local_llm_dir(weights_root: Path) -> Path | None:
    """Find a local Gemma / Qwen / Llama snapshot. Never downloads."""
    root = Path(weights_root)
    if is_local_llm_dir(root) and not _name_blocked(root.name):
        return root
    if not root.is_dir():
        return None

    for name in PREFERRED_LLM_DIRS:
        candidate = root / name
        if is_local_llm_dir(candidate):
            return candidate

    for child in sorted(root.iterdir()):
        if child.is_dir() and _name_looks_like_llm(child.name) and is_local_llm_dir(child):
            return child
    return None


def llm_svg_available(weights_dir: str | Path | None = None) -> bool:
    """Availability check: local weights exist and transformers/torch import."""
    if not transformers_available():
        return False
    return find_local_llm_dir(resolve_weights_dir(weights_dir)) is not None


def _unescape_svg_markup(text: str) -> str:
    return (
        text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&amp;", "&")
    )


def _complete_svg_blocks(text: str) -> list[str]:
    return [match.group(0).strip() for match in _SVG_BLOCK_RE.finditer(text)]


def _json_svg_candidates(text: str) -> list[str]:
    stripped = text.strip()
    payloads: list[Any] = []
    if stripped[:1] in "{[":
        try:
            payloads.append(json.loads(stripped))
        except json.JSONDecodeError:
            pass
    found: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            found.extend(_complete_svg_blocks(node.replace('\\"', '"')))
        elif isinstance(node, dict):
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for value in node:
                _walk(value)

    for payload in payloads:
        _walk(payload)
    return found


def extract_svg_from_text(text: str) -> str | None:
    """Extract a complete <svg>...</svg> block from model text."""
    if not isinstance(text, str) or not text.strip():
        return None

    raw = text.lstrip("\ufeff").strip()
    candidates: list[str] = []

    for match in _FENCE_RE.finditer(raw):
        candidates.extend(_complete_svg_blocks(match.group(1)))

    candidates.extend(_json_svg_candidates(raw))

    json_match = _JSON_SVG_RE.search(raw)
    if json_match:
        candidates.append(json_match.group(1).replace('\\"', '"').strip())

    candidates.extend(_complete_svg_blocks(raw))
    candidates.extend(_complete_svg_blocks(raw.replace('\\"', '"')))

    escaped = _ESCAPED_SVG_RE.search(raw)
    if escaped:
        candidates.extend(_complete_svg_blocks(_unescape_svg_markup(escaped.group(0))))

    if not candidates:
        fragment = extract_svg_fragment(raw)
        if fragment.lower().startswith("<svg") and "</svg>" in fragment.lower():
            candidates.append(fragment)

    if not candidates:
        return None

    # Prefer the longest complete document; fenced drafts are often shorter stubs.
    chosen = max(candidates, key=lambda item: len(item.encode("utf-8")))
    return chosen.replace('\\"', '"').strip()


def sanitize_llm_svg(svg_code: str, byte_budget: int = BYTE_BUDGET) -> str:
    """Sanitize extracted SVG, clip bytes, and fall back to a legal default."""
    budget = max(1, min(int(byte_budget), HARD_MAX_BYTES))
    if not svg_code:
        return DEFAULT_SVG
    trimmed = trim_svg_to_budget(svg_code, budget)
    sanitized = sanitize_svg(trimmed)
    finalized = finalize_svg(sanitized, byte_budget=budget)
    cleaned = ensure_valid_svg(finalized)
    if len(cleaned.encode("utf-8")) > HARD_MAX_BYTES:
        cleaned = ensure_valid_svg(trim_svg_to_budget(cleaned, HARD_MAX_BYTES))
    if not SVGConstraints().is_valid(cleaned) or len(cleaned.encode("utf-8")) > HARD_MAX_BYTES:
        return DEFAULT_SVG
    return cleaned


def build_llm_svg_prompt(description: str, category: str | None = None) -> str:
    """Build a compact instruction that asks the local LLM to emit legal SVG."""
    routed = build_prompt(description, category=category)
    negative = build_negative_prompt(category)
    return (
        "You draw with compact SVG only.\n"
        "Return a single complete <svg>...</svg> document and no other text.\n"
        "Use a 384 by 384 canvas, flat vector shapes, and a limited palette.\n"
        "Allowed elements include svg, g, path, rect, circle, ellipse, line, "
        "polyline, and polygon.\n"
        "Do not draw captions, signatures, logos, or corner stamps.\n"
        "Do not use text, image, script, style, animation, or external links.\n"
        "Keep the SVG under 10000 bytes.\n"
        f"Negative constraints: {negative}.\n"
        f"Illustration request: {routed}"
    )


def should_route_to_llm_svg(description: str, category: str | None = None) -> bool:
    """Return True when a prompt is a good hybrid LLM / geometric SVG candidate."""
    routed = classify_category(description, category)
    if routed in _ROUTE_CATEGORIES:
        return True
    if category is not None and str(category).strip().lower() in {"abstract", "geometric", "minimalist"}:
        return True
    text = "" if description is None else str(description).strip().lower()
    if not text:
        return False
    for keyword in _GEOMETRIC_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            return True
    return False


def _digest(description: str) -> bytes:
    return hashlib.sha256((description or "").encode("utf-8")).digest()


def _colors_in(text: str) -> list[str]:
    found: list[str] = []
    for word, hex_color in _COLOR_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text) and hex_color not in found:
            found.append(hex_color)
    return found


def _palette_for(description: str) -> tuple[str, str, str, str]:
    text = (description or "").strip().lower()
    digest = _digest(text)
    named = _colors_in(text)
    base = _HARMONIOUS_PALETTES[digest[0] % len(_HARMONIOUS_PALETTES)]
    background = named[0] if named and named[0] in {"#f4efe6", "#f7f4ee", "#f3ead7", "#efe8dc", "#e4d2a8", "#2c3138", "#222222", "#243656", "#1b2433"} else base[0]
    if "charcoal" in text or "black" in text or "navy" in text and "background" in text:
        background = "#2c3138" if "charcoal" in text or "black" in text else "#243656"
    if "cream" in text or "ivory" in text:
        background = "#f4efe6" if "cream" in text else "#f3ead7"
    fills = [color for color in named if color != background]
    while len(fills) < 3:
        fills.append(base[len(fills) + 1] if len(fills) + 1 < len(base) else base[-1])
    return background, fills[0], fills[1], fills[2]


def _svg_document(shapes: list[str]) -> str:
    body = "".join(shapes)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" '
        f'viewBox="0 0 {CANVAS_SIZE} {CANVAS_SIZE}">{body}</svg>'
    )


def _regular_polygon(cx: float, cy: float, radius: float, sides: int, rotation: float = -math.pi / 2) -> str:
    points = []
    for index in range(sides):
        angle = rotation + (2 * math.pi * index / sides)
        points.append(f"{cx + radius * math.cos(angle):.1f},{cy + radius * math.sin(angle):.1f}")
    return " ".join(points)


def _crescent_path(cx: float, cy: float, radius: float) -> str:
    inner = radius * 0.72
    return (
        f"M{cx:.1f} {cy - radius:.1f} "
        f"a{radius:.1f} {radius:.1f} 0 1 0 0 {radius * 2:.1f} "
        f"a{inner:.1f} {inner:.1f} 0 1 1 0 {-radius * 2:.1f}"
    )


def _spiral_circles(cx: float, cy: float, turns: int, fill: str, digest: bytes) -> list[str]:
    shapes: list[str] = []
    for index in range(turns):
        t = index / max(turns - 1, 1)
        angle = t * 4.5 * math.pi + (digest[1] % 12) * 0.1
        radius = 18 + t * 128
        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)
        size = 7 + (1 - t) * 10
        shapes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" fill="{fill}"/>')
    return shapes


def synthesize_geometric_svg(description: str, category: str | None = None) -> str:
    """Deterministic layered geometric SVG for abstract / minimalist prompts."""
    text = "" if description is None else str(description).strip().lower()
    digest = _digest(text or "geometric")
    background, primary, secondary, accent = _palette_for(text)
    shapes: list[str] = [f'<rect x="0" y="0" width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" fill="{background}"/>']

    if any(token in text for token in ("grid", "checker", "checkered")):
        cells = 5 if "chaotic" not in text else 4
        size = 52
        origin = 48
        for row in range(cells):
            for col in range(cells):
                jitter_x = ((digest[(row + col) % 16] % 9) - 4) if "chaotic" in text else 0
                jitter_y = ((digest[(row * 3 + col) % 16] % 9) - 4) if "chaotic" in text else 0
                fill = primary if (row + col) % 2 == 0 else secondary
                shapes.append(
                    f'<rect x="{origin + col * 58 + jitter_x}" y="{origin + row * 58 + jitter_y}" '
                    f'width="{size}" height="{size}" fill="{fill}"/>'
                )
    elif "lattice" in text or ("lines" in text and "thin" in text):
        for index in range(8):
            offset = 36 + index * 42
            shapes.append(
                f'<line x1="{offset}" y1="24" x2="{offset}" y2="360" stroke="{primary}" stroke-width="3"/>'
            )
            shapes.append(
                f'<line x1="24" y1="{offset}" x2="360" y2="{offset}" stroke="{secondary}" stroke-width="3"/>'
            )
    elif "spiral" in text:
        shapes.extend(_spiral_circles(192, 192, 18, primary, digest))
        shapes.append(f'<circle cx="192" cy="192" r="22" fill="{accent}"/>')
    elif any(token in text for token in ("concentric", "rings", "ring")):
        for index, radius in enumerate((148, 112, 76, 42)):
            fill = (primary, secondary, accent, primary)[index]
            shapes.append(
                f'<circle cx="192" cy="192" r="{radius}" fill="none" stroke="{fill}" stroke-width="16"/>'
            )
        shapes.append(f'<circle cx="192" cy="192" r="22" fill="{accent}"/>')
    elif "hexagon" in text:
        for index, (cx, cy) in enumerate(((128, 150), (256, 150), (192, 248), (192, 92))):
            fill = (primary, secondary, accent, primary)[index]
            shapes.append(f'<polygon points="{_regular_polygon(cx, cy, 52, 6)}" fill="{fill}"/>')
    elif "crescent" in text:
        shapes.append(f'<path d="{_crescent_path(140, 170, 70)}" fill="{primary}"/>')
        shapes.append(f'<path d="{_crescent_path(250, 230, 54)}" fill="{secondary}"/>')
        shapes.append(f'<circle cx="292" cy="96" r="28" fill="{accent}"/>')
    elif "diamond" in text:
        for index, (cx, cy) in enumerate(((132, 150), (252, 150), (192, 250), (192, 92))):
            fill = (primary, secondary, accent, primary)[index]
            shapes.append(
                f'<polygon points="{cx},{cy - 46} {cx + 40},{cy} {cx},{cy + 46} {cx - 40},{cy}" fill="{fill}"/>'
            )
    elif "triangle" in text or "pyramid" in text or "shard" in text:
        shapes.append(f'<polygon points="192,48 328,312 56,312" fill="{primary}"/>')
        shapes.append(f'<polygon points="192,108 286,292 98,292" fill="{secondary}"/>')
        shapes.append(f'<polygon points="70,300 118,210 166,300" fill="{accent}"/>')
        shapes.append(f'<polygon points="230,300 278,196 326,300" fill="{accent}"/>')
    elif "cube" in text:
        shapes.append(f'<polygon points="118,168 192,124 266,168 192,212" fill="{primary}"/>')
        shapes.append(f'<polygon points="118,168 192,212 192,300 118,256" fill="{secondary}"/>')
        shapes.append(f'<polygon points="266,168 192,212 192,300 266,256" fill="{accent}"/>')
    elif "dot" in text or "circle" in text:
        count = 11 if "scatter" in text or "dots" in text else 6
        for index in range(count):
            cx = 64 + (digest[index % 16] * 7 + index * 29) % 256
            cy = 64 + (digest[(index + 5) % 16] * 5 + index * 23) % 256
            radius = 14 + digest[(index + 3) % 16] % 22
            fill = (primary, secondary, accent)[index % 3]
            opacity = ' fill-opacity="0.82"' if "overlap" in text or "translucent" in text else ""
            shapes.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{fill}"{opacity}/>')
    elif "rectangle" in text or "square" in text:
        shapes.append(f'<rect x="48" y="56" width="132" height="96" fill="{primary}"/>')
        shapes.append(f'<rect x="196" y="88" width="140" height="120" fill="{secondary}"/>')
        shapes.append(f'<rect x="84" y="196" width="216" height="112" fill="{accent}"/>')
        shapes.append(f'<rect x="148" y="148" width="88" height="88" fill="{primary}" fill-opacity="0.78"/>')
    else:
        # Balanced default: horizon band, large focal shape, supporting geometry.
        shapes.append(f'<rect x="0" y="248" width="384" height="136" fill="{secondary}" fill-opacity="0.28"/>')
        shapes.append(f'<circle cx="192" cy="168" r="78" fill="{primary}"/>')
        shapes.append(f'<polygon points="{_regular_polygon(292, 108, 36, 3)}" fill="{accent}"/>')
        shapes.append(f'<rect x="56" y="268" width="112" height="56" rx="8" fill="{accent}"/>')
        shapes.append(f'<circle cx="292" cy="292" r="34" fill="{primary}" fill-opacity="0.86"/>')

    if "translucent" in text or "layered" in text:
        shapes.append(
            f'<rect x="72" y="72" width="240" height="240" fill="{secondary}" fill-opacity="0.22"/>'
        )

    raw = _svg_document(shapes)
    cleaned = sanitize_llm_svg(raw)
    if cleaned == DEFAULT_SVG:
        LOGGER.warning("geometric synthesizer produced invalid SVG; using default")
    _ = category
    return cleaned


def fallback_svg_for_prompt(description: str, category: str | None = None) -> str:
    """Choose geometric synthesis or the template backend, then enforce constraints."""
    if should_route_to_llm_svg(description, category):
        return ensure_valid_svg(synthesize_geometric_svg(description, category))
    return ensure_valid_svg(TemplateBackend().generate(description))


class LLMSVGBackend:
    """Generate SVG with a local causal LM. Missing weights never crash predict."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        category: str | None = None,
        **_kwargs: Any,
    ) -> None:
        enable_offline_mode()
        self.weights_root = resolve_weights_dir(weights_dir)
        self.model_dir = find_local_llm_dir(self.weights_root)
        self.max_new_tokens = max(32, int(max_new_tokens))
        self.category = category
        self._template = TemplateBackend()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self.available = False
        self.unavailable_reason = ""

        if self.model_dir is None:
            self.unavailable_reason = (
                "Local LLM weights not found under "
                f"{self.weights_root}. Place a Gemma, Qwen, or Llama folder locally; "
                "inference uses local_files_only=True and will not download models."
            )
            LOGGER.warning(self.unavailable_reason)
            return
        if not transformers_available():
            self.unavailable_reason = ML_INSTALL_HINT
            LOGGER.warning(self.unavailable_reason)
            return
        try:
            self._load_model()
            self.available = True
        except Exception as exc:  # noqa: BLE001 - load failure must stay recoverable
            self.unavailable_reason = (
                f"Failed to load local LLM weights from {self.model_dir}: {exc}. "
                "Inference uses local_files_only=True and will not download models."
            )
            LOGGER.exception(self.unavailable_reason)

    def generate(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        _ = questions
        if not self.available or self._model is None or self._tokenizer is None:
            LOGGER.warning(
                "LLM SVG backend unavailable (%s); using offline fallback SVG",
                self.unavailable_reason or "not loaded",
            )
            return fallback_svg_for_prompt(description, getattr(self, "category", None))

        try:
            raw_text = self._generate_text(description)
            extracted = extract_svg_from_text(raw_text)
            if not extracted:
                LOGGER.warning("LLM output contained no SVG block; using offline fallback SVG")
                return fallback_svg_for_prompt(description, getattr(self, "category", None))
            cleaned = sanitize_llm_svg(extracted)
            if cleaned == DEFAULT_SVG:
                LOGGER.warning("LLM SVG failed sanitizer; using offline fallback SVG")
                return fallback_svg_for_prompt(description, getattr(self, "category", None))
            return cleaned
        except Exception:
            LOGGER.exception("LLM SVG generation failed; using offline fallback SVG")
            return fallback_svg_for_prompt(description, getattr(self, "category", None))

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert self.model_dir is not None
        enable_offline_mode()
        load_kwargs = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), **load_kwargs)
        device = detect_device()
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtype,
        )
        model = model.to(device)
        model.eval()
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self.device = device
        LOGGER.info("loaded local LLM path=%s device=%s", self.model_dir, device)

    def _generate_text(self, description: str) -> str:
        tokenizer = self._tokenizer
        model = self._model
        torch = self._torch
        assert tokenizer is not None and model is not None and torch is not None

        prompt = build_llm_svg_prompt(description, category=self.category)
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                LOGGER.info("chat template unavailable; using raw instruction prompt")

        inputs = tokenizer(prompt, return_tensors="pt")
        device = getattr(self, "device", "cpu")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True)

    def release(self) -> None:
        """Free the loaded causal LM and cached GPU memory."""
        self.unload()

    def unload(self) -> None:
        """Drop LLM weights so a later generate() can reload them."""
        model = self._model
        tokenizer = self._tokenizer
        torch_module = self._torch
        self._model = None
        self._tokenizer = None
        self.available = False
        if model is not None:
            to_method = getattr(model, "to", None)
            if callable(to_method):
                try:
                    to_method("cpu")
                except Exception:
                    LOGGER.debug("failed to move LLM SVG model to CPU during unload", exc_info=True)
            del model
        del tokenizer
        gc.collect()
        if torch_module is None:
            return
        cuda = getattr(torch_module, "cuda", None)
        if cuda is None:
            return
        try:
            is_available = getattr(cuda, "is_available", None)
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(is_available) and is_available() and callable(empty_cache):
                empty_cache()
        except Exception:
            LOGGER.debug("CUDA cache cleanup failed after LLM SVG unload", exc_info=True)
