"""Offline local LLM backend that asks a causal LM to emit SVG."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from picgen.generate.prompts import build_negative_prompt, build_prompt
from picgen.generate.template import TemplateBackend
from picgen.runtime.device import detect_device
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir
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

ML_INSTALL_HINT = (
    "Local LLM SVG generation requires transformers and torch. "
    "Install ML extras with: pip install -r requirements-ml.txt"
)
DEFAULT_MAX_NEW_TOKENS = 768
BYTE_BUDGET = 9500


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


def extract_svg_from_text(text: str) -> str | None:
    """Extract the first complete <svg>...</svg> block from model text."""
    if not isinstance(text, str) or not text.strip():
        return None

    for match in _FENCE_RE.finditer(text):
        inner = match.group(1)
        found = _SVG_BLOCK_RE.search(inner)
        if found:
            return found.group(0).strip()

    found = _SVG_BLOCK_RE.search(text)
    if found:
        return found.group(0).strip()

    fragment = extract_svg_fragment(text)
    if fragment.lower().startswith("<svg") and "</svg>" in fragment.lower():
        return fragment
    return None


def sanitize_llm_svg(svg_code: str, byte_budget: int = BYTE_BUDGET) -> str:
    """Sanitize extracted SVG, clip bytes, and fall back to a legal default."""
    if not svg_code:
        return DEFAULT_SVG
    trimmed = trim_svg_to_budget(svg_code, byte_budget)
    sanitized = sanitize_svg(trimmed)
    finalized = finalize_svg(sanitized, byte_budget=byte_budget)
    return ensure_valid_svg(finalized)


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
        "Do not use text, image, script, style, animation, or external links.\n"
        "Keep the SVG under 10000 bytes.\n"
        f"Negative constraints: {negative}.\n"
        f"Illustration request: {routed}"
    )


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
                "LLM SVG backend unavailable (%s); falling back to template SVG",
                self.unavailable_reason or "not loaded",
            )
            return ensure_valid_svg(self._template.generate(description))

        try:
            raw_text = self._generate_text(description)
            extracted = extract_svg_from_text(raw_text)
            if not extracted:
                LOGGER.warning("LLM output contained no SVG block; falling back to template SVG")
                return ensure_valid_svg(self._template.generate(description))
            cleaned = sanitize_llm_svg(extracted)
            if cleaned == DEFAULT_SVG:
                LOGGER.warning("LLM SVG failed sanitizer; falling back to template SVG")
                return ensure_valid_svg(self._template.generate(description))
            return cleaned
        except Exception:
            LOGGER.exception("LLM SVG generation failed; falling back to template SVG")
            return ensure_valid_svg(self._template.generate(description))

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert self.model_dir is not None
        load_kwargs = {"local_files_only": True}
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), **load_kwargs)
        device = detect_device()
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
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
