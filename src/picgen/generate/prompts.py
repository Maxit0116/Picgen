"""Positive and negative prompts for local diffusion generation."""

from __future__ import annotations

STYLE_SUFFIX = (
    "flat vector illustration, solid fills, hard edges, clean geometric shapes, "
    "simple composition, limited color palette, no text, no letters, no watermark, "
    "no caption, no people, no faces"
)

NEGATIVE_PROMPT = (
    "text, letters, words, caption, watermark, signature, logo, typography, "
    "photorealism, photorealistic, photograph, photo, realistic, 3d render, "
    "soft focus, blurry, noisy, grain, jpeg artifacts, extra details, "
    "people, person, face, mannequin, model wearing"
)

_CLOTHING_WORDS = (
    "coat",
    "pants",
    "overalls",
    "scarf",
    "shirt",
    "dress",
    "jacket",
    "skirt",
    "trousers",
    "sweater",
)


def build_prompt(description: str) -> str:
    """Wrap a user description with a flat vector illustration style."""
    text = "" if description is None else str(description).strip()
    if not text:
        return STYLE_SUFFIX
    extras = [STYLE_SUFFIX]
    lowered = text.lower()
    if any(word in lowered for word in _CLOTHING_WORDS):
        extras.append("isolated garment only, product shot, empty background")
    if "plain" in lowered:
        extras.append("wide empty landscape, open horizon")
    if "checkered" in lowered or "checker" in lowered:
        extras.append("the garment itself has a checker pattern")
    return f"{text}, {', '.join(extras)}"


def build_negative_prompt() -> str:
    """Return the shared negative prompt that suppresses text and photorealism."""
    return NEGATIVE_PROMPT
