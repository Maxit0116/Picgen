"""Positive and negative prompts for local diffusion generation."""

from __future__ import annotations

import re

# SD-Turbo / SDXL-Turbo run at guidance 0, so the negative prompt is ignored.
# Keep concise OCR-suppression terms in the positive prompt. Stay well under
# CLIP's 77-token limit so category and composition directives are never cut.
STYLE_SUFFIX = (
    "flat vector illustration, solid fills, hard edges, clean geometric shapes, "
    "simple composition, limited color palette, no text, no letters, no watermark, "
    "no caption, no people, no faces"
)

NEGATIVE_PROMPT = (
    "text, letters, words, caption, watermark, signature, logo, typography, "
    "label, title, writing, alphabet, lettering, subtitle, numbers as text, "
    "handwriting, username, copyright, extra letters, "
    "freepik, shutterstock, getty, adobe stock, istock, dreamstime, "
    "stock photo watermark, website url, www, at handle, copyright notice, "
    "digits overlay, corner stamp, photographer credit, "
    "photorealism, photorealistic, photograph, photo, realistic, 3d render, "
    "photorealistic noise, camera noise, film grain, "
    "soft focus, blurry, noisy, grain, jpeg artifacts, extra details, "
    "tiny textures, messy texture, intricate microdetail, busy pattern, "
    "cluttered background, noisy background, "
    "people, person, face, mannequin, model wearing"
)

KNOWN_CATEGORIES = (
    "landscapes",
    "abstract",
    "fashion",
    "animals",
    "plants",
    "food",
    "tools",
    "vehicles",
    "furniture",
)

_CATEGORY_ALIASES = {
    "landscape": "landscapes",
    "landscapes": "landscapes",
    "scenery": "landscapes",
    "abstract": "abstract",
    "fashion": "fashion",
    "clothing": "fashion",
    "garment": "fashion",
    "animal": "animals",
    "animals": "animals",
    "plant": "plants",
    "plants": "plants",
    "food": "food",
    "tool": "tools",
    "tools": "tools",
    "vehicle": "vehicles",
    "vehicles": "vehicles",
    "furniture": "furniture",
}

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
    "blazer",
    "vest",
    "boots",
    "sundress",
    "cardigan",
    "blouse",
    "fedora",
    "loafers",
    "tote",
)

_CLOTHING_COMPOUNDS = (
    "peacoat",
    "overcoat",
    "raincoat",
    "waistcoat",
    "trenchcoat",
    "tshirt",
    "sweatshirt",
    "undershirt",
)

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "fashion": _CLOTHING_WORDS
    + (
        "wool",
        "linen",
        "denim",
        "silk",
        "suede",
        "leather",
        "corduroy",
        "outfit",
        "garment",
    ),
    "animals": (
        "fox",
        "owl",
        "frog",
        "turtle",
        "cat",
        "hedgehog",
        "swan",
        "swans",
        "bird",
        "dog",
        "horse",
        "fish",
        "deer",
        "rabbit",
        "bear",
        "wolf",
        "lion",
        "tiger",
        "animal",
    ),
    "plants": (
        "fern",
        "sunflower",
        "lavender",
        "bonsai",
        "cactus",
        "monstera",
        "flower",
        "flowers",
        "leaf",
        "leaves",
        "plant",
        "potted",
        "stalks",
        "stems",
        "fronds",
    ),
    "food": (
        "soup",
        "bread",
        "tart",
        "carrots",
        "pancakes",
        "berries",
        "cake",
        "fruit",
        "meal",
        "bowl of",
        "loaf",
        "food",
        "cheese",
        "coffee",
        "tea",
    ),
    "tools": (
        "hammer",
        "shears",
        "compass",
        "wrench",
        "paintbrush",
        "ruler",
        "screwdriver",
        "pliers",
        "saw",
        "tool",
        "tools",
    ),
    "vehicles": (
        "bicycle",
        "rowboat",
        "tram",
        "sailboat",
        "locomotive",
        "train",
        "car",
        "boat",
        "ship",
        "bus",
        "truck",
        "vehicle",
        "bike",
    ),
    "furniture": (
        "desk",
        "armchair",
        "table",
        "bookshelf",
        "rocking chair",
        "bench",
        "chair",
        "sofa",
        "cabinet",
        "furniture",
        "stool",
    ),
    "abstract": (
        "rectangles",
        "rectangle",
        "pyramids",
        "pyramid",
        "trapezoids",
        "trapezoid",
        "triangles",
        "triangle",
        "crescents",
        "crescent",
        "dodecahedron",
        "circles",
        "hexagons",
        "diamonds",
        "spiral",
        "grid",
        "geometric",
        "lattice",
        "cubes",
        "rings",
        "abstract",
        "chevrons",
        "chevron",
    ),
    "landscapes": (
        "forest",
        "lighthouse",
        "ocean",
        "lagoon",
        "plain",
        "peaks",
        "mountain",
        "canyon",
        "waterfall",
        "shoreline",
        "meadow",
        "desert",
        "river",
        "marsh",
        "lake",
        "valley",
        "horizon",
        "landscape",
        "night over",
        "cloudy sky",
        "wheat fields",
        "bamboo grove",
        "cliffside",
        "orchard",
        "ravine",
        "mesa",
        "dusk",
        "starlit",
        "cliff",
        "surf",
        "hills",
    ),
}

# SD-Turbo at guidance 0 needs the isolation phrase twice on garment prompts.
# Round 0 appended this combined suffix even after the fashion category extras.
FASHION_ISOLATION_HINT = "isolated garment only, product shot, empty background"
PROMPT_WORD_BUDGET = 55
# Dropped only when a restored 2× fashion prompt would otherwise exceed the
# 55-word CLIP-safe budget (official checkered-pants is the known case).
_BUDGET_DROPPABLE_EXTRAS = ("centered clothing item",)

# Concise Round 0 extras: high-signal category / composition directives that
# must survive CLIP's 77-token window together with STYLE_SUFFIX.
_CATEGORY_PROMPT_EXTRAS: dict[str, tuple[str, ...]] = {
    "landscapes": (
        "wide establishing landscape",
        "clear horizon and layered depth",
        "simple sky and ground planes",
        "natural limited palette",
    ),
    "abstract": (
        "geometric abstract composition",
        "bold flat color blocks",
        "no scenery, shapes only",
        "balanced negative space",
    ),
    "fashion": (
        "isolated garment only",
        "product shot",
        "empty background",
        "centered clothing item",
    ),
    "animals": (
        "single animal as the clear subject",
        "simple uncluttered background",
        "readable silhouette",
        "centered wildlife illustration",
    ),
    "plants": (
        "botanical illustration",
        "centered plant or flower",
        "simple pot or ground plane",
        "clean leaf shapes",
    ),
    "food": (
        "plated food still life",
        "simple table surface",
        "appetizing flat colors",
        "centered dish",
    ),
    "tools": (
        "isolated tool product shot",
        "empty background",
        "clear mechanical silhouette",
        "centered object",
    ),
    "vehicles": (
        "side view of the vehicle",
        "simple background",
        "recognizable silhouette",
        "centered transport illustration",
    ),
    "furniture": (
        "isolated furniture piece",
        "simple empty room or backdrop",
        "clear furniture silhouette",
        "centered object",
    ),
}

_CATEGORY_NEGATIVE_EXTRAS: dict[str, tuple[str, ...]] = {
    "fashion": (
        "runway",
        "fashion model",
        "person wearing clothes",
        "hanger clutter",
        "wrinkled messy fabric photo",
        "photoreal textile weave",
        "brand label",
        "size tag",
    ),
    "abstract": (
        "landscape scenery",
        "figurative scene",
        "busy collage",
        "representational objects",
        "photographic abstraction",
    ),
    "landscapes": (
        "indoor room",
        "close-up portrait",
        "tiny distant clutter",
        "postcard caption",
    ),
}


def _normalize_category(category: str | None) -> str | None:
    if category is None:
        return None
    key = str(category).strip().lower()
    if not key:
        return None
    return _CATEGORY_ALIASES.get(key)


def _keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    hits = 0
    for keyword in keywords:
        if " " in keyword:
            if keyword in text:
                hits += 2
        elif re.search(rf"\b{re.escape(keyword)}\b", text):
            hits += 1
    return hits


def classify_category(description: str, category: str | None = None) -> str:
    """Return a contest category from an explicit label or light English keywords."""
    explicit = _normalize_category(category)
    if explicit:
        return explicit

    text = "" if description is None else str(description).strip().lower()
    if not text:
        return "general"

    scores = {name: _keyword_hits(text, keywords) for name, keywords in _CATEGORY_KEYWORDS.items()}
    best_name = max(scores, key=lambda name: (scores[name], -KNOWN_CATEGORIES.index(name)))
    if scores[best_name] <= 0:
        return "general"
    return best_name


def build_prompt(description: str, category: str | None = None) -> str:
    """Wrap a user description with a flat vector illustration style."""
    text = "" if description is None else str(description).strip()
    if not text:
        routed = _normalize_category(category)
        extras = [STYLE_SUFFIX]
        if routed and routed in _CATEGORY_PROMPT_EXTRAS:
            extras.extend(_CATEGORY_PROMPT_EXTRAS[routed])
        return ", ".join(extras)

    extras = [STYLE_SUFFIX]
    lowered = text.lower()
    routed = classify_category(text, category)
    if routed in _CATEGORY_PROMPT_EXTRAS:
        extras.extend(_CATEGORY_PROMPT_EXTRAS[routed])
    if any(_has_word(lowered, word) for word in _CLOTHING_WORDS) or any(
        _has_word(lowered, word) for word in _CLOTHING_COMPOUNDS
    ):
        extras.append(FASHION_ISOLATION_HINT)
    if _has_word(lowered, "plain"):
        extras.append("wide empty landscape, open horizon")
    if routed == "fashion" and (
        _has_word(lowered, "checkered") or _has_word(lowered, "checker")
    ):
        extras.append("the garment itself has a checker pattern")
    # Keep insertion order while dropping duplicate hint fragments.
    # The combined fashion suffix is a distinct string from the category
    # extras, so Round 0 isolation emphasis is preserved twice.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in extras:
        if item not in seen:
            deduped.append(item)
            seen.add(item)
    return _fit_prompt_word_budget(text, deduped)


ANTI_TEXT_SUFFIX = "no text, no letters, no watermark"


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _fit_prompt_word_budget(text: str, extras: list[str]) -> str:
    """Join extras and drop lower-priority fragments if the prompt exceeds 55 words."""
    prompt = f"{text}, {', '.join(extras)}" if extras else text
    if len(prompt.split()) <= PROMPT_WORD_BUDGET:
        return _ensure_anti_text_suffix(prompt)
    trimmed = list(extras)
    for droppable in _BUDGET_DROPPABLE_EXTRAS:
        if droppable not in trimmed:
            continue
        trimmed.remove(droppable)
        prompt = f"{text}, {', '.join(trimmed)}" if trimmed else text
        if len(prompt.split()) <= PROMPT_WORD_BUDGET:
            return _ensure_anti_text_suffix(prompt)
    protected = {STYLE_SUFFIX}
    while trimmed and len((f"{text}, {', '.join(trimmed)}" if trimmed else text).split()) > PROMPT_WORD_BUDGET:
        drop_at = None
        for index in range(len(trimmed) - 1, -1, -1):
            if trimmed[index] not in protected:
                drop_at = index
                break
        if drop_at is None:
            break
        trimmed.pop(drop_at)
    prompt = f"{text}, {', '.join(trimmed)}" if trimmed else text
    return _ensure_anti_text_suffix(prompt)


def _ensure_anti_text_suffix(prompt: str) -> str:
    if ANTI_TEXT_SUFFIX in prompt:
        return prompt
    if not prompt:
        return ANTI_TEXT_SUFFIX
    return f"{prompt}, {ANTI_TEXT_SUFFIX}"


def build_negative_prompt(category: str | None = None) -> str:
    """Return the shared negative prompt that suppresses text and photorealism."""
    routed = _normalize_category(category)
    extras = _CATEGORY_NEGATIVE_EXTRAS.get(routed or "", ())
    if not extras:
        return NEGATIVE_PROMPT
    return f"{NEGATIVE_PROMPT}, {', '.join(extras)}"
