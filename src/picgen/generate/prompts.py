"""Positive and negative prompts for local diffusion generation."""

from __future__ import annotations

import re

# SD-Turbo runs at guidance 0, so the negative prompt is ignored. Keep OCR-bait
# tokens such as "text" / "watermark" out of the positive prompt; those words
# otherwise leak into the raster and collapse the official OCR penalty.
STYLE_SUFFIX = (
    "flat vector illustration, solid fills, hard edges, clean geometric shapes, "
    "simple composition, limited color palette, unmarked clean surfaces, "
    "blank corners, unlabeled picture, empty margins, no people, no faces"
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

_CATEGORY_PROMPT_EXTRAS: dict[str, tuple[str, ...]] = {
    "landscapes": (
        "wide establishing landscape",
        "clear horizon and layered depth",
        "simple sky and ground planes",
        "natural limited palette",
        "bold readable landforms",
        "the named place fills the frame",
    ),
    "abstract": (
        "geometric abstract composition",
        "bold balanced geometric composition",
        "harmonious color palette",
        "clean layered shapes",
        "gallery-grade graphic design",
        "no scenery, shapes only",
        "balanced negative space",
        "the named shapes and colors are unmistakable",
    ),
    "fashion": (
        "isolated garment only",
        "clean centered garment or accessory illustration",
        "vibrant cohesive colors",
        "crisp bold silhouette",
        "uncluttered studio background",
        "high figure-ground contrast",
        "centered clothing item",
        "the named garment, color, and material are obvious",
    ),
    "animals": (
        "single animal as the clear subject",
        "simple uncluttered background",
        "readable silhouette",
        "centered wildlife illustration",
        "clean fur or feather shapes",
    ),
    "plants": (
        "botanical illustration",
        "centered plant or flower",
        "simple pot or ground plane",
        "clean leaf shapes",
        "bold plant silhouette",
    ),
    "food": (
        "plated food still life",
        "simple table surface",
        "appetizing flat colors",
        "centered dish",
        "clean food silhouette",
    ),
    "tools": (
        "isolated tool product shot",
        "empty background",
        "clear mechanical silhouette",
        "centered object",
        "high contrast hardware shapes",
    ),
    "vehicles": (
        "side view of the vehicle",
        "simple background",
        "recognizable silhouette",
        "centered transport illustration",
        "clean body panels",
    ),
    "furniture": (
        "isolated furniture piece",
        "simple empty room or backdrop",
        "clear furniture silhouette",
        "centered object",
        "uncluttered studio background",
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

_MATERIAL_HINTS = (
    ("corduroy", "visible corduroy wales, ribbed fabric"),
    ("wool", "soft wool texture in simple flat shapes"),
    ("silk", "smooth silk sheen"),
    ("linen", "light linen cloth"),
    ("denim", "denim cloth"),
    ("leather", "smooth leather"),
    ("satin", "smooth satin cloth"),
    ("faux fur", "faux fur collar clearly visible"),
    ("tassel", "tassel trim clearly visible"),
    ("checkered", "the garment itself has a checker pattern"),
    ("checker", "the garment itself has a checker pattern"),
)

_SCENE_HINTS = (
    ("starlit", "night sky with visible stars"),
    ("snow-covered", "snow resting on the peaks"),
    ("snowy", "snow covering the ground"),
    ("cloudy sky", "broad cloudy sky above the scene"),
    ("lagoon", "a clearly readable lagoon"),
    ("lighthouse", "a readable lighthouse silhouette"),
    ("dusk", "dusk lighting"),
    ("plain", "wide empty landscape, open horizon"),
)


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


def _subject_lock(text: str) -> str:
    return f"accurate depiction of {text}, every named object color and material is visible"


def build_prompt(description: str, category: str | None = None) -> str:
    """Wrap a user description with a flat vector illustration style."""
    text = "" if description is None else str(description).strip()
    if not text:
        routed = _normalize_category(category)
        extras = [STYLE_SUFFIX]
        if routed and routed in _CATEGORY_PROMPT_EXTRAS:
            extras.extend(_CATEGORY_PROMPT_EXTRAS[routed])
        return ", ".join(extras)

    extras = [_subject_lock(text), STYLE_SUFFIX]
    lowered = text.lower()
    routed = classify_category(text, category)
    if routed in _CATEGORY_PROMPT_EXTRAS:
        extras.extend(_CATEGORY_PROMPT_EXTRAS[routed])
    if any(word in lowered for word in _CLOTHING_WORDS):
        extras.append("isolated garment only, product shot, empty background")
    for needle, hint in _MATERIAL_HINTS:
        if needle in lowered:
            extras.append(hint)
    for needle, hint in _SCENE_HINTS:
        if needle in lowered:
            extras.append(hint)
    # Keep insertion order while dropping duplicate hint fragments.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in extras:
        if item not in seen:
            deduped.append(item)
            seen.add(item)
    return f"{text}, {', '.join(deduped)}"


def build_negative_prompt(category: str | None = None) -> str:
    """Return the shared negative prompt that suppresses text and photorealism."""
    routed = _normalize_category(category)
    extras = _CATEGORY_NEGATIVE_EXTRAS.get(routed or "", ())
    if not extras:
        return NEGATIVE_PROMPT
    return f"{NEGATIVE_PROMPT}, {', '.join(extras)}"
