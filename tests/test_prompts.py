"""CLIP-safe prompt budget and restored Round 0 fashion isolation emphasis."""

from __future__ import annotations

import csv
from pathlib import Path

from picgen.generate.prompts import (
    FASHION_ISOLATION_HINT,
    PROMPT_WORD_BUDGET,
    STYLE_SUFFIX,
    build_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_PROMPTS = REPO_ROOT / "data" / "official" / "train.csv"
HOLDOUT_PROMPTS = REPO_ROOT / "data" / "val" / "kaggle_holdout" / "train.csv"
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


def _iter_eval_prompts() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in (OFFICIAL_PROMPTS, HOLDOUT_PROMPTS):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def test_style_suffix_stays_concise_and_clip_safe():
    assert "flat vector illustration" in STYLE_SUFFIX
    assert "no text" in STYLE_SUFFIX
    assert "no watermark" in STYLE_SUFFIX
    assert "no people" in STYLE_SUFFIX
    assert "no faces" in STYLE_SUFFIX
    assert len(STYLE_SUFFIX.split()) <= 30


def test_official_and_holdout_prompts_stay_within_clip_word_budget():
    rows = _iter_eval_prompts()
    assert len(rows) == 45
    with OFFICIAL_PROMPTS.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 15
    with HOLDOUT_PROMPTS.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 30

    for row in rows:
        description = row["description"]
        category = row.get("category")
        prompt = build_prompt(description, category=category)
        words = prompt.split()
        assert description in prompt
        assert STYLE_SUFFIX in prompt
        assert len(words) <= PROMPT_WORD_BUDGET, (
            f"{row.get('id')} prompt has {len(words)} words: {prompt}"
        )
        lowered = prompt.lower()
        routed = (category or "").strip().lower()
        if routed == "fashion":
            assert FASHION_ISOLATION_HINT in lowered
            assert "isolated garment only" in lowered
            assert "product shot" in lowered
            assert "empty background" in lowered
        if routed in {"landscapes", "abstract"}:
            assert FASHION_ISOLATION_HINT not in lowered
            assert "isolated garment only" not in lowered
        if routed == "landscapes":
            assert "vivid color contrast" not in lowered
        if routed == "abstract":
            assert "centered motif" not in lowered


def test_fashion_prompts_restore_round0_double_isolation_emphasis():
    overalls = build_prompt("orange corduroy overalls", category="fashion")
    lowered = overalls.lower()
    assert lowered.count("isolated garment only") == 2
    assert lowered.count(FASHION_ISOLATION_HINT) == 2
    assert "centered clothing item" in lowered
    assert len(overalls.split()) <= PROMPT_WORD_BUDGET

    coat = build_prompt("gray wool coat with a faux fur collar", category="fashion").lower()
    assert coat.count(FASHION_ISOLATION_HINT) == 2
    assert coat.count("isolated garment only") == 2


def test_official_fashion_prompts_repeat_isolation_emphasis():
    with OFFICIAL_PROMPTS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fashion_rows = [row for row in rows if row["category"] == "fashion"]
    assert len(fashion_rows) == 5
    for row in fashion_rows:
        prompt = build_prompt(row["description"], category=row["category"]).lower()
        assert prompt.count("isolated garment only") == 2, row["id"]
        assert prompt.count(FASHION_ISOLATION_HINT) == 2, row["id"]
        assert len(prompt.split()) <= PROMPT_WORD_BUDGET


def test_clothing_word_holdout_fashion_prompts_repeat_isolation_emphasis():
    with HOLDOUT_PROMPTS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fashion_rows = [row for row in rows if row["category"] == "fashion"]
    assert len(fashion_rows) == 10
    emphasized = 0
    for row in fashion_rows:
        description = row["description"]
        prompt = build_prompt(description, category=row["category"]).lower()
        assert FASHION_ISOLATION_HINT in prompt
        assert len(prompt.split()) <= PROMPT_WORD_BUDGET
        if any(word in description.lower() for word in _CLOTHING_WORDS):
            assert prompt.count("isolated garment only") == 2, row["id"]
            assert prompt.count(FASHION_ISOLATION_HINT) == 2, row["id"]
            emphasized += 1
    assert emphasized >= 4


def test_checkered_pants_keeps_double_isolation_inside_word_budget():
    prompt = build_prompt("black and white checkered pants", category="fashion")
    lowered = prompt.lower()
    assert lowered.count(FASHION_ISOLATION_HINT) == 2
    assert "the garment itself has a checker pattern" in lowered
    assert len(prompt.split()) <= PROMPT_WORD_BUDGET


def test_landscape_and_abstract_prompts_match_round0_concise_form():
    landscape = build_prompt("a purple forest at dusk", category="landscapes")
    abstract = build_prompt("crimson rectangles forming a chaotic grid", category="abstract")
    snowy = build_prompt("a snowy plain", category="landscapes")

    assert landscape == (
        "a purple forest at dusk, "
        f"{STYLE_SUFFIX}, wide establishing landscape, clear horizon and layered depth, "
        "simple sky and ground planes, natural limited palette"
    )
    assert abstract == (
        "crimson rectangles forming a chaotic grid, "
        f"{STYLE_SUFFIX}, geometric abstract composition, bold flat color blocks, "
        "no scenery, shapes only, balanced negative space"
    )
    assert "vivid color contrast" not in landscape
    assert "centered motif" not in abstract
    assert "wide empty landscape, open horizon" in snowy
    assert len(landscape.split()) <= PROMPT_WORD_BUDGET
    assert len(abstract.split()) <= PROMPT_WORD_BUDGET
    assert len(snowy.split()) <= PROMPT_WORD_BUDGET
