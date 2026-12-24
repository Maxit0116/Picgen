"""Unit tests for offline LLM/geometric SVG generation and the 30-prompt holdout."""

from __future__ import annotations

import csv
import json
import os
import socket
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from picgen.generate.llm_svg import (
    BYTE_BUDGET,
    HARD_MAX_BYTES,
    LLMSVGBackend,
    extract_svg_from_text,
    fallback_svg_for_prompt,
    sanitize_llm_svg,
    should_route_to_llm_svg,
    synthesize_geometric_svg,
)
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_TRAIN = ROOT / "data" / "official" / "train.csv"
OFFICIAL_QUESTIONS = ROOT / "data" / "official" / "questions.csv"
VAL_TRAIN = ROOT / "data" / "val" / "train.csv"
VAL_TRAIN_QUESTIONS = ROOT / "data" / "val" / "train_questions.csv"
VAL_HOLDOUT_TRAIN = ROOT / "data" / "val" / "kaggle_holdout" / "train.csv"
VAL_HOLDOUT_QUESTIONS = ROOT / "data" / "val" / "kaggle_holdout" / "questions.csv"
EXISTING_VAL_QUESTIONS = ROOT / "data" / "val" / "questions.csv"

TRAIN_COLUMNS = ("id", "description", "category")
QUESTION_COLUMNS = ("id", "question", "choices", "answer")
SHARED_CATEGORIES = ("landscapes", "abstract", "fashion")


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _assert_legal_svg(svg: str, byte_budget: int = HARD_MAX_BYTES) -> None:
    SVGConstraints().validate_svg(svg)
    assert svg.lstrip().startswith("<svg")
    encoded = svg.encode("utf-8")
    assert len(encoded) <= byte_budget
    assert len(encoded) <= HARD_MAX_BYTES
    lowered = svg.lower()
    assert "<text" not in lowered
    assert "<image" not in lowered
    assert "<script" not in lowered


def _legal_svg() -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
        '<circle cx="192" cy="168" r="48" fill="#d96c4f"/>'
        "</svg>"
    )


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*_args, **_kwargs):
        raise AssertionError("network calls are forbidden in offline unit tests")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setenv("PICGEN_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def test_holdout_train_csv_matches_official_schema_and_balance():
    assert VAL_TRAIN.is_file()
    rows = _load_csv(VAL_TRAIN)
    official = _load_csv(OFFICIAL_TRAIN)
    assert list(rows[0].keys()) == list(official[0].keys()) == list(TRAIN_COLUMNS)
    assert len(rows) == 30

    ids = [row["id"] for row in rows]
    descriptions = [row["description"].strip().lower() for row in rows]
    assert len(set(ids)) == 30
    assert len(set(descriptions)) == 30
    assert all(len(item_id) == 6 and all(ch in "0123456789abcdef" for ch in item_id) for item_id in ids)

    counts = Counter(row["category"] for row in rows)
    assert counts == Counter({category: 10 for category in SHARED_CATEGORIES})

    official_ids = {row["id"] for row in official}
    official_desc = {row["description"].strip().lower() for row in official}
    assert official_ids.isdisjoint(ids)
    assert official_desc.isdisjoint(descriptions)

    existing_val = _load_csv(ROOT / "data" / "val" / "descriptions.csv")
    existing_desc = {row["description"].strip().lower() for row in existing_val}
    assert existing_desc.isdisjoint(descriptions)


def test_holdout_questions_align_with_train_ids_and_official_format():
    train_rows = _load_csv(VAL_TRAIN)
    question_rows = _load_csv(VAL_TRAIN_QUESTIONS)
    official_questions = _load_csv(OFFICIAL_QUESTIONS)
    assert list(question_rows[0].keys()) == list(official_questions[0].keys()) == list(QUESTION_COLUMNS)

    train_ids = {row["id"] for row in train_rows}
    questions_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    yn = 0
    mc = 0
    for row in question_rows:
        assert row["id"] in train_ids
        questions_by_id[row["id"]].append(row)
        choices = json.loads(row["choices"])
        assert isinstance(choices, list)
        assert row["answer"] in choices
        if choices == ["no", "yes"]:
            yn += 1
        else:
            mc += 1
            assert len(choices) == 4
            assert len(set(choices)) == 4

    assert yn > 0 and mc > 0
    for item_id in train_ids:
        assert len(questions_by_id[item_id]) == 4

    official_ids = {row["id"] for row in _load_csv(OFFICIAL_TRAIN)}
    assert official_ids.isdisjoint(questions_by_id)


def test_kaggle_holdout_pair_matches_top_level_train_csv():
    assert _load_csv(VAL_HOLDOUT_TRAIN) == _load_csv(VAL_TRAIN)
    assert _load_csv(VAL_HOLDOUT_QUESTIONS) == _load_csv(VAL_TRAIN_QUESTIONS)


def test_existing_val_questions_csv_keeps_official_vqa_schema():
    rows = _load_csv(EXISTING_VAL_QUESTIONS)
    assert list(rows[0].keys()) == list(QUESTION_COLUMNS)
    assert rows, "existing 80-row validation questions must remain in place"


def test_extract_svg_from_fenced_escaped_and_json_outputs():
    svg = _legal_svg()
    fenced = f"Sure:\n```svg\n{svg}\n```\n"
    prose = f"Drawing follows {svg} done."
    escaped = svg.replace("<", "&lt;").replace(">", "&gt;")
    payload = json.dumps({"svg": svg})
    assert extract_svg_from_text(fenced) == svg
    assert extract_svg_from_text(prose) == svg
    assert extract_svg_from_text(escaped) == svg
    assert extract_svg_from_text(payload) == svg
    assert extract_svg_from_text("no markup here") is None
    assert extract_svg_from_text("") is None


def test_sanitize_llm_svg_strips_illegal_markup_and_enforces_budget():
    dirty = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384">'
        "<text>caption</text>"
        '<image href="https://example.invalid/x.png"/>'
        '<rect x="0" y="0" width="384" height="384" fill="#88aacc"/>'
        '<circle cx="192" cy="192" r="40" fill="#224466"/>'
        "</svg>"
    )
    cleaned = sanitize_llm_svg(dirty)
    _assert_legal_svg(cleaned)
    assert "caption" not in cleaned.lower()

    huge = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
        + ('<rect x="0" y="0" width="1" height="1" fill="#000"/>' * 400)
        + "</svg>"
    )
    trimmed = sanitize_llm_svg(huge)
    _assert_legal_svg(trimmed, byte_budget=BYTE_BUDGET)
    assert sanitize_llm_svg("") == DEFAULT_SVG


@pytest.mark.parametrize(
    ("description", "category", "expected"),
    [
        ("cobalt hexagons stacked in a rising tower", "abstract", True),
        ("crimson rectangles forming a chaotic grid", None, True),
        ("minimalist geometric composition", None, True),
        ("a snowy plain", "landscapes", False),
        ("a navy wool peacoat with brass buttons", "fashion", False),
        ("", None, False),
    ],
)
def test_should_route_to_llm_svg(description: str, category: str | None, expected: bool):
    assert should_route_to_llm_svg(description, category) is expected


@pytest.mark.parametrize(
    "description",
    [
        "cobalt hexagons stacked in a rising tower",
        "overlapping amber circles on a charcoal field",
        "a mint spiral unfolding from a coral square",
        "a lattice of thin copper lines over cream",
        "concentric indigo squares shrinking toward white",
        "sage crescents orbiting a single ochre disk",
        "translucent gold diamonds nested inside navy rings",
        "scattered crimson dots forming a loose wave",
        "jagged lilac shards radiating from a black center",
        "ivory chevrons marching across a deep teal ground",
    ],
)
def test_geometric_fallback_is_deterministic_legal_and_text_free(description: str):
    first = synthesize_geometric_svg(description, category="abstract")
    second = synthesize_geometric_svg(description, category="abstract")
    assert first == second
    _assert_legal_svg(first)
    assert first != DEFAULT_SVG
    assert ensure_valid_svg(first) == first


def test_geometric_fallback_changes_with_description():
    left = synthesize_geometric_svg("cobalt hexagons stacked in a rising tower")
    right = synthesize_geometric_svg("a mint spiral unfolding from a coral square")
    assert left != right


def test_fallback_svg_for_prompt_routes_abstract_to_geometric_synthesizer():
    description = "cobalt hexagons stacked in a rising tower"
    assert fallback_svg_for_prompt(description, "abstract") == synthesize_geometric_svg(
        description, "abstract"
    )
    landscape = fallback_svg_for_prompt("a snowy plain", "landscapes")
    _assert_legal_svg(landscape)


def test_llm_backend_without_weights_uses_geometric_fallback_for_abstract(tmp_path: Path):
    backend = LLMSVGBackend(weights_dir=tmp_path / "missing-llm", category="abstract")
    svg = backend.generate("overlapping amber circles on a charcoal field")
    assert backend.available is False
    _assert_legal_svg(svg)
    assert svg == synthesize_geometric_svg(
        "overlapping amber circles on a charcoal field", category="abstract"
    )


def test_llm_generate_extracts_sanitizes_and_stays_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    snapshot = tmp_path / "gemma-2-2b-it"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")

    backend = LLMSVGBackend.__new__(LLMSVGBackend)
    backend.weights_root = tmp_path
    backend.model_dir = snapshot
    backend.max_new_tokens = 32
    backend.category = "abstract"
    backend._template = __import__(
        "picgen.generate.template", fromlist=["TemplateBackend"]
    ).TemplateBackend()
    backend._tokenizer = object()
    backend._model = object()
    backend._torch = object()
    backend.available = True
    backend.unavailable_reason = ""

    dirty = (
        "```svg\n"
        '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
        "<text>nope</text>"
        '<rect x="0" y="0" width="384" height="384" fill="#f4efe6"/>'
        '<circle cx="192" cy="168" r="48" fill="#d96c4f"/>'
        "</svg>\n"
        "```"
    )
    monkeypatch.setattr(backend, "_generate_text", lambda _description: dirty)
    svg = backend.generate("cobalt hexagons stacked in a rising tower")
    _assert_legal_svg(svg)
    assert "nope" not in svg.lower()
    assert svg != DEFAULT_SVG


def test_llm_module_source_stays_offline():
    source = (ROOT / "src" / "picgen" / "generate" / "llm_svg.py").read_text(encoding="utf-8")
    assert "local_files_only=True" in source
    assert "snapshot_download" not in source
    assert "huggingface_hub" not in source
    assert "urllib" not in source
    assert "requests" not in source
    assert os.environ.get("PICGEN_OFFLINE") == "1"
