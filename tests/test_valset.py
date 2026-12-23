import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_valset as valset  # noqa: E402


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clone_official(tmp_path: Path) -> Path:
    official = tmp_path / "official_train.csv"
    official.write_text((ROOT / "data" / "official" / "train.csv").read_text(encoding="utf-8"), encoding="utf-8")
    return official


def test_committed_valset_passes_validator():
    errors = valset.validate_files()
    assert errors == []


def test_embedded_counts_and_question_mix():
    assert len(valset.VAL_ITEMS) == 80
    assert len(valset.TRAIN_ITEMS) == 60
    yn = 0
    mc = 0
    for rec in valset.VAL_ITEMS:
        assert len(rec["questions"]) == 4
        for question in rec["questions"]:
            if question["choices"] == ["yes", "no"]:
                yn += 1
            else:
                mc += 1
                assert len(question["choices"]) == 4
            assert question["answer"] in question["choices"]
    assert yn > 0 and mc > 0


def test_validator_rejects_overlong_description(tmp_path: Path):
    valset.write_datasets()
    rows = valset.load_csv(valset.VAL_DESCRIPTIONS)
    rows[0]["description"] = "x" * 201
    val_path = tmp_path / "descriptions.csv"
    _write_csv(val_path, ["id", "description", "category", "split"], rows)
    errors = valset.validate_files(
        val_descriptions=val_path,
        val_questions=valset.VAL_QUESTIONS,
        train_descriptions=valset.TRAIN_DESCRIPTIONS,
        official_train=_clone_official(tmp_path),
    )
    assert any("exceeds" in error for error in errors)


def test_validator_rejects_banned_tokens(tmp_path: Path):
    valset.write_datasets()
    rows = valset.load_csv(valset.VAL_DESCRIPTIONS)
    rows[0]["description"] = "a person standing near a BrandX logo"
    val_path = tmp_path / "descriptions.csv"
    _write_csv(val_path, ["id", "description", "category", "split"], rows)
    errors = valset.validate_files(
        val_descriptions=val_path,
        val_questions=valset.VAL_QUESTIONS,
        train_descriptions=valset.TRAIN_DESCRIPTIONS,
        official_train=_clone_official(tmp_path),
    )
    assert any("banned tokens" in error for error in errors)


def test_validator_rejects_train_val_leakage(tmp_path: Path):
    valset.write_datasets()
    val_rows = valset.load_csv(valset.VAL_DESCRIPTIONS)
    train_rows = valset.load_csv(valset.TRAIN_DESCRIPTIONS)
    train_rows[0]["description"] = val_rows[0]["description"]
    train_path = tmp_path / "train.csv"
    _write_csv(train_path, ["id", "description", "category", "split"], train_rows)
    errors = valset.validate_files(
        val_descriptions=valset.VAL_DESCRIPTIONS,
        val_questions=valset.VAL_QUESTIONS,
        train_descriptions=train_path,
        official_train=_clone_official(tmp_path),
    )
    assert any("leakage" in error for error in errors)


def test_validator_rejects_missing_questions(tmp_path: Path):
    valset.write_datasets()
    questions = valset.load_csv(valset.VAL_QUESTIONS)
    questions = [row for row in questions if row["id"] != "val0001"]
    q_path = tmp_path / "questions.csv"
    _write_csv(q_path, ["id", "question", "choices", "answer"], questions)
    errors = valset.validate_files(
        val_descriptions=valset.VAL_DESCRIPTIONS,
        val_questions=q_path,
        train_descriptions=valset.TRAIN_DESCRIPTIONS,
        official_train=_clone_official(tmp_path),
    )
    assert any("val0001 has 0 questions" in error for error in errors)


def test_choices_are_json_lists():
    valset.write_datasets()
    for row in valset.load_csv(valset.VAL_QUESTIONS):
        choices = json.loads(row["choices"])
        assert isinstance(choices, list)
        assert row["answer"] in choices
