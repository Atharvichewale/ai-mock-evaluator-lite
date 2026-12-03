"""Step 1: settings, answer-key schema and key building (dataset + free text + sectioned files)."""

from pathlib import Path

import pytest

from scripts.build_key import TEACHER_MCQ_OVERRIDES
from src.config import ROOT_DIR, load_settings
from src.keyfile import (KeyFileError, build_dataset_key, build_key_from_file, build_key_from_text, mcq_letter,
                         parse_marks, parse_numbered, split_sections)
from src.schemas import AnswerKey, ChecklistItem, QuestionKey

DATA = ROOT_DIR / "data"


# ------------------------------------------------------------------ settings
def test_settings_load_mock_mode_and_profiles():
    s = load_settings()
    assert s.mock_models is True  # conftest sets MOCK_MODELS=1
    assert s.integrity.auto_reject is False
    assert s.vlm.enabled is False  # VLM fallback is off by default
    for name in ("qwen3-1.7b", "qwen3-4b-instruct", "qwen3.5-2b", "qwen3.5-4b", "phi-4-mini"):
        p = s.grader.profiles[name]
        assert p.repo_id and p.card.startswith("https://huggingface.co/") and p.license in {"Apache-2.0", "MIT"}
    assert s.grader_profile().backend == "mock"
    assert s.grader.temperature == 0.0


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("GRADER_PROFILE", "qwen3-1.7b")
    monkeypatch.setenv("MOCK_MODELS", "0")
    s = load_settings()
    assert s.grader.profile == "qwen3-1.7b" and s.mock_models is False
    assert s.grader_profile().backend == "llama_cpp"


def test_unknown_profile_fails_fast(monkeypatch):
    monkeypatch.setenv("GRADER_PROFILE", "gpt-5")
    with pytest.raises(ValueError, match="not in config.yaml"):
        load_settings()


# -------------------------------------------------------------------- schema
def test_checklist_must_add_up_to_max_marks():
    with pytest.raises(ValueError, match="add up to"):
        QuestionKey(question_no=1, qtype="short", answer_key="x", max_marks=2,
                    checklist=[ChecklistItem(point="a", marks=1)])


def test_short_answer_without_checklist_gets_one_item():
    q = QuestionKey(question_no=4, qtype="short", answer_key="Paris is the capital", max_marks=3)
    assert len(q.checklist) == 1 and q.checklist[0].marks == 3 and q.has_key


def test_question_without_answer_has_no_key():
    q = QuestionKey(question_no=4, qtype="short", question="Explain X", max_marks=3)
    assert not q.has_key and q.checklist == []


def test_mcq_key_normalised_and_validated():
    assert QuestionKey(question_no=1, qtype="mcq", answer_key="b", max_marks=1).answer_key == "B"
    with pytest.raises(ValueError):
        QuestionKey(question_no=1, qtype="mcq", answer_key="Paris", max_marks=1)


def test_answer_key_roundtrip(tmp_path: Path):
    key = build_key_from_text("1. Capital of France?\n2. Pick one", "1. Paris\n2. C", "1: 2, 2: 1")
    loaded = AnswerKey.load(key.save(tmp_path / "k.json"))
    assert loaded == key
    assert loaded.get(2).qtype == "mcq" and loaded.get(1).qtype == "short"
    assert loaded.total_marks == 3


# ------------------------------------------------------------------- dataset
def test_dataset_key_matches_exam():
    key = build_dataset_key(DATA / "Question.txt", DATA / "answerkey.txt", DATA / "rubric_notes.yaml")
    assert key.numbers == list(range(1, 36))
    assert key.total_marks == 50
    assert all(key.get(n).qtype == "mcq" for n in range(1, 21))
    assert key.get(1).answer_key == "B" and len(key.get(1).options) == 4
    for n in range(21, 36):  # every short answer has a teacher-calibrated note and a checklist
        q = key.get(n)
        assert q.qtype == "short" and q.rubric_note and q.checklist
        assert sum(c.marks for c in q.checklist) == 2
    assert len(key.get(26).checklist) == 2  # structured + semi-structured


def test_teacher_mcq_override():
    key = build_dataset_key(DATA / "Question.txt", DATA / "answerkey.txt", DATA / "rubric_notes.yaml",
                            mcq_overrides=TEACHER_MCQ_OVERRIDES)
    assert key.get(1).answer_key == "D"


def test_committed_key_json_is_up_to_date():
    built = build_dataset_key(DATA / "Question.txt", DATA / "answerkey.txt", DATA / "rubric_notes.yaml")
    assert AnswerKey.load(DATA / "answer_key.json") == built, "re-run: python scripts/build_key.py"


# ----------------------------------------------------------------- free text
def test_parse_numbered_formats():
    assert parse_numbered("1. A\n2) B\nQ3: C\ncontinued") == {1: "A", 2: "B", 3: "C continued"}
    assert parse_numbered("Just one question") == {1: "Just one question"}


@pytest.mark.parametrize("text,expected", [
    ("5", {1: 5.0, 2: 5.0}), ("2, 3", {1: 2.0, 2: 3.0}), ("1: 4, 2: 1", {1: 4.0, 2: 1.0}),
])
def test_parse_marks(text, expected):
    assert parse_marks(text, [1, 2]) == expected


def test_parse_marks_errors():
    with pytest.raises(KeyFileError):
        parse_marks("1, 2, 3", [1, 2])
    with pytest.raises(KeyFileError):
        parse_marks("0", [1])


@pytest.mark.parametrize("answer,letter", [("B", "B"), ("(c)", "C"), ("D. All of the mentioned", "D"),
                                           ("D, All of the mentioned", "D"), ("Paris", None), ("A cat", None),
                                           ("A type of ML trained on labelled data", None)])
def test_mcq_letter(answer, letter):
    assert mcq_letter(answer) == letter


def test_unknown_marks_number_rejected():
    with pytest.raises(KeyFileError, match="not in the questions"):
        build_key_from_text("1. Q", "1. A", "1: 2, 5: 3")


# --------------------------------------------------------------- key files
def test_demo_sample_key_file():
    key = build_key_from_file(DATA / "samples" / "demo_answer_key.txt")
    assert key.numbers == [1, 2, 3]
    assert [key.get(n).max_marks for n in (1, 2, 3)] == [2, 2, 1]
    assert "photosynthesis" in key.get(1).question.lower()
    assert key.get(3).answer_key == "Paris" and key.get(3).qtype == "short"


def test_split_sections_with_plain_headings():
    parts = split_sections("Questions:\n1. What is X?\nAnswer key:\n1. X is Y")
    assert parts == {"questions": "1. What is X?", "answers": "1. X is Y"}
