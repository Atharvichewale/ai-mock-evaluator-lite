"""Stage 2 grading: MCQ string match, checklist verdicts -> marks, one call per sheet, escalation, review."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.config import ROOT_DIR, load_settings
from src.context import ChapterIndex, build_contexts
from src.grade import Grader, batch_model, build_messages, clip_words
from src.schemas import AnswerKey, ChecklistItem, QuestionKey, SheetTranscription, StudentAnswer


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    return load_settings()


def answer(n: int, text: str = "", letter: str | None = None, conf: float = 0.95) -> StudentAnswer:
    return StudentAnswer(question_no=n, text=text, confidence=conf, min_confidence=conf, mcq_letter=letter)


def sheet(*answers: StudentAnswer) -> SheetTranscription:
    return SheetTranscription(sheet_name="Student_X", answers={a.question_no: a for a in answers})


def key() -> AnswerKey:
    return AnswerKey(questions={
        1: QuestionKey(question_no=1, qtype="mcq", question="Pick", answer_key="B", max_marks=1),
        2: QuestionKey(question_no=2, qtype="mcq", question="Pick", answer_key="C", max_marks=1),
        3: QuestionKey(question_no=3, qtype="short", question="Two uses of data science?", max_marks=2,
                       answer_key="Healthcare and finance.",
                       checklist=[ChecklistItem(point="First valid use", marks=1),
                                  ChecklistItem(point="Second valid use", marks=1)]),
        4: QuestionKey(question_no=4, qtype="short", question="Define overfitting.", answer_key="Memorises.",
                       max_marks=2),
        5: QuestionKey(question_no=5, qtype="short", question="Unkeyed question?", max_marks=2),
    })


class FakeLLM:
    """Returns scripted verdicts per question key; records each call."""

    def __init__(self, name: str, replies: dict[str, dict[str, Any]], invalid: bool = False) -> None:
        self.name, self.replies, self.invalid, self.calls = name, replies, invalid, []

    def chat(self, messages, *, schema=None, max_tokens=512, images=None, meta=None) -> str:
        self.calls.append({"messages": messages, "schema": schema, "meta": meta})
        if self.invalid:
            return "not json"
        out = {it["key"]: self.replies[it["key"]] for it in meta["items"]}
        out["overall_comment"] = f"{self.name} overall"
        return json.dumps(out)


def reply(checks: list[str], conf: float = 0.9) -> dict[str, Any]:
    return {"checks": checks, "mistakes": ["one two three four five six seven eight nine ten eleven twelve thirteen"],
            "summary": "ok", "teacher_comment": "Add an example.", "confidence": conf}


def grade(settings, tx, small, big=None):
    contexts = build_contexts(key(), None, settings)
    return Grader(settings, llm=small, escalate_llm=big).grade_sheet(tx, contexts)


def test_mcq_string_match_and_checklist_marks(settings):
    small = FakeLLM("small", {"q3": reply(["yes", "partly"]), "q4": reply(["no"])})
    res = grade(settings, sheet(answer(1, "B", "B"), answer(2, "A", "A"), answer(3, "healthcare, banking"),
                                answer(4, "something else"), answer(5, "some answer")), small)
    q = res.questions
    assert (q[1].marks, q[1].status, q[1].grader) == (1, "correct", "string-match")
    assert (q[2].marks, q[2].status) == (0, "incorrect")
    assert (q[3].marks, q[3].status) == (1.5, "partial") and [c.awarded for c in q[3].checks] == [1, 0.5]
    assert (q[4].marks, q[4].status) == (0, "incorrect")
    assert q[5].status == "manual_review" and q[5].needs_review  # no key, no chapter: never model-graded
    assert res.total == 2.5 and res.max_total == 8
    assert len(small.calls) == 1  # every short answer of the sheet in ONE call
    assert len(q[3].mistakes[0].split()) == settings.grader.mistake_max_words


def test_unattempted_answers_cost_no_call(settings):
    small = FakeLLM("small", {})
    res = grade(settings, sheet(answer(1)), small)
    assert res.questions[1].status == "not_attempted" and res.questions[3].status == "not_attempted"
    assert small.calls == [] and res.total == 0


def test_schema_fixes_verdict_count_per_question(settings):
    contexts = build_contexts(key(), None, settings)
    model = batch_model([contexts[3], contexts[4]])
    schema = model.model_json_schema()
    q3 = schema["$defs"]["Q3"]["properties"]["checks"]
    assert q3["minItems"] == q3["maxItems"] == 2 and q3["items"]["enum"] == ["yes", "partly", "no"]
    ok = {"checks": ["yes", "no"], "mistakes": [], "summary": "", "teacher_comment": "", "confidence": 1}
    model.model_validate({"q3": ok, "q4": {**ok, "checks": ["yes"]}, "overall_comment": ""})
    with pytest.raises(ValidationError):
        model.model_validate({"q3": {**ok, "checks": ["yes"]}, "q4": {**ok, "checks": ["yes"]},
                              "overall_comment": ""})


def test_low_confidence_escalates_then_review(settings):
    small = FakeLLM("small", {"q3": reply(["no", "no"], conf=0.3), "q4": reply(["yes"], conf=0.95)})
    big = FakeLLM("big", {"q3": reply(["yes", "yes"], conf=0.9)})
    res = grade(settings, sheet(answer(3, "healthcare and finance"), answer(4, "memorises the data")), small, big)
    q3 = res.questions[3]
    assert q3.escalated and q3.marks == 2 and q3.grader == settings.grader.escalate_profile and not q3.needs_review
    assert [c["meta"]["items"][0]["key"] for c in big.calls] == ["q3"]  # only the low-confidence item

    big_unsure = FakeLLM("big", {"q3": reply(["yes", "no"], conf=0.4)})
    res = grade(settings, sheet(answer(3, "healthcare"), answer(4, "memorises")), small, big_unsure)
    assert res.questions[3].needs_review and "after escalation" in res.questions[3].review_reasons[0]


def test_invalid_output_goes_to_bigger_model_then_manual(settings):
    broken = FakeLLM("small", {}, invalid=True)
    big = FakeLLM("big", {"q3": reply(["yes", "yes"]), "q4": reply(["yes"])})
    res = grade(settings, sheet(answer(3, "a b c"), answer(4, "d e f")), broken, big)
    assert res.questions[3].escalated and res.questions[3].marks == 2
    assert len(broken.calls) == settings.grader.max_retries + 1

    res = grade(settings, sheet(answer(3, "a b c")), FakeLLM("s", {}, invalid=True), FakeLLM("b", {}, invalid=True))
    assert res.questions[3].status == "manual_review" and res.needs_review
    assert [c.ok for c in res.calls] == [False, False]


def test_unreadable_handwriting_is_flagged(settings):
    small = FakeLLM("small", {"q3": reply(["yes", "yes"])})
    res = grade(settings, sheet(answer(3, "h3alth fin", conf=0.3)), small)
    assert res.questions[3].needs_review and "hard to read" in res.questions[3].review_reasons[0]


def test_prompt_puts_exam_material_first(settings):
    """Same exam -> identical prefix up to the student answers (llama-server prompt cache)."""
    contexts = build_contexts(key(), None, settings)
    batch = [contexts[3], contexts[4]]
    a = build_messages(batch, {3: answer(3, "x"), 4: answer(4, "y")}, settings)
    b = build_messages(batch, {3: answer(3, "other"), 4: answer(4, "text")}, settings)
    prefix_a = a[1]["content"].split("STUDENT ANSWERS")[0]
    assert a[0] == b[0] and prefix_a == b[1]["content"].split("STUDENT ANSWERS")[0]
    assert "Memorises." in prefix_a and "Key idea of the model answer" not in prefix_a  # no repeated key


def test_chapter_notes_never_decide_marks(settings):
    index = ChapterIndex.from_files([ROOT_DIR / "data" / "chapter" / "synthetic_science.md"], settings)
    k = AnswerKey(questions={1: QuestionKey(question_no=1, qtype="short", question="What is photosynthesis?",
                                            answer_key="Plants make glucose with light.", max_marks=2)})
    ctx = build_contexts(k, index, settings)[1]
    text = build_messages([ctx], {1: answer(1, "x")}, settings)[1]["content"]
    assert ctx.used == "key+chapter" and "Notes for the comment only" in text
    assert len(ctx.comment_material().split()) < 70


def test_mock_mode_grades_a_dataset_sheet_in_one_call(settings):
    from src.llm import MockLLM

    k = AnswerKey.load(ROOT_DIR / "data" / "answer_key.json")
    fixtures = json.loads((ROOT_DIR / "src" / "mock_data" / "sample_transcriptions.json").read_text(encoding="utf-8"))
    from src.transcribe import mock_answers  # noqa: F401 - fixture format check below
    entries = fixtures["Student_1"]
    answers = {}
    for page in entries.values():
        for e in page:
            n = e["question_no"]
            answers[n] = answer(n, e["answer"], e["answer"].strip()[:1] if n <= 20 else None)
    llm = MockLLM("mock")
    res = Grader(settings, llm=llm, escalate_llm=MockLLM("mock-big")).grade_sheet(
        SheetTranscription(sheet_name="Student_1", answers=answers), build_contexts(k, None, settings))
    assert len(res.questions) == 35 and res.max_total == 50
    assert sum(1 for c in llm.calls if c["task"] == "grade_batch") == 1


def test_clip_words():
    assert clip_words("a  b c d", 2) == "a b" and clip_words("a b", 5) == "a b"


# ------------------------------------------------------- shorter output (2026-12-06)
def test_model_output_has_no_summary_and_at_most_two_mistakes():
    from src.grade import item_model

    schema = item_model(2, "Q").model_json_schema()
    assert list(schema["properties"]) == ["checks", "confidence", "mistakes", "teacher_comment"]
    assert schema["properties"]["mistakes"]["maxItems"] == 2


def test_summary_is_built_from_verdicts():
    from src.grade import CheckResult, summary_from_checks

    def c(point, v, marks=1.0):
        return CheckResult(point=point, marks=marks, verdict=v, awarded=marks * {"yes": 1, "partly": .5, "no": 0}[v])

    assert summary_from_checks([c("a", "yes"), c("b", "yes")], 2, 2) == "2/2: covers all 2 marking points."
    assert summary_from_checks([c("a", "no"), c("b", "no")], 0, 2) == "0/2: the expected points are missing."
    s = summary_from_checks([c("names supervised learning", "yes"), c("labelled data with known outputs", "no")], 1, 2)
    assert s == "1/2: covers 1 of 2 points; missing: labelled data with known outputs."
    assert summary_from_checks([c("core idea", "partly", 2)], 1, 2) == "1/2: key idea only partly correct."
    assert len(summary_from_checks([c("x " * 30, "partly"), c("y " * 30, "no")], 0.5, 2).split()) <= 20


def test_prompt_is_teacher_like():
    from src.grade import system_prompt
    from src.config import load_settings

    text = system_prompt(load_settings())
    assert "higher one" in text and "partial credit" in text and "strict" not in text
