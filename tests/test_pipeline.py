"""Step 6: annotation, end-to-end pipeline and the Gradio callback (MOCK mode)."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from src.annotate import annotate_sheet, answer_boxes, note_text
from src.config import ROOT_DIR, load_settings
from src.grade import QuestionGrade, SheetGrade
from src.keyfile import build_key_from_file
from src.pipeline import Evaluator, exam_id
from src.preprocess import PreparedPage
from src.schemas import AnswerSegment, BBox, SheetTranscription, StudentAnswer

SAMPLES = ROOT_DIR / "data" / "samples"


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    return load_settings()


def q(n: int, status: str, marks: float, max_marks: float = 2, qtype: str = "short", **kw) -> QuestionGrade:
    return QuestionGrade(question_no=n, qtype=qtype, max_marks=max_marks, marks=marks, status=status, **kw)


def test_annotate_places_marks_and_writes_pngs(tmp_path):
    img = Image.new("RGB", (800, 1100), "white")
    pages = [PreparedPage(index=0, display=img, enhanced=img, angle=0, ink_ratio=0.05, is_blank=False),
             PreparedPage(index=1, display=img, enhanced=img, angle=0, ink_ratio=0.0, is_blank=True)]
    seg = lambda y: [AnswerSegment(page=0, bbox=BBox(x0=40, y0=y, x1=600, y1=y + 60))]  # noqa: E731
    tx = SheetTranscription(sheet_name="Student_X", answers={
        1: StudentAnswer(question_no=1, text="B", segments=seg(100), mcq_letter="B"),
        2: StudentAnswer(question_no=2, text="an answer", segments=seg(300)),
    })
    grades = {1: q(1, "incorrect", 0, 1, "mcq", expected="C"),
              2: q(2, "partial", 1, mistakes=["Missing the second use."]),
              3: q(3, "not_attempted", 0)}
    grade = SheetGrade(sheet_name="Student_X", total=1, max_total=5, questions=grades)
    paths = annotate_sheet(pages, tx, grade, tmp_path, integrity_note="Integrity: Needs human review: x")
    assert [p.name for p in paths] == ["Student_X_page1_annotated.png", "Student_X_annotated.png"]  # blank skipped
    out = Image.open(paths[0])
    assert out.width > 800 and out.height > 1100  # side panel + header added, page not covered
    assert note_text(grades[1]) == "Ans: C" and note_text(grades[2]) == "Missing the second use."
    assert set(answer_boxes(tx)[0]) == {1, 2}


def test_review_note_explains_why():
    g = q(4, "partial", 1, needs_review=True, review_reasons=["grader confidence 0.40 < 0.6"])
    assert note_text(g) == "grader confidence 0.40 < 0.6"


def test_pipeline_end_to_end_mock(settings, tmp_path):
    key = build_key_from_file(SAMPLES / "demo_answer_key.json")
    ev = Evaluator(settings)
    chapter = ROOT_DIR / "data" / "chapter" / "synthetic_science.md"
    r = ev.evaluate([SAMPLES / "Student_answer.pdf"], key, chapter_files=[chapter], out_dir=tmp_path)
    assert r.grade.max_total == 5 and set(r.grade.questions) == {1, 2, 3}
    assert r.integrity is not None and r.integrity.auto_rejected is False
    assert r.contexts[1].used == "key+chapter" and r.contexts[1].chunks  # context shown per question
    report = json.loads((tmp_path / "Student_answer_report.json").read_text(encoding="utf-8"))
    assert report["score"] == r.score and "needs_review" in report and report["transcription"]["answers"]
    assert all((tmp_path / p).exists() for p in r.annotated)
    # the per-exam duplicate store now holds this sheet; a re-upload of the same sheet is not a duplicate
    again = ev.evaluate([SAMPLES / "Student_answer.pdf"], key, out_dir=tmp_path / "2")
    assert not any(f.check == "duplicate" for f in again.integrity.flags)
    assert (settings.resolve(settings.paths.cache_dir) / "integrity" / exam_id(key)).exists()


def test_questions_without_key_or_chapter_go_to_manual_review(settings, tmp_path):
    from src.keyfile import build_key_from_text

    key = build_key_from_text("1. What is photosynthesis?\n2. State Newton's first law.\n3. Capital of France?",
                              "", "2, 2, 1")
    r = Evaluator(settings).evaluate([SAMPLES / "Student_answer.pdf"], key, out_dir=tmp_path)
    assert {x.status for x in r.grade.questions.values()} <= {"manual_review", "not_attempted"}
    assert r.grade.total == 0 and r.grade.needs_review


def test_app_callback_mock(settings, monkeypatch):
    pytest.importorskip("gradio")
    import app

    monkeypatch.setattr(app, "_evaluator", Evaluator(settings))
    score, integrity, overall, table, pages, downloads = app.evaluate(
        [str(SAMPLES / "Student_answer.pdf")], "", "", "", str(SAMPLES / "demo_answer_key.json"), [], "",
        progress=lambda *a, **k: None)
    assert "Student_answer" in score and "/5" in score and "never rejected" in integrity
    assert list(table["Q"]) == [1, 2, 3] and "Context used" in table.columns
    assert list(table.columns[:5]) == ["Q", "Type", "Status", "Marks", "Context used"]  # visible without scrolling
    assert pages and downloads[0].endswith("_report.json")


def test_app_rejects_missing_inputs(settings):
    gr = pytest.importorskip("gradio")
    import app

    with pytest.raises(gr.Error):
        app.evaluate([], "", "", "", None, [], "", progress=lambda *a, **k: None)
    with pytest.raises(gr.Error):
        app.evaluate([str(SAMPLES / "Student_answer.pdf")], "", "", "", None, [], "", progress=lambda *a, **k: None)
