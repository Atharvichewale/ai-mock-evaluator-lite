"""Step 2: Stage-1 transcription (MOCK mode + fakes): reading, re-reading, caching, question assignment."""

from pathlib import Path

import pytest
from PIL import Image

from src.cache import JsonCache, reading_fingerprint
from src.config import ROOT_DIR, load_settings
from src.mcq import ocr_mcq_letters
from src.preprocess import PreparedPage
from src.schemas import AnswerKey, BBox, Line, PageReading
from src.transcribe import (PageReader, assign_questions, leading_question_number, strip_question_number,
                            transcribe_sheet)

SAMPLES = ROOT_DIR / "data" / "samples"


@pytest.fixture
def settings(tmp_path: Path):
    s = load_settings()
    s.paths.cache_dir = tmp_path / "cache"
    return s


def line(text: str, y: int, conf: float = 0.95, x0: int = 10) -> Line:
    return Line(text=text, bbox=BBox(x0=x0, y0=y, x1=x0 + 400, y1=y + 30), confidence=conf, ocr_text=text,
                ocr_confidence=conf)


def reading(lines: list[Line], h: str = "h") -> PageReading:
    return PageReading(image_hash=h, width=1000, height=1400, lines=lines)


# ------------------------------------------------------------ numbering
@pytest.mark.parametrize("text,n", [
    ("21. Supervised learning", 21), ("21) abc", 21), ("(21) abc", 21), ("Q21: abc", 21), ("Q.21 abc", 21),
    ("Ques 3 - abc", 3), ("Ans 12. abc", 12), ("② What is", 2), ("3 Types", 3), ("12", 12),
    ("3 types of learning", None), ("Supervised learning", None), ("", None),
])
def test_leading_question_number(text, n):
    assert leading_question_number(text) == n


def test_strip_question_number():
    assert strip_question_number("21. Supervised learning") == "Supervised learning"
    assert strip_question_number("no number") == "no number"


# --------------------------------------------------------- assignment
def test_assign_continues_across_pages_and_keeps_numbered_points():
    p0 = reading([line("Name: X", 10), line("1. B", 50), line("2. C", 90), line("3. Answer three", 130),
                  line("continues here", 170)])
    p1 = reading([line("still three", 10), line("4. Two uses:", 50), line("1. healthcare", 90),
                  line("2. finance", 130)], h="h2")
    pages, answers, unassigned = assign_questions([p0, p1], expected={1, 2, 3, 4})
    assert unassigned == ["Name: X"]
    assert answers[3].text == "Answer three continues here still three"
    assert [s.page for s in answers[3].segments] == [0, 1]  # one box per page
    assert answers[4].text == "Two uses: 1. healthcare 2. finance"  # seen numbers stay inside the answer
    assert pages[1].lines[0].question_no == 3


def test_unexpected_numbers_do_not_start_questions():
    _, answers, _ = assign_questions([reading([line("1. alpha", 10), line("7. beta", 50)])], expected={1, 2})
    assert list(answers) == [1] and answers[1].text == "alpha 7. beta"


def test_single_question_key_takes_unnumbered_text():
    _, answers, unassigned = assign_questions([reading([line("Plants make food", 10)])], expected={5})
    assert answers[5].text == "Plants make food" and not unassigned


def test_confidence_is_length_weighted():
    _, answers, _ = assign_questions([reading([line("1. aaaaaaaaaaaaaaaaaa", 10, conf=1.0),
                                               line("b", 50, conf=0.0)])], expected={1})
    assert 0.9 < answers[1].confidence < 1.0 and answers[1].min_confidence == 0.0


def test_mcq_sequence_reader_tolerates_misread_numbers():
    lines = [line(t, 40 * i) for i, t in enumerate(["1. D", "2. C", "3. B", "4 A", "S. B", "6. B C", "7. A"])]
    letters = ocr_mcq_letters(lines, list(range(1, 21)))
    assert letters == {1: "D", 2: "C", 3: "B", 4: "A", 5: "B", 6: "C", 7: "A"}
    _, answers, _ = assign_questions([reading(lines)], expected=set(range(1, 36)), mcq_numbers=list(range(1, 21)))
    assert answers[5].mcq_letter == "B" and answers[6].mcq_letter == "C"


# ------------------------------------------------------------- reader
class FakeOcr:
    name = "fake-ocr"

    def __init__(self, lines):
        self.lines, self.calls, self.sizes = lines, 0, []

    def read(self, image, *, hint=None):
        self.calls += 1
        self.sizes.append(image.size)
        return [ln.model_copy() for ln in self.lines]


class FakeRecognizer:
    def __init__(self, name, conf, text="re-read"):
        self.name, self.conf, self.text, self.seen = name, conf, text, 0

    def read(self, crops, lines):
        self.seen += len(lines)
        return [(self.text, self.conf) for _ in lines]


def page(size=(1000, 1400)) -> PreparedPage:
    img = Image.new("RGB", size, "white")
    return PreparedPage(index=0, display=img, enhanced=img, angle=0, ink_ratio=0.1, is_blank=False, raw=img)


def test_low_confidence_lines_go_to_trocr_then_vlm(settings):
    ocr = FakeOcr([line("good", 10, 0.95), line("unsure", 50, 0.6), line("bad", 90, 0.2)])
    trocr = FakeRecognizer("trocr", 0.4, "trocr text")   # better than 0.2, worse than 0.6
    vlm = FakeRecognizer("vlm", 0.7, "vlm text")
    r = PageReader(settings, line_reader=ocr, trocr=trocr, vlm=vlm,
                   cache=JsonCache(settings.resolve(settings.paths.cache_dir), "t"))
    out, hit = r.read(page())
    assert not hit and trocr.seen == 2 and vlm.seen == 1  # only the line still below 0.5 reaches the VLM
    assert [(ln.text, ln.source) for ln in out.lines] == [("good", "ocr"), ("unsure", "ocr"), ("vlm text", "vlm")]
    assert out.lines[2].ocr_text == "bad"  # original OCR reading kept for audit
    assert set(out.seconds) == {"ocr", "trocr", "vlm"}


def test_page_cache_hit_skips_models(settings):
    ocr = FakeOcr([line("1. hello", 10)])
    r = PageReader(settings, line_reader=ocr, trocr=None, vlm=None,
                   cache=JsonCache(settings.resolve(settings.paths.cache_dir), "t"))
    first, hit1 = r.read(page())
    second, hit2 = r.read(page())
    assert (hit1, hit2) == (False, True) and ocr.calls == 1 and first == second


def test_ocr_runs_downscaled_and_boxes_map_back(settings):
    settings.ocr.max_side = 700
    ocr = FakeOcr([Line(text="x", bbox=BBox(x0=100, y0=200, x1=300, y1=250), confidence=0.9)])
    r = PageReader(settings, line_reader=ocr, trocr=None, vlm=None,
                   cache=JsonCache(settings.resolve(settings.paths.cache_dir), "t"))
    out, _ = r.read(page((1000, 1400)))
    assert ocr.sizes == [(500, 700)]
    assert out.lines[0].bbox == BBox(x0=200, y0=400, x1=600, y1=500)


def test_blank_page_is_not_read(settings):
    ocr = FakeOcr([line("x", 10)])
    p = page()
    p.is_blank = True
    out, _ = PageReader(settings, line_reader=ocr, trocr=None, vlm=None,
                        cache=JsonCache(settings.resolve(settings.paths.cache_dir), "t")).read(p)
    assert out.blank and out.lines == [] and ocr.calls == 0


def test_reading_settings_change_the_cache_namespace(settings):
    before = reading_fingerprint(settings)
    settings.ocr.low_confidence = 0.5
    assert reading_fingerprint(settings) != before


# ------------------------------------------------------- whole sheet (mock)
def test_mock_sheet_transcription_and_cache(settings):
    key = AnswerKey.load(SAMPLES / "demo_answer_key.json")
    tx, pages = transcribe_sheet(SAMPLES / "Student_answer.pdf", settings, key=key)
    assert list(tx.answers) == [1, 2, 3] and len(pages) == 1
    assert tx.answers[3].text.endswith("Pune")
    assert all(a.segments and a.confidence > 0 for a in tx.answers.values())
    assert any("trocr" in a.sources for a in tx.answers.values())  # low-confidence mock lines were re-read
    again, _ = transcribe_sheet(SAMPLES / "Student_answer.pdf", settings, key=key)
    assert again.cache_hits == 1 and again.seconds["ocr"] == 0 and again.answers == tx.answers


def test_mock_dataset_sheet_mcq_letters_match_teacher_csv(settings):
    import csv

    key = AnswerKey.load(ROOT_DIR / "data" / "answer_key.json")
    tx, _ = transcribe_sheet(SAMPLES / "Student_1.pdf", settings, key=key)
    with (ROOT_DIR / "data" / "teacher_marks.csv").open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["sheet"] == "Student_1")
    assert {q: tx.answers[q].mcq_letter for q in range(1, 21)} == {q: row[f"Q{q}"] for q in range(1, 21)}
    assert tx.pages[-1].blank


def test_transcription_json_roundtrip(settings, tmp_path):
    from src.schemas import SheetTranscription

    tx, _ = transcribe_sheet(SAMPLES / "Student_answer.pdf", settings,
                             key=AnswerKey.load(SAMPLES / "demo_answer_key.json"))
    p = tx.save(tmp_path / "t.json")
    loaded = SheetTranscription.model_validate_json(p.read_text(encoding="utf-8"))
    assert loaded == tx
    line0 = loaded.pages[0].lines[0]
    assert {"question_no", "text", "bbox", "confidence", "source"} <= set(line0.model_dump())


# ------------------------------------------------- question echo + line geometry (real-run fixes, step 2)
def test_copied_question_starts_question_when_number_is_misread():
    questions = {1: "What is photosynthesis?", 2: "State Newton's first law of motion.",
                 3: "What is the capital of France?"}
    lines = [line("What is photasynesis?", 10), line("photosynthesis is the process by which plants", 50),
             line("② Detine netwon's first law", 90), line("Netwon's first law states that", 130),
             line(". What is capital of france 9", 170), line("→.Pune", 210)]
    pages, answers, unassigned = assign_questions([reading(lines)], expected={1, 2, 3}, questions=questions)
    assert not unassigned
    assert answers[1].text == "photosynthesis is the process by which plants"
    assert answers[2].text == "Netwon's first law states that"
    assert answers[3].text == "Pune"
    assert [ln.question_echo for ln in pages[0].lines] == [True, False, True, False, True, False]


def test_answer_resembling_nothing_does_not_start_a_question():
    questions = {1: "What is photosynthesis?", 2: "Define overfitting."}
    lines = [line("1. Plants make food from light", 10), line("Overfitting means the model memorises", 50)]
    _, answers, _ = assign_questions([reading(lines)], expected={1, 2}, questions=questions)
    assert list(answers) == [1]


def test_group_segments_follows_slanted_lines():
    import numpy as np

    from src.geometry import as_quad, drop_specks, group_segments

    def quad(x0, x1, y_left, y_right, h=100):
        return as_quad([[x0, y_left], [x1, y_right], [x1, y_right + h], [x0, y_left + h]])

    # two slanted lines whose axis-aligned boxes overlap by ~half a line; line 1 is split into two segments
    a, b = quad(0, 900, 0, 40), quad(940, 1800, 42, 80)
    c = quad(0, 1800, 110, 190)
    speck = as_quad([[1000, 400], [1020, 400], [1020, 420], [1000, 420]])
    quads = drop_specks([a, b, c, speck])
    assert len(quads) == 3
    assert group_segments(quads) == [[0, 1], [2]]
    assert np.allclose(as_quad(np.roll(a, 2, axis=0)), a)  # point order is normalised


def test_crop_line_warps_along_quads():
    from src.geometry import crop_line
    from src.schemas import BBox

    img = Image.new("RGB", (400, 200), "white")
    out = crop_line(img, BBox(x0=0, y0=0, x1=399, y1=199), polys=[[[10, 10], [210, 30], [210, 70], [10, 50]]],
                    quad_pad=0)
    assert abs(out.width - 201) <= 2 and abs(out.height - 40) <= 2
