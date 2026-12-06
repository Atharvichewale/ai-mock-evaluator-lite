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


# ------------------------------------------------------- MCQ reading fix (2026-12-06)
def small(text: str, x0: int, y0: int, h: int, w: int = 40) -> Line:
    return Line(text=text, bbox=BBox(x0=x0, y0=y0, x1=x0 + w, y1=y0 + h), confidence=0.9, ocr_text=text,
                ocr_confidence=0.9)


def split_mcq_page() -> list[Line]:
    """Rows written as "n.  X" where OCR split the number and the letter into two lines; the letter is taller
    and sits slightly higher, so sorting by top edge puts it BEFORE its number."""
    letters = "DCBABBB"
    out = []
    for i, letter in enumerate(letters, 1):
        y = 100 * i
        out.append(small(f"{i}.", 10, y + 6, 24))       # small number
        out.append(small(letter, 120, y, 36))           # taller letter, top edge above the number's
    return out


def test_split_number_and_letter_shifted_answers_before_the_fix():
    lines = split_mcq_page()
    raw = ocr_mcq_letters(lines, list(range(1, 21)))
    truth = dict(enumerate("DCBABBB", 1))
    assert sum(raw.get(q) == v for q, v in truth.items()) < 4  # the old failure: letters land on the wrong question


def test_join_split_lines_restores_mcq_rows():
    from src.mcq import join_split_lines

    joined = join_split_lines(split_mcq_page())
    assert [ln.text for ln in joined][:3] == ["1. D", "2. C", "3. B"]
    assert ocr_mcq_letters(joined, list(range(1, 21))) == dict(enumerate("DCBABBB", 1))


def test_join_split_lines_keeps_separate_rows_apart():
    from src.mcq import join_split_lines

    lines = [line("21. Supervised learning uses labels", 10), line("with known outputs", 50)]
    assert [ln.text for ln in join_split_lines(lines)] == [ln.text for ln in lines]


def test_merge_rows_groups_by_centre():
    from src.geometry import merge_rows

    boxes = [BBox(x0=120, y0=100, x1=160, y1=136), BBox(x0=10, y0=106, x1=50, y1=130),
             BBox(x0=10, y0=206, x1=50, y1=230)]
    assert merge_rows(boxes) == [[1, 0], [2]]  # left to right within a row


def test_source_order_decides_and_votes_are_kept():
    rows = [line(f"{i}. {c}", 40 * i, x0=10) for i, c in enumerate("DCBA", 1)]
    lines = [line(f"{i}. {c}", 40 * i, x0=10) for i, c in enumerate("DCBC", 1)]  # Q4 misread in the lines
    page = PageReading(image_hash="h", width=1000, height=1400, lines=lines, rows=rows)
    _, answers, _ = assign_questions([page], expected=set(range(1, 21)), mcq_numbers=list(range(1, 21)))
    assert answers[4].mcq_letter == "C"  # default: lines first (measured best on Kaggle, 2026-12-06)
    assert answers[4].mcq_votes == {"rows": "A", "lines": "C"}
    _, answers, _ = assign_questions([page], expected=set(range(1, 21)), mcq_numbers=list(range(1, 21)),
                                     mcq_sources=["rows", "lines"])
    assert answers[4].mcq_letter == "A"


def test_lines_fill_gaps_when_rows_are_missing():
    lines = [line(f"{i}. {c}", 40 * i) for i, c in enumerate("DCBA", 1)]
    page = PageReading(image_hash="h", width=1000, height=1400, lines=lines, rows=[])
    _, answers, _ = assign_questions([page], expected=set(range(1, 21)), mcq_numbers=list(range(1, 21)))
    assert {q: answers[q].mcq_letter for q in range(1, 5)} == dict(enumerate("DCBA", 1))


@pytest.mark.parametrize("text,ok", [("6. B", True), ("(12) [C]", True), ("S. D", True), ("② A", True),
                                     ("6. B C", False), ("21. Supervised learning", False), ("A cat", False)])
def test_looks_like_mcq(text, ok):
    from src.transcribe import looks_like_mcq

    assert looks_like_mcq(text) is ok


def test_trocr_skips_mcq_rows_and_is_capped(settings):
    class Rec:
        name = "fake-trocr"

        def __init__(self):
            self.seen = 0

        def read(self, crops, lines):
            self.seen += len(crops)
            return [("x", 0.0) for _ in crops]

    lines = [line("6. B", 10, conf=0.3)] + [line(f"word {i}", 50 + 40 * i, conf=0.5) for i in range(20)]
    rec = Rec()
    settings.trocr.max_lines_per_page = 5
    reader = PageReader(settings, line_reader=FakeOcr(lines), trocr=rec, vlm=None,
                        cache=JsonCache(settings.resolve(settings.paths.cache_dir), "pages"))
    img = Image.new("RGB", (1000, 1400), "white")
    page = PreparedPage(index=0, display=img, enhanced=img, angle=0.0, ink_ratio=0.01, is_blank=False)
    reader.read(page)
    assert rec.seen == 5


# ------------------------------------------------- Paddle oneDNN crash (Kaggle Linux, 2026-12-06)
def test_mkldnn_auto_is_off_everywhere():
    from src.ocr import mkldnn_enabled

    assert mkldnn_enabled(None) is False and mkldnn_enabled(True) is True


def test_paddle_reader_reloads_without_onednn_on_pir_crash(monkeypatch):
    from src import ocr

    class Mod:
        def __init__(self, mkldnn):
            self.mkldnn = mkldnn

        def predict(self, data, batch_size=1):
            if self.mkldnn:
                raise NotImplementedError("(Unimplemented) ConvertPirAttribute2RuntimeAttribute not support "
                                          "[pir::ArrayAttribute<pir::DoubleAttribute>]")
            return [{"ok": True}]

    class FakePaddle:
        TextDetection = TextRecognition = staticmethod(lambda model_name, device, enable_mkldnn: Mod(enable_mkldnn))

    monkeypatch.setattr(ocr, "paddleocr_module", lambda: FakePaddle)
    reader = ocr.PaddleReader(enable_mkldnn=True)
    assert reader.mkldnn is True
    assert reader._predict("det", None, 1) == [{"ok": True}]
    assert reader.mkldnn is False  # reloaded once, stays off


def test_other_paddle_errors_are_not_swallowed(monkeypatch):
    from src import ocr

    class Bad:
        def predict(self, data, batch_size=1):
            raise ValueError("bad image")

    class FakePaddle:
        TextDetection = TextRecognition = staticmethod(lambda model_name, device, enable_mkldnn: Bad())

    monkeypatch.setattr(ocr, "paddleocr_module", lambda: FakePaddle)
    reader = ocr.PaddleReader(enable_mkldnn=True)
    with pytest.raises(ValueError):
        reader._predict("det", None, 1)


# ------------------------------------- MCQ parser on REAL OCR lines (Kaggle 2026-12-06, cell 9b --show)
def _page(texts: list[str]) -> list[Line]:
    return [line(t, 40 * i) for i, t in enumerate(texts, 1)]


STUDENT_3_LINES = ["1.3", "2.A", "3.D", "4.C", "5. B", "6.D", "7.A", "8.A", "g.C", "10. B", "11.B", "2C", "13.B",
                   "14.C", "A5.", "A6.C", "17.A", "18.C", "19. A", "20.", "totaly : 3 pages", "①/3"]
STUDENT_3_TRUTH = dict(zip(range(1, 21), "DADCBDAACBBCBCDCACAD"))
STUDENT_4_LINES = ["Answer all Question", "1.B 11.B", "2. A 12.C", "3.A 13.B", "4. A 14.C", "S.B IS .B",
                   "6.C 16.C", "7.A 17.A", "8.C 18.C", "9 . A ig. B", "10.B 20. B", "Answer cll Qvestion",
                   "21. Superuised Learning is the machine Laearning algorthm",
                   "in which dataset is laibed for the modet so that It have", "has the target to predict."]
STUDENT_4_TRUTH = dict(zip(range(1, 21), "BAAABCACABBCBCBCACBB"))


def test_student_3_no_shift_after_a_misread_first_line():
    got = ocr_mcq_letters(_page(STUDENT_3_LINES), list(range(1, 21)))
    right = sum(got.get(q) == v for q, v in STUDENT_3_TRUTH.items())
    assert right >= 16, got  # was 2/20: every answer shifted by one question
    assert got[2] == "A" and got[12] == "C" and got[19] == "A"


def test_student_4_two_column_mcqs():
    got = ocr_mcq_letters(_page(STUDENT_4_LINES), list(range(1, 21)))
    assert got == STUDENT_4_TRUTH  # was 7/20: one answer per line, Q11-20 lost


def test_single_column_corrections_still_work():
    lines = _page(["QCM", "1. B", "2 A", "3. A", "4. A", "5. B", "6. B C", "7. A", "14. B C"])
    got = ocr_mcq_letters(lines, list(range(1, 21)))
    assert got[6] == "C" and got[1] == "B" and got[2] == "A"


def test_answer_text_lines_are_not_cells():
    from src.mcq import _cells

    assert _cells("21. Supervised learning uses a dataset") == ["21. Supervised learning uses a dataset"]
    assert _cells("D, All of the mentioned") == ["D, All of the mentioned"]
    assert _cells("1.B 11.B") == ["1.B", "11.B"]
