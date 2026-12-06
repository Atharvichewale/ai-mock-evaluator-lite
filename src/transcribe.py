"""Stage 1: read every page ONCE on CPU and save it as JSON, cached by image hash.

Per page:
1. Preprocess (flatten photo, de-shadow, orientation, deskew, contrast) - src/preprocess.py.
2. PaddleOCR on the page downscaled to `ocr.max_side`: line boxes + text + confidence; boxes are mapped back
   to page coordinates.
3. Lines below `ocr.low_confidence` are re-read by TrOCR (handwriting model); the more confident reading wins.
4. Lines still below `trocr.still_unreadable` go to the optional VLM (off by default, timed separately).
The key-independent result (`PageReading`) is cached under the raw image's hash, so re-running is free.

Per sheet: lines are assigned to question numbers (a line starting with an unseen expected number starts a
question; everything after it, across pages, continues it), MCQ letters come from the sequence-based reader
(src/mcq.py), and each answer gets its text, confidence and boxes (`SheetTranscription`).

CLI:  python -m src.transcribe data/samples/Student_answer.pdf --key data/samples/demo_answer_key.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from src.cache import JsonCache, image_hash, page_cache
from src.config import ROOT_DIR, Settings, get_settings, setup_logging
from src.mcq import _uncircle, choice_from_text, join_split_lines, ocr_mcq_lines
from src.ocr import LineReader, get_line_reader, get_orientation_fn, read_page
from src.geometry import crop_line
from src.preprocess import PreparedPage, prepare_sheet
from src.recognizers import LineRecognizer, get_trocr, get_vlm_recognizer
from src.schemas import (AnswerKey, AnswerSegment, BBox, Line, PageReading, PageTranscription, SheetTranscription,
                         StudentAnswer)

log = logging.getLogger(__name__)

# "21.", "21)", "(21)", "Q21:", "Q.21", "Ques 21 -", "Ans 21.", "Answer 21:", circled numbers.
# With a "Q"/"Ans" prefix any text may follow; a bare number needs punctuation, the line end, or a capital
# letter after it (so "3 types of learning" inside an answer does not start question 3).
QNUM_RE = re.compile(r"^\s*(?:(?:q(?:ues(?:tion)?)?|ans(?:wer)?)\s*[.:\-]?\s*[(\[]?\s*(\d{1,3})(?!\d)"
                     r"|[(\[]?\s*(\d{1,3})\s*(?:[.,)\]:;|\-]|\s*$|\s+(?=(?-i:[A-Z]))))", re.IGNORECASE)
MOCK_FIXTURES = ROOT_DIR / "src" / "mock_data" / "sample_transcriptions.json"


def leading_question_number(text: str) -> int | None:
    """The question number a line starts with, or None."""
    m = QNUM_RE.match(_uncircle(text))
    return int(m.group(1) or m.group(2)) if m else None


MCQ_LINE_RE = re.compile(r"^\W{0,2}[0-9SIlO]{1,2}\W{0,3}\s*[\[(|]?\s*[A-Da-d]{1,2}\s*[\])|]?\W{0,2}$")


def looks_like_mcq(text: str) -> bool:
    """A short "number letter" line such as "6. B", "(12) [C]" or "S. D" (no TrOCR needed)."""
    return bool(MCQ_LINE_RE.match(_uncircle(text).strip()))


def strip_question_number(text: str) -> str:
    m = QNUM_RE.match(_uncircle(text))
    return _uncircle(text)[m.end():].lstrip(" .:)]-").strip() if m else text.strip()


# ------------------------------------------------------------------ readers
class PageReader:
    """Holds the Stage-1 models (loaded once) and reads pages through the cache."""

    def __init__(self, settings: Settings, *, line_reader: LineReader | None = None,
                 trocr: LineRecognizer | None = None, vlm: LineRecognizer | None = None,
                 cache: JsonCache | None = None) -> None:
        self.settings = settings
        self.line_reader = line_reader if line_reader is not None else get_line_reader(settings)
        self.trocr = trocr if trocr is not None else get_trocr(settings)
        self.vlm = vlm if vlm is not None else get_vlm_recognizer(settings)
        self.cache = cache or page_cache(settings)
        self.orientation_fn = get_orientation_fn(settings)

    @property
    def names(self) -> dict[str, str]:
        return {k: getattr(v, "name", "none") for k, v in
                (("ocr", self.line_reader), ("trocr", self.trocr), ("vlm", self.vlm))}

    def read(self, page: PreparedPage, hint: dict[str, Any] | None = None) -> tuple[PageReading, bool]:
        """Read one page; returns (reading, cache_hit)."""
        key = image_hash(page.raw if page.raw is not None else page.display)
        if (cached := self.cache.get(key, PageReading)) is not None:
            return cached, True
        w, h = page.display.size
        reading = PageReading(image_hash=key, width=w, height=h, blank=page.is_blank, reader=self.names)
        if not page.is_blank and self.line_reader is not None:
            reading.lines, reading.rows, reading.seconds = self._read_lines(page, hint)
        self.cache.put(key, reading)
        return reading, False

    def _read_lines(self, page: PreparedPage, hint: dict[str, Any] | None
                    ) -> tuple[list[Line], list[Line], dict[str, float]]:
        cfg, seconds = self.settings, {"ocr": 0.0, "trocr": 0.0, "vlm": 0.0}
        image = page.enhanced
        scale = min(1.0, cfg.ocr.max_side / max(image.size))
        ocr_image = image if scale == 1.0 else image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)

        t = time.perf_counter()
        lines, rows = read_page(self.line_reader, ocr_image, hint)  # type: ignore[arg-type]
        seconds["ocr"] = time.perf_counter() - t
        if scale != 1.0:
            for ln in [*lines, *rows]:
                b = ln.bbox
                ln.bbox = BBox(x0=int(b.x0 / scale), y0=int(b.y0 / scale),
                               x1=min(image.width - 1, int(b.x1 / scale)), y1=min(image.height - 1, int(b.y1 / scale)))
                ln.polys = [[[round(x / scale), round(y / scale)] for x, y in quad] for quad in ln.polys]

        # TrOCR only on low-confidence lines that are not MCQ answers ("6. B" is cheap to read with the rows and
        # costs ~8 s per line on 4 cores in TrOCR), capped per page so one messy page cannot take minutes.
        low = [ln for ln in lines if ln.confidence < cfg.ocr.low_confidence and not looks_like_mcq(ln.text)]
        low = sorted(low, key=lambda ln: ln.confidence)[: cfg.trocr.max_lines_per_page or None]
        if self.trocr and low:
            t = time.perf_counter()
            self._reread(image, low, self.trocr, "trocr", margin=cfg.trocr.accept_margin)
            seconds["trocr"] = time.perf_counter() - t
        if self.vlm and (bad := [ln for ln in lines if ln.confidence < cfg.trocr.still_unreadable]):
            t = time.perf_counter()
            self._reread(image, bad, self.vlm, "vlm", margin=0.0)
            seconds["vlm"] = time.perf_counter() - t
        return lines, rows, {k: round(v, 3) for k, v in seconds.items()}

    @staticmethod
    def _reread(image: Image.Image, lines: list[Line], recognizer: LineRecognizer, source: str, margin: float) -> None:
        results = recognizer.read([crop_line(image, ln.bbox, ln.polys) for ln in lines], lines)
        for ln, (text, conf) in zip(lines, results):
            if text and conf >= ln.confidence + margin:
                ln.text, ln.confidence, ln.source = text, conf, source  # type: ignore[assignment]


_READERS: dict[str, PageReader] = {}


def get_page_reader(settings: Settings) -> PageReader:
    """Process-wide PageReader per configuration (models load once)."""
    from src.cache import reading_fingerprint

    key = f"{reading_fingerprint(settings)}|{settings.resolve(settings.paths.cache_dir)}"
    if key not in _READERS:
        _READERS[key] = PageReader(settings)
    return _READERS[key]


# ------------------------------------------------------------ mock fixtures
def mock_answers(paths: list[Path], sheet_name: str, key: AnswerKey | None) -> dict[int, list[dict[str, Any]]]:
    """MOCK mode: what the fake OCR 'reads' on each page (page index -> answers).

    Order: a `<file>.mock.json` sidecar (single file), the hand transcriptions of the dataset samples, or -
    for any other upload - answers synthesised from the key (odd questions: the model answer; even
    questions: its first half), so the whole flow can be demonstrated without models.
    """
    if len(paths) == 1 and (side := paths[0].with_name(paths[0].name + ".mock.json")).exists():
        return {int(k): v for k, v in json.loads(side.read_text(encoding="utf-8")).items()}
    fixtures = json.loads(MOCK_FIXTURES.read_text(encoding="utf-8")) if MOCK_FIXTURES.exists() else {}
    if sheet_name in fixtures:
        return {int(k): v for k, v in fixtures[sheet_name].items()}
    if key is None:
        return {}
    answers = []
    for q in key.questions.values():
        text = q.answer_key if q.question_no % 2 else " ".join(q.answer_key.split()[: max(1, len(q.answer_key.split()) // 2)])
        answers.append({"question_no": q.question_no, "answer": text})
    return {0: answers}


# ------------------------------------------------------- question assignment
ECHO_START = 0.75  # an unnumbered line this similar to an unstarted question's text starts that question
ECHO_NUMBERED = 0.5  # a numbered line this similar to its question's text is the copied question


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def question_echo(line: str, question: str) -> tuple[float, int]:
    """Does the line start with a copy of the question? Returns (similarity 0..1, words of the line it spans).

    The best-matching leading word span of the line is compared with the question, so "What is capital of
    France? Pune" matches on its first five words and keeps "Pune" as answer. A question copied over two lines
    still matches on its first line (compared with the question's start).
    """
    words = strip_question_number(line).split()
    b = _norm(question)
    best = (0.0, 0)
    if not b:
        return best
    min_words = min(3, len(b.split()))
    for k in range(len(words), 0, -1):
        a = _norm(" ".join(words[:k]))
        if len(a.split()) < min_words or len(a) < len(b) / 2:  # one shared word ("overfitting") is no copy
            continue
        score = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        if len(a) < len(b):  # question copied over two lines: this line holds its start
            score = max(score, difflib.SequenceMatcher(None, a, b[: max(len(a), len(b) // 2)], autojunk=False).ratio())
        if score > best[0]:
            best = (score, k)
    if best[1] and len(_norm(" ".join(words[best[1]:]))) <= 2:  # a stray glyph after it ("?" read as "9")
        best = (best[0], len(words))
    return best


def assign_questions(readings: list[PageReading], expected: set[int] | None = None,
                     mcq_numbers: list[int] | None = None, questions: dict[int, str] | None = None,
                     mcq_sources: tuple[str, ...] | list[str] = ("lines", "rows"), mcq_strategy: str = "priority",
                     ) -> tuple[list[PageTranscription], dict[int, StudentAnswer], list[str]]:
    """Assign every line to a question number and join the answers.

    - A line starting with an UNSEEN number (from `expected`, if given) starts that question; numbered points
      inside an answer ("1. healthcare") reuse a seen number, so they stay in the current answer.
    - With `questions` (number -> question text from the key): a line that copies an unstarted question's
      text starts it even when its number was misread (circled numbers often are); copied question text is
      marked `question_echo` and left out of the answer.
    - Unnumbered lines continue the current question, also across pages.
    - Text before the first number goes to `unassigned` (header: name, roll number); for a one-question key
      it is that question's answer.
    - MCQ letters come from the sequence-based reader (src/mcq.py), which tolerates misread numbers.
    """
    pages: list[PageTranscription] = []
    current: int | None = next(iter(expected)) if expected and len(expected) == 1 else None
    started: set[int] = set()
    unassigned: list[str] = []
    for i, r in enumerate(readings):
        lines = [ln.model_copy() for ln in sorted(r.lines, key=lambda ln: (ln.bbox.y0, ln.bbox.x0))]
        for ln in lines:
            n = leading_question_number(ln.text)
            if n is not None and n not in started and (expected is None or n in expected):
                current = n
                started.add(n)
                score, k = question_echo(ln.text, (questions or {}).get(n, ""))
                ln.echo_words = k if score >= ECHO_NUMBERED else 0
            elif questions:
                (score, k), q = max(((question_echo(ln.text, text), q) for q, text in questions.items()
                                     if q not in started), default=((0.0, 0), None))
                if q is not None and score >= ECHO_START:
                    current = q
                    started.add(q)
                    ln.echo_words = k
            ln.question_no = current
            if current is None and ln.text.strip():
                unassigned.append(ln.text)
        pages.append(PageTranscription(page=i, **r.model_dump(exclude={"lines"}), lines=lines))

    by_q: dict[int, list[tuple[int, Line]]] = defaultdict(list)
    for p in pages:
        for ln in p.lines:
            if ln.question_no is not None and answer_part(ln):
                by_q[ln.question_no].append((p.page, ln))

    answers: dict[int, StudentAnswer] = {q: _answer(q, items) for q, items in by_q.items()}

    mcq_numbers = mcq_numbers or []
    for p in pages:  # MCQ letters: sequence-based reader on each page, one reading per source
        found: dict[str, dict[int, tuple[str, Line]]] = {
            "rows": ocr_mcq_lines(p.rows, mcq_numbers),
            "lines": ocr_mcq_lines(join_split_lines(p.lines), mcq_numbers),
        }
        for q in mcq_numbers:
            votes = {name: found[name][q] for name in mcq_sources if q in found.get(name, {})}
            if not votes:
                continue
            letter, ln = _pick(votes, mcq_sources, mcq_strategy)
            if q not in answers:
                answers[q] = _answer(q, [(p.page, ln)])
            if answers[q].mcq_letter is None:
                answers[q].mcq_letter = letter
                answers[q].mcq_votes = {name: v[0] for name, v in votes.items()}
    for q in mcq_numbers:
        if q in answers and answers[q].mcq_letter is None:
            answers[q].mcq_letter = choice_from_text(answers[q].text)
    return pages, dict(sorted(answers.items())), unassigned


def _pick(votes: dict[str, tuple[str, Line]], order: tuple[str, ...] | list[str], strategy: str
          ) -> tuple[str, Line]:
    """One MCQ letter from several readings: the first source in `order` (priority), or the majority
    letter with ties broken by `order` (vote)."""
    if strategy == "vote":
        counts: dict[str, int] = {}
        for letter, _ in votes.values():
            counts[letter] = counts.get(letter, 0) + 1
        best = max(counts.values())
        return next(votes[n] for n in order if n in votes and counts[votes[n][0]] == best)
    return next(votes[n] for n in order if n in votes)


ANSWER_MARK_RE = re.compile(r"^\s*(?:→|⇒|->|=>|[•*])\s*[.:)]?\s*")  # "→. Pune": arrow/bullet before an answer


def answer_part(ln: Line) -> str:
    """The line's text without a copied question (and its number) and without a leading arrow/bullet."""
    text = ln.text.strip()
    if ln.echo_words:
        text = " ".join(strip_question_number(text).split()[ln.echo_words:])
    return ANSWER_MARK_RE.sub("", text).strip()


def _answer(q: int, items: list[tuple[int, Line]]) -> StudentAnswer:
    texts = [answer_part(ln) for _, ln in items]
    if not items[0][1].echo_words:
        texts[0] = ANSWER_MARK_RE.sub("", strip_question_number(texts[0]))
    weights = [max(1, len(ln.text)) for _, ln in items]
    conf = sum(w * ln.confidence for w, (_, ln) in zip(weights, items)) / sum(weights)
    segments = []
    for page in dict.fromkeys(p for p, _ in items):
        box = BBox.union([ln.bbox for p, ln in items if p == page])
        if box is not None:
            segments.append(AnswerSegment(page=page, bbox=box))
    return StudentAnswer(question_no=q, text=" ".join(t for t in texts if t).strip(), segments=segments,
                         confidence=round(conf, 3), min_confidence=round(min(ln.confidence for _, ln in items), 3),
                         sources=sorted({ln.source for _, ln in items}))


# ------------------------------------------------------------------- sheet
def as_paths(path: str | Path | list[str] | list[Path]) -> list[Path]:
    return [Path(p) for p in (path if isinstance(path, (list, tuple)) else [path])]


def transcribe_sheet(path: str | Path | list[str] | list[Path], settings: Settings | None = None, *,
                     sheet_name: str | None = None, key: AnswerKey | None = None, reader: PageReader | None = None,
                     pages: list[PreparedPage] | None = None) -> tuple[SheetTranscription, list[PreparedPage]]:
    """Stage 1 for one sheet (one PDF/image, or several images = the pages of one sheet, in order).

    Returns the transcription and the preprocessed pages (the annotation canvas).
    """
    settings = settings or get_settings()
    paths = as_paths(path)
    sheet_name = sheet_name or paths[0].stem
    reader = reader or get_page_reader(settings)
    t0 = time.perf_counter()
    if pages is None:
        pages = prepare_sheet(paths, settings.preprocess, settings.pdf.max_side, reader.orientation_fn)
    t_pre = time.perf_counter() - t0

    fixtures = mock_answers(paths, sheet_name, key) if settings.mock_models else {}
    readings, fresh, hits = [], [], 0
    for p in pages:
        hint = {"sheet": sheet_name, "page": p.index, "answers": fixtures.get(p.index, [])}
        reading, hit = reader.read(p, hint)
        readings.append(reading)
        hits += hit
        if not hit:
            fresh.append(reading)  # cached pages cost nothing in this run

    expected = set(key.numbers) if key and key.questions else None
    mcq = [q.question_no for q in key.questions.values() if q.qtype == "mcq"] if key else []
    questions = {q.question_no: q.question for q in key.questions.values() if q.question} if key else None
    page_tx, answers, unassigned = assign_questions(readings, expected, mcq, questions,
                                                    settings.mcq.sources, settings.mcq.strategy)
    seconds = {"preprocess": round(t_pre, 3)}
    for stage in ("ocr", "trocr", "vlm"):
        seconds[stage] = round(sum(r.seconds.get(stage, 0.0) for r in fresh), 3)
    seconds["total"] = round(time.perf_counter() - t0, 3)
    log.info("Transcribed %s: %d page(s) (%d cached), %d answers, %s", sheet_name, len(pages), hits, len(answers),
             " ".join(f"{k}={v:.1f}s" for k, v in seconds.items()))
    return SheetTranscription(sheet_name=sheet_name, pages=page_tx, answers=answers, unassigned=unassigned,
                              cache_hits=hits, seconds=seconds), pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: transcribe a sheet to JSON")
    parser.add_argument("files", nargs="+", type=Path, help="PDF or images (several images = one sheet)")
    parser.add_argument("--key", type=Path, help="Answer-key JSON (expected question numbers, MCQ numbers)")
    parser.add_argument("--out", type=Path, help="Output JSON (default: results/<sheet>.transcription.json)")
    args = parser.parse_args(argv)
    setup_logging()
    s = get_settings()
    key = AnswerKey.load(args.key) if args.key else None
    tx, _ = transcribe_sheet(args.files, s, key=key)
    out = args.out or s.resolve(s.paths.results_dir) / f"{tx.sheet_name}.transcription.json"
    tx.save(out)
    print(f"{out}  ({len(tx.answers)} answers, cache hits {tx.cache_hits}/{len(tx.pages)}, {tx.seconds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
