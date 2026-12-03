"""Build the answer-key JSON (key mode) from typed text, uploaded files or the dataset files.

Accepted free-text formats (numbers optional when there is only one question):

    Questions:            Answer key:                      Max marks:
    1. What is X?         1. X is ...                      "5"            (same for all)
    2) Define Y.          2) Y means ...                   "2, 5, 3"      (one per question)
    Q3: Which is ...?     Q3: B                            "1: 2, 2: 5"   (by number)

An answer that is a single letter A-E is a multiple-choice key (graded by string match, no model).
A file may hold all three parts under "=== QUESTIONS ===", "=== ANSWER KEY ===", "=== MAX MARKS ==="
headings (see data/samples/demo_answer_key.txt), or "Questions:" / "Answer key:" headings.
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path

import yaml

from src.schemas import AnswerKey, ChecklistItem, QuestionKey

log = logging.getLogger(__name__)

NUM_RE = re.compile(r"^\s*(?:q(?:uestion)?\.?\s*)?(\d{1,3})\s*[.):\-]\s*(.*)$", re.IGNORECASE)
# A bare letter, "(c)", "D. All of the mentioned", "B) ...", "D, All of..." - but not a sentence like "A cat".
MCQ_RE = re.compile(r"^\(?([A-Ea-e])(?:\)|\s*$|\s*[.),:]\s*)")
DEFAULT_RUBRIC = (
    "Full marks when the key idea of the answer key is present and correct in any wording, even if short or "
    "missing secondary details. Partial credit when relevant but incomplete or vague. Zero only for blank, "
    "irrelevant or wrong answers. Ignore spelling and grammar."
)


class KeyFileError(ValueError):
    """User-facing error when a question paper / answer key cannot be parsed."""


# ------------------------------------------------------------- free text
def parse_numbered(text: str) -> dict[int, str]:
    """Split numbered text into {number: text}; unnumbered text becomes question 1."""
    text = (text or "").strip()
    if not text:
        return {}
    items: dict[int, str] = {}
    current: int | None = None
    preamble: list[str] = []
    for line in text.splitlines():
        if m := NUM_RE.match(line):
            current = int(m.group(1))
            items[current] = m.group(2).strip()
        elif current is not None:
            items[current] = f"{items[current]} {line.strip()}".strip()
        elif line.strip():
            preamble.append(line.strip())
    if not items:
        return {1: " ".join(preamble)}
    return items


def parse_marks(text: str, numbers: list[int]) -> dict[int, float]:
    """Parse max marks: one value for all, a list in question order, or 'n: marks' pairs."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        if ":" in text:
            pairs = [p.split(":") for p in re.split(r"[,;\n]+", text) if p.strip()]
            marks = {int(a.strip().lstrip("Qq")): float(b) for a, b in pairs}
        else:
            values = [float(v) for v in re.split(r"[,;\s]+", text) if v]
            if len(values) == 1:
                marks = {n: values[0] for n in numbers}
            elif len(values) == len(numbers):
                marks = dict(zip(numbers, values))
            else:
                raise KeyFileError(f"Got {len(values)} max-marks values for {len(numbers)} questions. "
                                   "Give one value for all questions or one per question.")
    except (ValueError, IndexError) as exc:
        if isinstance(exc, KeyFileError):
            raise
        raise KeyFileError(f"Could not read max marks '{text}'. Use e.g. '5', '2, 5, 3' or '1: 2, 2: 5'.") from exc
    bad = {n: m for n, m in marks.items() if not 0 < m <= 100}
    if bad:
        raise KeyFileError(f"Max marks must be between 0 and 100 (got {bad}).")
    return marks


def mcq_letter(answer: str) -> str | None:
    """'B', '(b)', 'B. Paris' -> 'B'; anything longer than a short option label -> None."""
    answer = answer.strip()
    if not answer or len(answer) > 60 or len(answer.split()) > 6:
        return None
    m = MCQ_RE.match(answer)
    return m.group(1).upper() if m else None


def build_key_from_text(questions: str, answers: str, max_marks: str = "", *, default_marks: float = 5.0,
                        exam: str = "custom") -> AnswerKey:
    """Build an AnswerKey from the app's free-text fields.

    Questions without an answer get no key: they are graded from chapter material if given, else they go to
    manual review (never graded from the model's own knowledge alone).

    Raises:
        KeyFileError: malformed input (message is shown to the user as-is).
    """
    qs, ans = parse_numbered(questions), parse_numbered(answers)
    numbers = sorted(set(qs) | set(ans))
    marks = parse_marks(max_marks, numbers)
    unknown = sorted(set(marks) - set(numbers))
    if unknown:
        raise KeyFileError(f"Max marks given for question(s) {unknown} that are not in the questions/answer key.")

    entries: dict[int, QuestionKey] = {}
    for n in numbers:
        answer = ans.get(n, "").strip()
        question = qs.get(n, "").strip()
        if letter := mcq_letter(answer):
            entries[n] = QuestionKey(question_no=n, qtype="mcq", question=question, answer_key=letter,
                                     max_marks=marks.get(n, 1.0))
        else:
            entries[n] = QuestionKey(question_no=n, qtype="short", question=question, answer_key=answer,
                                     max_marks=marks.get(n, default_marks))
    return AnswerKey(exam=exam, default_rubric=DEFAULT_RUBRIC, questions=entries)


# ---------------------------------------------------------- uploaded files
SECTION_RE = re.compile(r"^\s*=+\s*(.+?)\s*=+\s*$")
ANSWER_HEADING_RE = re.compile(r"^\s*(answer\s*key|answers|model\s*answers?|marking\s*scheme)\s*:?\s*$",
                               re.IGNORECASE | re.MULTILINE)
QUESTION_HEADING_RE = re.compile(r"^\s*(questions?|question\s*paper)\s*:?\s*$", re.IGNORECASE | re.MULTILINE)


def read_text_file(path: str | Path) -> str:
    """Text of an uploaded .txt / .md / text-layer PDF.

    Raises:
        KeyFileError: unsupported type, or a scanned PDF without a text layer.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        raw = p.read_bytes()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return raw.decode(enc).strip()
            except UnicodeDecodeError:
                continue
    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(p) as doc:
            text = "\n".join(page.get_text() for page in doc).strip()
        if not text:
            raise KeyFileError(f"{p.name} has no text layer (it looks like a scan). Paste the text instead.")
        return text
    raise KeyFileError(f"Unsupported file '{p.name}'. Upload a .txt or .pdf file.")


def split_sections(text: str) -> dict[str, str]:
    """Split '=== QUESTIONS ... ===' style sections into {"questions"|"answers"|"marks": text}.

    Falls back to 'Questions:' / 'Answer key:' headings. Unrecognised sections are ignored.
    """
    out: dict[str, list[str]] = {}
    current: str | None = None
    found_banner = False
    for line in text.splitlines():
        if m := SECTION_RE.match(line):
            found_banner = True
            title = m.group(1).lower()
            current = ("answers" if "answer" in title or "key" in title else
                       "marks" if "mark" in title and "total" not in title else
                       "questions" if "question" in title else None)
            if current:
                out.setdefault(current, [])
            continue
        if current:
            out[current].append(line)
    if found_banner:
        return {k: "\n".join(v).strip() for k, v in out.items()}
    m = ANSWER_HEADING_RE.search(text)
    if not m:
        return {"questions": text.strip()}
    questions = QUESTION_HEADING_RE.sub("", text[: m.start()], count=1).strip()
    return {"questions": questions, "answers": text[m.end():].strip()}


def build_key_from_file(path: str | Path, *, default_marks: float = 5.0) -> AnswerKey:
    """AnswerKey from one uploaded file (.json in our format, or text with sections)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return AnswerKey.load(p)
    parts = split_sections(read_text_file(p))
    return build_key_from_text(parts.get("questions", ""), parts.get("answers", ""), parts.get("marks", ""),
                               default_marks=default_marks, exam=p.stem)


# ------------------------------------------------------------ the dataset
def parse_dataset_questions(path: Path) -> dict[int, tuple[str, dict[str, str]]]:
    """Parse the dataset's Question.txt into {question_no: (question_text, {option: text})}."""
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")
    questions: dict[int, tuple[str, dict[str, str]]] = {}
    current: int | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if m := re.match(r"^(\d{1,2})\.\s+(.+)$", line):
            current = int(m.group(1))
            questions[current] = (m.group(2).strip(), {})
        elif (m := re.match(r"^([A-E])\.\s+(.+)$", line)) and current is not None:
            questions[current][1][m.group(1)] = m.group(2).strip()
    if not questions:
        raise ValueError(f"No questions parsed from {path}")
    return questions


def parse_dataset_answers(path: Path) -> dict[int, tuple[str, str]]:
    """Parse the dataset's answerkey.txt (CSV) into {question_no: (type, correct_answer)}."""
    if not path.exists():
        raise FileNotFoundError(f"Answer key file not found: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(r["Question_Number"]): (r["Type"].strip(), r["Correct_Answer"].strip()) for r in rows}


def build_dataset_key(questions_file: Path, answers_file: Path, rubric_file: Path | None, *,
                      mcq_marks: float = 1.0, short_marks: float = 2.0,
                      mcq_overrides: dict[int, str] | None = None) -> AnswerKey:
    """Join Question.txt + answerkey.txt + rubric_notes.yaml (notes and checklists) into an AnswerKey.

    Args:
        mcq_overrides: {question_no: letter} replacing the official MCQ key (the benchmark uses the
            teacher's key: the teacher marked Q1 = D where answerkey.txt says B).
    """
    questions = parse_dataset_questions(questions_file)
    answers = parse_dataset_answers(answers_file)
    rubric = yaml.safe_load(rubric_file.read_text(encoding="utf-8")) if rubric_file and rubric_file.exists() else {}
    rubric = rubric or {}
    notes = {int(k): v for k, v in (rubric.get("notes") or {}).items()}
    checklists = {int(k): v for k, v in (rubric.get("checklist") or {}).items()}

    entries: dict[int, QuestionKey] = {}
    for qno, (qtype_raw, answer) in sorted(answers.items()):
        if qno not in questions:
            raise ValueError(f"Question {qno} is in the answer key but not in the questions file")
        text, options = questions[qno]
        if qtype_raw.upper() == "MCQ":
            letter = (mcq_overrides or {}).get(qno, answer).upper()
            entries[qno] = QuestionKey(question_no=qno, qtype="mcq", question=text, options=options,
                                       answer_key=letter, max_marks=mcq_marks)
        else:
            items = [ChecklistItem.model_validate(c) for c in checklists.get(qno, [])]
            entries[qno] = QuestionKey(question_no=qno, qtype="short", question=text, answer_key=answer,
                                       checklist=items, rubric_note=notes.get(qno, ""), max_marks=short_marks)
    key = AnswerKey(exam="Data Science exam (Mendeley dataset)",
                    default_rubric=str(rubric.get("default", DEFAULT_RUBRIC)).strip(), questions=entries)
    log.info("Dataset key: %d questions (%d MCQ, %d short), %g marks", len(entries),
             sum(q.qtype == "mcq" for q in entries.values()), sum(q.qtype == "short" for q in entries.values()),
             key.total_marks)
    return key
