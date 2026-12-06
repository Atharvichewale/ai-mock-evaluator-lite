"""Pydantic v2 data contracts shared across the pipeline.

Stage outputs are plain JSON (cached on disk), so every stage can be re-run on its own:
answer key / chapter chunks (context) -> page transcriptions (Stage 1) -> grades (Stage 2).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QuestionType = Literal["mcq", "short"]
# Which context a question was graded with (shown per question in the app and the JSON report).
ContextUsed = Literal["key", "chapter", "key+chapter", "none"]


# ----------------------------------------------------------------- geometry
class BBox(BaseModel):
    """Axis-aligned box in pixel coordinates of a (preprocessed) page image."""

    x0: int
    y0: int
    x1: int
    y1: int

    @model_validator(mode="after")
    def _ordered(self) -> "BBox":
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid box: {self}")
        return self

    @classmethod
    def union(cls, boxes: list["BBox"]) -> "BBox | None":
        if not boxes:
            return None
        return cls(x0=min(b.x0 for b in boxes), y0=min(b.y0 for b in boxes),
                   x1=max(b.x1 for b in boxes), y1=max(b.y1 for b in boxes))


# --------------------------------------------------- Stage 1: transcription
LineSource = Literal["ocr", "trocr", "vlm", "mock"]


class Line(BaseModel):
    """One text line on a page, as read in Stage 1.

    `text`/`confidence`/`source` are the final reading; `ocr_text`/`ocr_confidence` keep what PaddleOCR read
    first, so a re-read by TrOCR or the VLM stays auditable.
    """

    model_config = ConfigDict(extra="ignore")

    text: str = ""
    bbox: BBox
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: LineSource = "ocr"
    ocr_text: str = ""
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    polys: list[list[list[int]]] = Field(default_factory=list)  # detector quads of the line's segments (page px)
    question_no: int | None = None  # set by question assignment (Stage 1, after reading)
    echo_words: int = 0             # leading words (after the number) that copy the question text: not answer

    @property
    def question_echo(self) -> bool:
        return self.echo_words > 0


class PageReading(BaseModel):
    """The cached, key-independent reading of one page image (cache/pages/<image_hash>.json)."""

    image_hash: str
    width: int
    height: int
    blank: bool = False
    lines: list[Line] = Field(default_factory=list)
    rows: list[Line] = Field(default_factory=list)   # short rows read as one crop each (MCQ answers "6.  B")
    seconds: dict[str, float] = Field(default_factory=dict)  # ocr / trocr / vlm (VLM timed separately)
    reader: dict[str, str] = Field(default_factory=dict)      # models used (for the cache fingerprint / report)


class AnswerSegment(BaseModel):
    """Where (part of) an answer is written: a page and the union box of its lines there."""

    page: int
    bbox: BBox


class StudentAnswer(BaseModel):
    """A student's answer to one question, joined across lines and pages."""

    question_no: int
    text: str = ""
    segments: list[AnswerSegment] = Field(default_factory=list)
    confidence: float = 0.0            # length-weighted mean line confidence
    min_confidence: float = 0.0
    sources: list[LineSource] = Field(default_factory=list)
    mcq_letter: str | None = None      # MCQ: letter read by the sequence-based MCQ reader (src/mcq.py)
    mcq_votes: dict[str, str] = Field(default_factory=dict)  # MCQ: letter per reading source (rows / lines)

    @property
    def attempted(self) -> bool:
        return bool(self.text.strip() or self.mcq_letter)

    @property
    def page(self) -> int | None:
        return self.segments[0].page if self.segments else None

    @property
    def bbox(self) -> BBox | None:
        return self.segments[0].bbox if self.segments else None


class PageTranscription(PageReading):
    """A page reading with question numbers assigned (saved per page in the sheet's JSON)."""

    page: int


class SheetTranscription(BaseModel):
    """Stage-1 output for one sheet: per-page lines (with question_no) + answers per question."""

    sheet_name: str
    pages: list[PageTranscription] = Field(default_factory=list)
    answers: dict[int, StudentAnswer] = Field(default_factory=dict)
    unassigned: list[str] = Field(default_factory=list)  # text before the first question number (header)
    cache_hits: int = 0
    seconds: dict[str, float] = Field(default_factory=dict)

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        return p


# ------------------------------------------------------------ answer key
class ChecklistItem(BaseModel):
    """One gradable point of a rubric. The grader says yes / partly / no; code computes the marks."""

    point: str = Field(min_length=1)
    marks: float = Field(gt=0)


class QuestionKey(BaseModel):
    """Answer key + checklist rubric for one question (one JSON entry, keyed by question number)."""

    model_config = ConfigDict(extra="ignore")

    question_no: int = Field(ge=1)
    qtype: QuestionType
    question: str = ""
    options: dict[str, str] = Field(default_factory=dict)  # MCQ: {"A": "...", ...}
    answer_key: str = ""                                    # MCQ: the letter; short: the model answer
    checklist: list[ChecklistItem] = Field(default_factory=list)
    rubric_note: str = ""                                   # extra marking guidance (teacher-calibrated)
    max_marks: float = Field(gt=0)

    @field_validator("answer_key")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def _consistent(self) -> "QuestionKey":
        if self.qtype == "mcq":
            letter = self.answer_key.upper()[:1]
            if letter not in "ABCDE" or not letter:
                raise ValueError(f"Q{self.question_no}: MCQ answer key must be a letter A-E, got '{self.answer_key}'")
            self.answer_key = letter
            self.checklist = []
            return self
        if not self.checklist and self.answer_key:
            self.checklist = [ChecklistItem(point=f"Key idea of the model answer: {self.answer_key}",
                                            marks=self.max_marks)]
        total = sum(c.marks for c in self.checklist)
        if self.checklist and abs(total - self.max_marks) > 1e-6:
            raise ValueError(f"Q{self.question_no}: checklist marks add up to {total:g}, max_marks is "
                             f"{self.max_marks:g}")
        return self

    @property
    def has_key(self) -> bool:
        """True if this entry can decide the marks (an MCQ letter or a model answer / checklist)."""
        return bool(self.answer_key) or bool(self.checklist)


class AnswerKey(BaseModel):
    """The whole answer key: one entry per question number. Only one entry goes into a prompt."""

    exam: str = ""
    default_rubric: str = ""
    questions: dict[int, QuestionKey] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _numbers_match(self) -> "AnswerKey":
        for n, q in self.questions.items():
            if n != q.question_no:
                raise ValueError(f"Key entry {n} has question_no {q.question_no}")
        return self

    def get(self, question_no: int) -> QuestionKey | None:
        return self.questions.get(question_no)

    @property
    def numbers(self) -> list[int]:
        return sorted(self.questions)

    @property
    def total_marks(self) -> float:
        return sum(q.max_marks for q in self.questions.values())

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "AnswerKey":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Answer key JSON not found: {p} (build it with scripts/build_key.py)")
        return cls.model_validate_json(p.read_text(encoding="utf-8"))


def score_text(total: float, max_total: float, pending: int = 0) -> str:
    """Total as shown everywhere: questions pending review are excluded and counted separately."""
    return f"{total:g}/{max_total:g}" + (f" + {pending} pending review" if pending else "")
