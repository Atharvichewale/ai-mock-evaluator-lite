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
