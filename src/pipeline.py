"""End-to-end: answer sheet (PDF / images) + answer key and/or chapter files -> report, annotated pages, JSON.

    Stage 1  transcribe_sheet   PaddleOCR -> TrOCR on low-confidence lines (cached per page image)
    flags    check_sheet        metadata, near-duplicates (per-exam page store), AI-image detector, OCR consistency
    context  build_contexts     key decides marks; chapter chunks (BM25) grade only questions without a key
    Stage 2  Grader             MCQ string match + ONE model call for all short answers, escalation, review
    output   annotate_sheet     annotated PNGs + JSON report

Integrity never blocks grading: the sheet is always graded and the flags are shown next to the marks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

from pydantic import BaseModel, Field

from src.annotate import annotate_sheet
from src.config import Settings, get_settings, setup_logging
from src.context import ChapterIndex, QuestionContext, build_contexts
from src.grade import Grader, SheetGrade
from src.integrity import IntegrityReport, check_sheet, get_detector, page_store
from src.schemas import AnswerKey, SheetTranscription, score_text
from src.transcribe import PageReader, as_paths, get_page_reader, transcribe_sheet

log = logging.getLogger(__name__)


class ContextInfo(BaseModel):
    """Which material decided / informed each question (shown in the app and the JSON report)."""

    used: str
    marks_from: str
    label: str
    chunks: list[dict] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    sheet_name: str
    exam: str
    score: str                                  # "total/max" (+ pending review)
    grade: SheetGrade
    integrity: IntegrityReport | None = None
    contexts: dict[int, ContextInfo] = Field(default_factory=dict)
    transcription: SheetTranscription
    annotated: list[str] = Field(default_factory=list)
    seconds: dict[str, float] = Field(default_factory=dict)
    mock_models: bool = False
    grader_profile: str = ""

    @property
    def needs_review(self) -> bool:
        return self.grade.needs_review or bool(self.integrity and self.integrity.needs_review)

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json")
        data["needs_review"] = self.needs_review
        p.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        return p


def exam_id(key: AnswerKey) -> str:
    """Stable id of an exam (the duplicate-page store is per exam): name + hash of the question texts."""
    text = "\n".join(f"{n}:{q.question}" for n, q in sorted(key.questions.items()))
    return f"{key.exam or 'exam'}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


def context_info(ctx: QuestionContext) -> ContextInfo:
    return ContextInfo(used=ctx.used, marks_from=ctx.marks_from, label=ctx.label(),
                       chunks=[{"source": c.source, "page": c.page, "section": c.section, "score": round(c.score, 2),
                                "text": c.text} for c in ctx.chunks])


class Evaluator:
    """Holds the loaded models (OCR, detector, grader) across sheets; models load on first use."""

    def __init__(self, settings: Settings | None = None, *, reader: PageReader | None = None,
                 grader: Grader | None = None) -> None:
        self.settings = settings or get_settings()
        self._reader = reader
        self.grader = grader or Grader(self.settings)
        self._chapter_cache: dict[tuple[str, ...], ChapterIndex] = {}

    @property
    def reader(self) -> PageReader:
        if self._reader is None:
            self._reader = get_page_reader(self.settings)
        return self._reader

    def chapter_index(self, chapter_files: list[Path]) -> ChapterIndex | None:
        if not chapter_files:
            return None
        k = tuple(sorted(str(p) for p in chapter_files))
        if k not in self._chapter_cache:
            self._chapter_cache[k] = ChapterIndex.from_files(list(chapter_files), self.settings)
        return self._chapter_cache[k]

    def evaluate(self, sheet: str | Path | list[str] | list[Path], key: AnswerKey, *,
                 chapter_files: list[Path] | None = None, sheet_name: str | None = None, exam: str | None = None,
                 out_dir: Path | str | None = None, annotate: bool = True) -> EvaluationReport:
        """Grade one sheet. `key` may hold questions without answers (graded from chapter files, else manual)."""
        s = self.settings
        paths = as_paths(sheet)
        if not paths:
            raise ValueError("No answer sheet file given.")
        if not key.questions:
            raise ValueError("No questions: give an answer key or at least the questions and max marks.")
        sheet_name = sheet_name or paths[0].stem
        exam = exam or exam_id(key)
        out = Path(out_dir) if out_dir else s.resolve(s.paths.results_dir) / "reports" / sheet_name
        seconds: dict[str, float] = {}
        t0 = time.perf_counter()

        tx, pages = transcribe_sheet(paths, s, sheet_name=sheet_name, key=key, reader=self.reader)
        seconds["transcribe"] = round(time.perf_counter() - t0, 3)

        t = time.perf_counter()
        integrity = None
        if s.integrity.enabled:
            store = page_store(s, exam)
            integrity = check_sheet(sheet_name, pages, s, paths=paths, tx=tx, expected_questions=len(key.questions),
                                    store=store, detector=get_detector(s))
            store.save()
        seconds["integrity"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        contexts = build_contexts(key, self.chapter_index(list(chapter_files or [])), s)
        seconds["context"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        grade = self.grader.grade_sheet(tx, contexts)
        seconds["grade"] = round(time.perf_counter() - t, 3)

        report = EvaluationReport(
            sheet_name=sheet_name, exam=exam, grade=grade, integrity=integrity, transcription=tx,
            score=score_text(grade.total, grade.max_total,
                             sum(q.status == "manual_review" for q in grade.questions.values())),
            contexts={n: context_info(c) for n, c in contexts.items()}, mock_models=s.mock_models,
            grader_profile=s.grader.profile)
        if annotate:
            t = time.perf_counter()
            note = f"Integrity: {integrity.status}" if integrity and integrity.needs_review else ""
            report.annotated = [str(p) for p in annotate_sheet(pages, tx, grade, out, integrity_note=note)]
            seconds["annotate"] = round(time.perf_counter() - t, 3)
        seconds["total"] = round(time.perf_counter() - t0, 3)
        report.seconds = seconds
        report.save(out / f"{sheet_name}_report.json")
        log.info("%s: %s | integrity %s | %s", sheet_name, report.score,
                 integrity.status if integrity else "off", " ".join(f"{k}={v:.1f}s" for k, v in seconds.items()))
        return report


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    from src.config import load_settings
    from src.keyfile import build_key_from_file

    parser = argparse.ArgumentParser(description="Grade one answer sheet end to end")
    parser.add_argument("files", nargs="+", type=Path, help="PDF or images (several images = one sheet)")
    parser.add_argument("--key", type=Path, required=True, help="Answer key: .json, or .txt/.pdf with sections")
    parser.add_argument("--chapter", type=Path, nargs="*", default=[], help="Chapter / notes files (.md .txt .pdf)")
    parser.add_argument("--out", type=Path, help="Output folder (default results/reports/<sheet>)")
    parser.add_argument("--exam", help="Exam id for the duplicate-page store (default: from the key)")
    args = parser.parse_args(argv)
    setup_logging()
    s = load_settings()
    key = build_key_from_file(args.key, default_marks=s.app.default_max_marks)
    rep = Evaluator(s).evaluate(args.files, key, chapter_files=args.chapter, out_dir=args.out, exam=args.exam)
    print(f"{rep.sheet_name}: {rep.score} | {rep.grade.summary}")
    print(f"Integrity: {rep.integrity.status if rep.integrity else 'off'}")
    for n, q in rep.grade.questions.items():
        print(f"  Q{n} [{q.status}] {q.marks:g}/{q.max_marks:g} via {q.grader} | {rep.contexts[n].label[:80]}")
    print(f"Teacher comment: {rep.grade.teacher_comment}")
    print("Files:", *rep.annotated, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
