"""Stage 2: grading (text only, CPU).

* MCQ: string match of the letter read in Stage 1 against the key letter. No model call.
* Short answers: a small instruction model (4-bit GGUF via llama.cpp, temperature 0) judges each checklist
  point yes / partly / no; code turns verdicts into marks (yes = full, partly = half, no = 0), so the model
  does no arithmetic. All short answers of a sheet go into ONE call (`grader.batch_size` per call).
* The JSON schema is built per call: one property per question with a verdict array of exactly that
  question's checklist length, so the output cannot skip or invent points (llama.cpp enforces it as a grammar).
* The prompt puts the exam material (questions, keys, checklists) before the student answers, so with
  `llm.server.cache_prompt` the shared prefix is reused from the KV cache for every sheet of the same exam.
* Output is kept short because generated tokens are the CPU cost (~10 tokens/s for a 4B model on 8 vCPU):
  per question the model writes only the verdicts, a confidence, at most 2 short mistakes and one teacher
  comment. The one-line summary is built in code from the verdicts (`summary_from_checks`).
* Low self-reported confidence -> the same items again with `grader.escalate_profile`; still low -> manual
  review. Questions without key or chapter material are never graded by the model (manual review).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, create_model

from src.config import Settings, get_settings, setup_logging
from src.context import QuestionContext
from src.llm import LLM, InvalidModelOutput, generate_json, get_llm, register_mock
from src.schemas import ContextUsed, SheetTranscription, StudentAnswer

log = logging.getLogger(__name__)

Verdict = Literal["yes", "partly", "no"]
Status = Literal["correct", "partial", "incorrect", "not_attempted", "manual_review"]
VERDICT_SHARE = {"yes": 1.0, "partly": 0.5, "no": 0.0}
SYSTEM_PROMPT_FILE = "grade_sheet.txt"
OVERALL_PROMPT_FILE = "overall.txt"  # overall_comment rules, written in the same call (no extra model call)
SUMMARY_WORDS = 20


# ------------------------------------------------------------------ results
class CheckResult(BaseModel):
    point: str
    marks: float
    verdict: Verdict
    awarded: float


class QuestionGrade(BaseModel):
    question_no: int
    qtype: str
    question: str = ""
    max_marks: float
    marks: float = 0.0
    status: Status
    student_answer: str = ""
    expected: str = ""                      # key letter / model answer (for the report)
    checks: list[CheckResult] = Field(default_factory=list)
    mistakes: list[str] = Field(default_factory=list)
    summary: str = ""
    teacher_comment: str = ""
    confidence: float = 1.0                 # grader's self-reported confidence (MCQ: 1.0)
    ocr_confidence: float | None = None     # Stage-1 confidence of the answer text
    context_used: ContextUsed = "none"
    context_label: str = ""
    grader: str = ""                        # "string-match" or the model profile that decided the marks
    escalated: bool = False
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class GraderCall(BaseModel):
    profile: str
    questions: list[int]
    seconds: float
    ok: bool
    error: str = ""


class SheetGrade(BaseModel):
    sheet_name: str
    total: float
    max_total: float
    questions: dict[int, QuestionGrade]
    summary: str = ""
    teacher_comment: str = ""
    needs_review: bool = False
    calls: list[GraderCall] = Field(default_factory=list)
    seconds: float = 0.0


# ------------------------------------------------------------------ model output (dynamic schema)
MAX_MISTAKES = 2


def item_model(n_checks: int, name: str) -> type[BaseModel]:
    """Per-question output: verdicts first (exactly one per checklist point), confidence, then short feedback.

    No `summary` field: it is built from the verdicts in code, which saves ~30 generated tokens per answer."""
    return create_model(name, checks=(Annotated[list[Verdict], Field(min_length=n_checks, max_length=n_checks)], ...),
                        confidence=(Annotated[float, Field(ge=0.0, le=1.0)], ...),
                        mistakes=(Annotated[list[Annotated[str, Field(max_length=100)]],
                                            Field(max_length=MAX_MISTAKES)], ...),
                        teacher_comment=(Annotated[str, Field(max_length=200)], ...))


def batch_model(contexts: list[QuestionContext]) -> type[BaseModel]:
    """Output model for one call: {"q21": {...}, "q22": {...}, ..., "overall_comment": "..."}."""
    fields: dict[str, Any] = {f"q{c.question_no}": (item_model(len(c.checklist), f"Q{c.question_no}"), ...)
                              for c in contexts}
    fields["overall_comment"] = (Annotated[str, Field(max_length=200)], ...)
    return create_model("SheetVerdicts", **fields)


# ------------------------------------------------------------------ prompt
def system_prompt(settings: Settings) -> str:
    g = settings.grader
    prompts = settings.resolve(settings.paths.prompts_dir)
    words = dict(mistake_words=g.mistake_max_words, summary_words=SUMMARY_WORDS,
                 comment_words=g.teacher_comment_max_words)
    overall = (prompts / OVERALL_PROMPT_FILE).read_text(encoding="utf-8").strip().format(**words)
    return (prompts / SYSTEM_PROMPT_FILE).read_text(encoding="utf-8").format(overall_instructions=overall, **words)


def exam_block(contexts: list[QuestionContext]) -> str:
    """The marking material - identical for every sheet of an exam (prompt-cache prefix)."""
    parts = []
    for c in contexts:
        lines = [f"### q{c.question_no} ({c.max_marks:g} marks)", f"Question: {c.question}", c.grading_material()]
        if c.comment_material():
            lines.append(f"Notes for the comment only (never change marks): {c.comment_material()}")
        parts.append("\n".join(lines))
    return "EXAM MATERIAL\n\n" + "\n\n".join(parts)


def answers_block(contexts: list[QuestionContext], answers: dict[int, StudentAnswer]) -> str:
    parts = [f"### q{c.question_no}\n{json.dumps(answers[c.question_no].text, ensure_ascii=False)}" for c in contexts]
    return ("STUDENT ANSWERS (OCR)\n\n" + "\n\n".join(parts)
            + "\n\nGive verdicts for: " + ", ".join(f"q{c.question_no} ({len(c.checklist)} points)" for c in contexts))


def build_messages(contexts: list[QuestionContext], answers: dict[int, StudentAnswer],
                   settings: Settings) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt(settings)},
            {"role": "user", "content": exam_block(contexts) + "\n\n" + answers_block(contexts, answers)}]


# ------------------------------------------------------------------ helpers
def clip_words(text: str, n: int) -> str:
    words = " ".join(text.split()).split(" ")
    return " ".join(words[:n]) if len(words) > n else " ".join(words)


def summary_from_checks(checks: list["CheckResult"], marks: float, max_marks: float) -> str:
    """One-line summary from the verdicts (no model tokens), e.g. "1.5/2: covers 1 of 2 points; partly: X."."""
    n = len(checks)
    yes = [c for c in checks if c.verdict == "yes"]
    partly = [c for c in checks if c.verdict == "partly"]
    missing = [c for c in checks if c.verdict == "no"]
    head = f"{marks:g}/{max_marks:g}: "
    if len(yes) == n:
        return head + ("key idea correct." if n == 1 else f"covers all {n} marking points.")
    if not yes and not partly:
        return head + "the expected points are missing."
    text = head + (f"covers {len(yes)} of {n} points" if n > 1 else "key idea only partly correct")
    if partly and n > 1:
        text += "; partly: " + clip_words(partly[0].point, 6)
    if missing and n > 1:
        text += "; missing: " + clip_words(missing[0].point, 6)
    return text + "."


def status_for(marks: float, max_marks: float) -> Status:
    if marks >= max_marks - 1e-9:
        return "correct"
    return "incorrect" if marks <= 1e-9 else "partial"


def _base(ctx: QuestionContext, answer: StudentAnswer | None) -> dict[str, Any]:
    return dict(question_no=ctx.question_no, qtype=ctx.qtype, question=ctx.question, max_marks=ctx.max_marks,
                student_answer=(answer.text if answer else ""), expected=ctx.answer_key,
                ocr_confidence=(answer.confidence if answer and answer.attempted else None),
                context_used=ctx.used, context_label=ctx.label())


def grade_mcq(ctx: QuestionContext, answer: StudentAnswer | None) -> QuestionGrade:
    base = _base(ctx, answer)
    letter = answer.mcq_letter if answer else None
    if not ctx.gradable:
        return QuestionGrade(**base, status="manual_review", grader="none", needs_review=True,
                             review_reasons=[ctx.label()])
    if not letter:
        return QuestionGrade(**base, status="not_attempted", grader="string-match",
                             summary="No option letter was found for this question.")
    right = letter.upper() == ctx.answer_key.upper()
    return QuestionGrade(**base, marks=ctx.max_marks if right else 0.0, status="correct" if right else "incorrect",
                         grader="string-match", summary=f"Chose {letter}; key {ctx.answer_key}.",
                         mistakes=[] if right else [f"Chose {letter}, correct option is {ctx.answer_key}."])


def apply_item(ctx: QuestionContext, answer: StudentAnswer, item: Any, profile: str, settings: Settings,
               escalated: bool = False) -> QuestionGrade:
    g = settings.grader
    checks = [CheckResult(point=c.point, marks=c.marks, verdict=v, awarded=round(c.marks * VERDICT_SHARE[v], 3))
              for c, v in zip(ctx.checklist, item.checks)]
    marks = round(sum(c.awarded for c in checks), 2)
    return QuestionGrade(**_base(ctx, answer), marks=marks, status=status_for(marks, ctx.max_marks), checks=checks,
                         mistakes=[clip_words(m, g.mistake_max_words) for m in item.mistakes if m.strip()][:MAX_MISTAKES],
                         summary=clip_words(summary_from_checks(checks, marks, ctx.max_marks), SUMMARY_WORDS),
                         teacher_comment=clip_words(item.teacher_comment, g.teacher_comment_max_words),
                         confidence=round(float(item.confidence), 3), grader=profile, escalated=escalated)


# ------------------------------------------------------------------ the grader
class Grader:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None,
                 escalate_llm: LLM | None = None) -> None:
        self.settings = settings or get_settings()
        self._llm = llm
        self._escalate_llm = escalate_llm

    @property
    def profile(self) -> str:
        return self.settings.grader.profile

    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm(self.settings)
        return self._llm

    def escalate_llm(self) -> LLM | None:
        name = self.settings.grader.escalate_profile
        if not name or name == self.profile:
            return None
        if self._escalate_llm is None:
            self._escalate_llm = get_llm(self.settings, name)
        return self._escalate_llm

    def _call(self, llm: LLM, profile: str, contexts: list[QuestionContext], answers: dict[int, StudentAnswer],
              calls: list[GraderCall]) -> tuple[Any | None, str]:
        g = self.settings.grader
        model_cls = batch_model(contexts)
        meta = {"task": "grade_batch", "items": [
            {"key": f"q{c.question_no}", "checklist": [p.point for p in c.checklist], "model_answer": c.answer_key,
             "excerpts": c.excerpts() if c.marks_from == "chapter" else "", "answer": answers[c.question_no].text}
            for c in contexts]}
        t = time.perf_counter()
        try:
            out = generate_json(llm, build_messages(contexts, answers, self.settings), model_cls,
                                max_tokens=g.tokens_per_item * len(contexts) + 120, retries=g.max_retries, meta=meta)
            calls.append(GraderCall(profile=profile, questions=[c.question_no for c in contexts],
                                    seconds=round(time.perf_counter() - t, 3), ok=True))
            return out, ""
        except (InvalidModelOutput, RuntimeError, OSError) as exc:
            log.warning("Grader %s failed on Q%s: %s", profile, [c.question_no for c in contexts], exc)
            calls.append(GraderCall(profile=profile, questions=[c.question_no for c in contexts],
                                    seconds=round(time.perf_counter() - t, 3), ok=False, error=str(exc)[:300]))
            return None, str(exc)[:200]

    def _grade_short(self, contexts: list[QuestionContext], answers: dict[int, StudentAnswer],
                     calls: list[GraderCall]) -> tuple[dict[int, QuestionGrade], list[str]]:
        g = self.settings.grader
        grades: dict[int, QuestionGrade] = {}
        overall: list[str] = []
        failed: list[QuestionContext] = []
        for i in range(0, len(contexts), g.batch_size):
            batch = contexts[i : i + g.batch_size]
            out, _ = self._call(self.llm(), self.profile, batch, answers, calls)
            if out is None:
                failed += batch
                continue
            overall.append(out.overall_comment)
            for c in batch:
                grades[c.question_no] = apply_item(c, answers[c.question_no], getattr(out, f"q{c.question_no}"),
                                                   self.profile, self.settings)

        # escalation: low confidence (or a failed call) -> bigger model once; still low -> manual review
        low = [c for c in contexts if c.question_no in grades and grades[c.question_no].confidence < g.escalate_below]
        retry = failed + low
        big = self.escalate_llm() if retry else None
        if big is not None:
            name = g.escalate_profile or ""
            for i in range(0, len(retry), g.batch_size):
                batch = retry[i : i + g.batch_size]
                out, _ = self._call(big, name, batch, answers, calls)
                if out is None:
                    continue
                for c in batch:
                    grades[c.question_no] = apply_item(c, answers[c.question_no], getattr(out, f"q{c.question_no}"),
                                                       name, self.settings, escalated=True)
        for c in failed:
            if c.question_no not in grades:
                grades[c.question_no] = QuestionGrade(**_base(c, answers[c.question_no]), status="manual_review",
                                                      grader="none", needs_review=True,
                                                      review_reasons=["grader output invalid"])
        for q in grades.values():
            if q.status != "manual_review" and q.confidence < g.escalate_below:
                q.needs_review = True
                q.review_reasons.append(f"grader confidence {q.confidence:.2f} < {g.escalate_below:g}"
                                        + (" after escalation" if q.escalated else ""))
        return grades, overall

    def grade_sheet(self, tx: SheetTranscription, contexts: dict[int, QuestionContext]) -> SheetGrade:
        """Grade every question of the key for one transcribed sheet."""
        t0 = time.perf_counter()
        unreadable = self.settings.trocr.still_unreadable
        grades: dict[int, QuestionGrade] = {}
        to_model: list[QuestionContext] = []
        for n, ctx in contexts.items():
            answer = tx.answers.get(n)
            if ctx.qtype == "mcq":
                grades[n] = grade_mcq(ctx, answer)
            elif answer is None or not answer.attempted:
                grades[n] = QuestionGrade(**_base(ctx, answer), status="not_attempted", grader="none",
                                          summary="No answer was found for this question.")
            elif not ctx.gradable:
                grades[n] = QuestionGrade(**_base(ctx, answer), status="manual_review", grader="none",
                                          needs_review=True, review_reasons=[ctx.label()])
            else:
                to_model.append(ctx)
        calls: list[GraderCall] = []
        overall: list[str] = []
        if to_model:
            short, overall = self._grade_short(to_model, tx.answers, calls)
            grades.update(short)
        for q in grades.values():  # unreadable handwriting: the marks may rest on misread text
            if q.ocr_confidence is not None and q.ocr_confidence < unreadable:
                q.needs_review = True
                q.review_reasons.append(f"handwriting hard to read (OCR confidence {q.ocr_confidence:.2f})")

        grades = dict(sorted(grades.items()))
        total = round(sum(q.marks for q in grades.values()), 2)
        max_total = round(sum(q.max_marks for q in grades.values()), 2)
        return SheetGrade(sheet_name=tx.sheet_name, total=total, max_total=max_total, questions=grades,
                          summary=sheet_summary(grades, total, max_total),
                          teacher_comment=clip_words(" ".join(overall[:1]), self.settings.grader.teacher_comment_max_words),
                          needs_review=any(q.needs_review for q in grades.values()), calls=calls,
                          seconds=round(time.perf_counter() - t0, 3))


def sheet_summary(grades: dict[int, QuestionGrade], total: float, max_total: float) -> str:
    """Deterministic one-line summary (no model call)."""
    def nums(status: str) -> str:
        return ", ".join(f"Q{n}" for n, q in grades.items() if q.status == status) or "none"

    pct = 100 * total / max_total if max_total else 0.0
    review = [f"Q{n}" for n, q in grades.items() if q.needs_review]
    return (f"Scored {total:g}/{max_total:g} ({pct:.0f}%). Correct: {nums('correct')}. Partial: {nums('partial')}. "
            f"Incorrect: {nums('incorrect')}. Not attempted: {nums('not_attempted')}."
            + (f" Needs human review: {', '.join(review)}." if review else ""))


# ------------------------------------------------------------------ MOCK grader
def _overlap(answer: str, reference: str) -> float:
    from src.context import tokens

    ref = set(tokens(reference))
    return len(ref & set(tokens(answer))) / len(ref) if ref else 0.0


@register_mock("grade_batch")
def _mock_grade(meta: dict[str, Any]) -> dict[str, Any]:
    """Deterministic stand-in: verdicts from word overlap with each point / the model answer."""
    out: dict[str, Any] = {}
    for item in meta.get("items", []):
        reference = item.get("model_answer") or item.get("excerpts") or ""
        checks = []
        for point in item["checklist"]:
            score = max(_overlap(item["answer"], point), _overlap(item["answer"], reference))
            checks.append("yes" if score >= 0.5 else "partly" if score >= 0.2 else "no")
        short = len(item["answer"].split()) < 3
        out[item["key"]] = {"checks": checks,
                            "mistakes": [] if all(c == "yes" for c in checks) else ["Some key points are missing."],
                            "teacher_comment": "Good start; add the missing key terms from the model answer.",
                            "confidence": 0.5 if short else 0.9}
    out["overall_comment"] = "Mock comment: revise the missing points and write complete sentences."
    return out


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    from src.config import load_settings
    from src.context import ChapterIndex, build_contexts
    from src.keyfile import build_key_from_file

    parser = argparse.ArgumentParser(description="Stage 2: grade a transcription JSON")
    parser.add_argument("transcription", type=Path, help="Stage-1 JSON (python -m src.transcribe ...)")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--chapter", type=Path, nargs="*", default=[])
    parser.add_argument("--profile", help="Grader profile (default: config / GRADER_PROFILE)")
    parser.add_argument("--no-escalate", action="store_true", help="Low confidence -> manual review directly")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    setup_logging()
    settings = load_settings()
    if args.profile:
        settings.grader.profile = args.profile
        settings.grader.get_profile(args.profile)
    if args.no_escalate:
        settings.grader.escalate_profile = None
    tx = SheetTranscription.model_validate_json(args.transcription.read_text(encoding="utf-8"))
    key = build_key_from_file(args.key)
    index = ChapterIndex.from_files(args.chapter, settings) if args.chapter else None
    result = Grader(settings).grade_sheet(tx, build_contexts(key, index, settings))
    for q in result.questions.values():
        verdicts = " ".join(c.verdict for c in q.checks)
        print(f"Q{q.question_no:>2} {q.marks:g}/{q.max_marks:g} {q.status:<13} conf={q.confidence:.2f} "
              f"[{verdicts}] {q.grader}{' (escalated)' if q.escalated else ''}{' REVIEW' if q.needs_review else ''}")
        if q.teacher_comment:
            print(f"     comment: {q.teacher_comment}")
    print(result.summary)
    print("Overall:", result.teacher_comment)
    print("Calls:", [(c.profile, len(c.questions), c.seconds, c.ok) for c in result.calls])
    out = args.out or settings.resolve(settings.paths.results_dir) / f"{tx.sheet_name}.grade.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
