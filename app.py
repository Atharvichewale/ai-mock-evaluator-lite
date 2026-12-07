"""Gradio app: answer sheet + answer key and/or chapter notes -> marks, feedback, integrity flags, annotated pages.

    python app.py                    # local (config: app.server_port)
    MOCK_MODELS=1 python app.py      # laptop demo with fake models (no downloads)
    python app.py --share            # temporary public Gradio link

Marks come from the answer key when given. Questions without an answer are graded against the uploaded chapter /
notes (BM25 excerpts, shown per question); with neither they go to manual review. Integrity checks only flag.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from src.config import get_settings, setup_logging
from src.keyfile import KeyFileError, build_key_from_file, build_key_from_text, read_text_file, split_sections
from src.pipeline import EvaluationReport, Evaluator
from src.preprocess import IMAGE_EXTS
from src.schemas import AnswerKey

log = logging.getLogger("app")

STATUS = {"correct": "✅ correct", "partial": "🟠 partial", "incorrect": "❌ incorrect",
          "not_attempted": "— not attempted", "manual_review": "⏳ manual review"}
SHEET_TYPES = [".pdf", *sorted(IMAGE_EXTS)]
KEY_TYPES = [".json", ".txt", ".md", ".pdf"]
CHAPTER_TYPES = [".md", ".txt", ".pdf"]
_evaluator: Evaluator | None = None


def get_evaluator() -> Evaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = Evaluator()
    return _evaluator


# ------------------------------------------------------------------ inputs
def make_key(questions: str, answers: str, max_marks: str, key_file: str | None) -> AnswerKey:
    s = get_settings()
    if key_file and Path(key_file).suffix.lower() == ".json":
        return build_key_from_file(key_file)
    return build_key_from_text(questions, answers, max_marks, default_marks=s.app.default_max_marks, exam="app")


def load_key_file(path: str | None) -> tuple:
    """A text / PDF key fills the boxes; a JSON key is used as it is (the boxes are then ignored)."""
    if not path:
        return gr.update(), gr.update(), gr.update()
    if Path(path).suffix.lower() == ".json":
        try:
            key = build_key_from_file(path)
        except (ValueError, OSError) as exc:
            raise gr.Error(f"Answer key JSON: {exc}") from exc
        gr.Info(f"Using the JSON key ({len(key.questions)} questions, {key.total_marks:g} marks); "
                "the text boxes are ignored.")
        return gr.update(), gr.update(), gr.update()
    try:
        parts = split_sections(read_text_file(path))
    except KeyFileError as exc:
        raise gr.Error(str(exc)) from exc
    return parts.get("questions", ""), parts.get("answers", gr.update()), parts.get("marks", gr.update())


# ------------------------------------------------------------------ outputs
def score_markdown(r: EvaluationReport) -> str:
    g = r.grade
    pct = 100 * g.total / g.max_total if g.max_total else 0.0
    counts = {k: sum(q.status == k for q in g.questions.values()) for k in STATUS}
    mode = "MOCK models" if r.mock_models else f"grader `{r.grader_profile}`"
    return (f"## {r.sheet_name}: **{r.score}** ({pct:.0f}%)\n\n"
            + " · ".join(f"{STATUS[k].split()[0]} {v}" for k, v in counts.items() if v)
            + f" · {r.seconds.get('total', 0):.0f} s ({mode})\n\n{g.summary}")


def integrity_markdown(r: EvaluationReport) -> str:
    i = r.integrity
    if i is None:
        return "**Integrity checks:** off"
    head = ("### ⚠️ Integrity: needs human review" if i.needs_review else
            "### Integrity: no concerns" if not i.flags else "### Integrity: notes only (no review needed)")
    lines = [head, "_Flags only: the sheet is never rejected automatically._"]
    lines += [f"- **{f.check}** ({f.severity}{f', page {f.page}' if f.page else ''}): {f.message}" for f in i.flags]
    if i.ai_probabilities:
        lines.append(f"- AI-image detector, P(generated) per page: "
                     + ", ".join(f"{p:.2f}" for p in i.ai_probabilities))
    return "\n".join(lines)


def overall_markdown(r: EvaluationReport) -> str:
    review = [f"Q{n}: {'; '.join(q.review_reasons)}" for n, q in r.grade.questions.items() if q.needs_review]
    out = f"### Teacher comment\n{r.grade.teacher_comment or '-'}"
    if review:
        out += "\n\n### Needs a teacher's check\n" + "\n".join(f"- {x}" for x in review)
    return out


def report_table(r: EvaluationReport) -> pd.DataFrame:
    rows = []
    for n, q in r.grade.questions.items():
        answer = q.student_answer or "-"
        rows.append({  # what a teacher scans first comes first; the full answer text is in the JSON report
            "Q": n,
            "Type": q.qtype.upper(),
            "Status": STATUS[q.status] + (" (check)" if q.needs_review and q.status != "manual_review" else ""),
            "Marks": f"{q.marks:g}/{q.max_marks:g}",
            "Context used": r.contexts[n].label if n in r.contexts else "-",
            "Summary": q.summary,
            "Teacher comment": q.teacher_comment,
            "Student answer (OCR)": answer if len(answer) <= 90 else answer[:87].rstrip() + "...",
            "Mistakes": "\n".join(f"• {m}" for m in q.mistakes) or "-",
            "Checklist": "\n".join(f"{c.verdict}: {c.point} ({c.awarded:g}/{c.marks:g})" for c in q.checks) or "-",
            "Graded by": q.grader + (" (escalated)" if q.escalated else ""),
        })
    return pd.DataFrame(rows)


def evaluate(files, questions: str, answers: str, max_marks: str, key_file: str | None, chapter_files,
             exam: str, progress: gr.Progress = gr.Progress()) -> tuple:
    paths = [files] if isinstance(files, str) else list(files or [])
    if not paths:
        raise gr.Error("Upload the student's answer sheet (a PDF, or one image per page) first.")
    try:
        key = make_key(questions, answers, max_marks, key_file)
    except (KeyFileError, ValueError, OSError) as exc:
        raise gr.Error(f"Answer key / questions: {exc}") from exc
    if not key.questions:
        raise gr.Error("Give the questions (and ideally the answer key and max marks), or upload a key file.")
    chapters = [Path(p) for p in ([chapter_files] if isinstance(chapter_files, str) else chapter_files or [])]
    if not chapters and any(not q.has_key for q in key.questions.values()):
        gr.Warning("Some questions have no answer and no chapter notes were given: they go to manual review.")
    progress(0.1, desc="Reading, checking and grading the sheet (CPU: about 1-3 minutes)")
    out = Path(tempfile.mkdtemp(prefix="evaluation_"))
    try:
        r = get_evaluator().evaluate(paths, key, chapter_files=chapters, out_dir=out, exam=exam.strip() or None)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - shown to the user, full trace in the log
        log.exception("Evaluation failed")
        raise gr.Error(f"Evaluation failed: {exc}") from exc
    pages, combined = r.annotated[:-1], r.annotated[-1:]
    downloads = [str(out / f"{r.sheet_name}_report.json"), *combined]
    return (score_markdown(r), integrity_markdown(r), overall_markdown(r), report_table(r), pages, downloads)


# ------------------------------------------------------------------ UI
def build_ui() -> gr.Blocks:
    s = get_settings()
    samples, data = s.resolve(s.paths.samples_dir), s.resolve(s.paths.data_dir)
    chapter_dir = s.resolve(s.paths.chapter_dir)
    mode = "MOCK mode (fake models)" if s.mock_models else f"grader: {s.grader.profile}, CPU"

    with gr.Blocks(title="AI Mock Evaluator Lite") as demo:
        gr.Markdown(
            "# 📝 AI Mock Evaluator Lite\n"
            "**1.** Upload the answer sheet · **2.** give the answer key and/or chapter notes · **3.** Evaluate. "
            "The answer key decides the marks; chapter notes grade only questions without a key answer and "
            f"otherwise just enrich the comment. Integrity checks flag, never reject. <small>({mode})</small>")
        with gr.Row(equal_height=False):
            with gr.Column():
                sheet_in = gr.File(label="1. Answer sheet: a PDF or images (one per page, in order)",
                                   file_count="multiple", file_types=SHEET_TYPES, type="filepath")
                exam_in = gr.Textbox(label="Exam id (optional: duplicate pages are compared within one exam)",
                                     placeholder="e.g. physics-unit-test-3")
            with gr.Column():
                q_in = gr.Textbox(label="2a. Questions", lines=5,
                                  placeholder="1. What is photosynthesis?\n2. Which gas do plants absorb? "
                                              "A. O2  B. CO2\n3. Define osmosis.")
                k_in = gr.Textbox(label="2b. Answer key / model answers (optional per question)", lines=5,
                                  placeholder="1. Green plants make glucose from CO2 and water using light...\n2. B")
                m_in = gr.Textbox(label="2c. Max marks", placeholder="5   or   2, 1, 3   or   1: 2, 2: 1")
            with gr.Column():
                k_file = gr.File(label="…or upload the key (.json in our format, or .txt / .pdf with sections)",
                                 file_types=KEY_TYPES, type="filepath")
                ch_in = gr.File(label="2d. Chapter / notes (.md .txt .pdf; scanned pages are OCR'd)",
                                file_count="multiple", file_types=CHAPTER_TYPES, type="filepath")
        run = gr.Button("3. Evaluate", variant="primary", size="lg")

        examples = []
        if (samples / "Student_answer.pdf").exists():
            examples.append(("Demo: 3 short answers + key + science notes",
                             [str(samples / "Student_answer.pdf")], str(samples / "demo_answer_key.json"),
                             [str(chapter_dir / "synthetic_science.md")]))
        if (samples / "biology_phone_photo.jpg").exists():
            examples.append(("Demo: biology phone photo + question paper",
                             [str(samples / "biology_phone_photo.jpg")], str(samples / "biology_question_paper.txt"),
                             []))
        for p in sorted(samples.glob("Student_[0-9]*.pdf")):
            examples.append((f"Dataset exam: {p.stem} (35 questions)", [str(p)], str(data / s.dataset.key_json),
                             [str(chapter_dir / "synthetic_data_science.md")]))
        with gr.Accordion("Examples", open=False):
            with gr.Row():
                buttons = [(gr.Button(label, size="sm"), sheet, key, ch) for label, sheet, key, ch in examples]

        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                score = gr.Markdown()
                overall = gr.Markdown()
            with gr.Column(scale=1):
                integrity = gr.Markdown()
                downloads = gr.File(label="Download: JSON report + annotated sheet", file_count="multiple")
        table = gr.Dataframe(label="Per question (with the context used)", wrap=True, interactive=False)
        gallery = gr.Gallery(label="Annotated sheet", columns=2, height="auto", object_fit="contain")

        k_file.upload(load_key_file, inputs=k_file, outputs=[q_in, k_in, m_in])
        run.click(evaluate, inputs=[sheet_in, q_in, k_in, m_in, k_file, ch_in, exam_in],
                  outputs=[score, integrity, overall, table, gallery, downloads])

        def fill(sheet: list[str], key: str, ch: list[str]) -> tuple:
            if key.endswith(".json"):
                return sheet, "", "", "", key, ch
            parts = split_sections(read_text_file(key))
            return sheet, parts.get("questions", ""), parts.get("answers", ""), parts.get("marks", ""), None, ch

        for btn, sheet, key, ch in buttons:
            btn.click(lambda a=sheet, b=key, c=ch: fill(a, b, c), outputs=[sheet_in, q_in, k_in, m_in, k_file, ch_in])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Mock Evaluator Lite web app")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    setup_logging()
    s = get_settings()
    build_ui().queue(default_concurrency_limit=1).launch(   # one sheet at a time: CPU-bound
        share=s.app.share or args.share, server_port=args.port or s.app.server_port, server_name="0.0.0.0",
        theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
