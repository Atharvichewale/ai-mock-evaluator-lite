"""Context for grading, without any database.

Two sources, combined by a fixed precedence rule (agreed with the senior reviewer):

* **Answer key** (JSON, keyed by question number): only that question's entry - model answer, checklist,
  marking note - goes into the prompt. If a key exists, it decides the marks.
* **Chapter material** (PDF / images / text): read once into chunks (text layer, or Stage-1 OCR for scanned
  pages), saved as JSON next to the page cache and keyed by the file's hash; an in-memory BM25 index finds the
  top-k chunks for each question. Optionally the grader model condenses them first.

Precedence per question:

| key | relevant chapter chunks | used          | marks decided by |
|-----|-------------------------|---------------|------------------|
| yes | yes                     | `key+chapter` | key (chunks only enrich the teacher comment) |
| yes | no                      | `key`         | key |
| no  | yes                     | `chapter`     | chapter chunks |
| no  | no                      | `none`        | manual review |

The retrieval query is the question (plus the model answer when there is one) - never the student's answer,
so a wrong answer cannot pull in material that agrees with it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.cache import JsonCache, file_hash, reading_fingerprint
from src.config import Settings, get_settings, setup_logging
from src.llm import LLM, generate_json, register_mock
from src.schemas import AnswerKey, ChecklistItem, ContextUsed, QuestionKey

log = logging.getLogger(__name__)

TEXT_EXTS = {".txt", ".md"}
CHAPTER_VERSION = 1  # bump when chunking changes
MIN_TEXT_CHARS = 40  # a PDF page with less text than this is treated as scanned and OCR'd
SUMMARY_PROMPT_FILE = "summarise_context.txt"
DEFAULT_POINT_PREFIX = "Key idea of the model answer:"  # the one-item checklist QuestionKey builds from a key
COMMENT_NOTE_WORDS = 60  # key+chapter mode: the top chunk, clipped, is enough for an improvement tip

STOPWORDS = frozenset("""
a an the and or of to in on for with by as at from into is are was were be been being it its this that these
those which what who whom whose why how when where does do did can could should would will shall may might must
not no yes than then so such any each every some all both either neither one two three four five also only very
your you their they them he she his her we our us i me my about between under over above below up down out
define explain describe list name give state write elucidate distinguish compare mention discuss briefly short
note notes example examples major main any following used use using called mean means meant
""".split())


# ------------------------------------------------------------------ text helpers
def _stem(word: str) -> str:
    word = re.sub(r"is(e|ed|es|ing|ation|ations)$", r"iz\1", word)  # normalise/normalize -> one form
    for suffix in ("izations", "ization", "ations", "ation", "ings", "ing", "ness", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokens(text: str) -> list[str]:
    """BM25 tokens: lower-case words and numbers, stop words removed, light suffix stemming."""
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def words_count(text: str) -> int:
    return len(text.split())


# ------------------------------------------------------------------ chunks
class Chunk(BaseModel):
    chunk_id: str
    source: str               # file name
    page: int | None = None   # 1-based page for PDFs / images
    section: str = ""         # heading the chunk belongs to (markdown) or "page N"
    text: str


class ChapterFile(BaseModel):
    """Chunks of one chapter file (the cached JSON)."""

    source: str
    file_hash: str
    chunks: list[Chunk] = Field(default_factory=list)
    pages: int = 0
    ocr_pages: int = 0
    seconds: float = 0.0


def split_sections(text: str, default: str = "") -> list[tuple[str, str]]:
    """Markdown-ish text -> [(heading, body)]. Text without headings is one section."""
    sections: list[tuple[str, str]] = []
    heading, body = default, []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$", line)
        if m:
            if " ".join(body).strip():
                sections.append((heading, " ".join(body)))
            heading, body = m.group(1).strip(), []
        else:
            body.append(line.strip())
    if " ".join(body).strip():
        sections.append((heading, " ".join(body)))
    return sections


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Overlapping word windows (a section shorter than `size` stays one chunk)."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def make_chunks(source: str, sections: list[tuple[str, str]], size: int, overlap: int,
                page: int | None = None, start: int = 0) -> list[Chunk]:
    chunks = []
    for heading, body in sections:
        for piece in chunk_words(body, size, overlap):
            chunks.append(Chunk(chunk_id=f"{source}#{start + len(chunks) + 1}", source=source, page=page,
                                section=heading, text=piece))
    return chunks


# ------------------------------------------------------------------ reading chapter files
def _ocr_page_text(image: Any, settings: Settings) -> str:
    """Stage-1 reading of one scanned chapter page (cached by image hash like answer pages)."""
    from src.ocr import get_orientation_fn
    from src.preprocess import preprocess_page
    from src.transcribe import get_page_reader

    if settings.mock_models:
        log.warning("MOCK mode cannot read scanned chapter pages; use .md/.txt or a PDF with a text layer")
        return ""
    page = preprocess_page(image, settings.preprocess, 0, get_orientation_fn(settings))
    if page.is_blank:
        return ""
    reading, _ = get_page_reader(settings).read(page, hint=None)
    return "\n".join(ln.text for ln in sorted(reading.lines, key=lambda ln: (ln.bbox.y0, ln.bbox.x0)) if ln.text)


def read_chapter_file(path: Path | str, settings: Settings) -> ChapterFile:
    """Chunk one chapter file: .md/.txt as text, PDF pages by text layer (OCR if scanned), images by OCR."""
    from src.preprocess import IMAGE_EXTS, load_pages

    path = Path(path)
    cfg = settings.context
    t0 = time.perf_counter()
    out = ChapterFile(source=path.name, file_hash=file_hash(path))
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTS:
        out.chunks = make_chunks(path.name, split_sections(path.read_text(encoding="utf-8", errors="replace")),
                                 cfg.chunk_words, cfg.chunk_overlap)
        out.pages = 1
    elif suffix == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            texts = [page.get_text("text") for page in doc]
        out.pages = len(texts)
        scanned = [i for i, t in enumerate(texts) if len(t.strip()) < MIN_TEXT_CHARS]
        if scanned:
            images = load_pages(path, settings.pdf.max_side)
            for i in scanned:
                texts[i] = _ocr_page_text(images[i], settings)
            out.ocr_pages = len(scanned)
        for i, text in enumerate(texts):
            out.chunks += make_chunks(path.name, split_sections(text, f"page {i + 1}"), cfg.chunk_words,
                                      cfg.chunk_overlap, page=i + 1, start=len(out.chunks))
    elif suffix in IMAGE_EXTS:
        image = load_pages(path, settings.pdf.max_side)[0]
        out.chunks = make_chunks(path.name, [("page 1", _ocr_page_text(image, settings))], cfg.chunk_words,
                                 cfg.chunk_overlap, page=1)
        out.pages = out.ocr_pages = 1
    else:
        raise ValueError(f"Unsupported chapter file '{path.name}': use PDF, an image, .md or .txt")
    out.seconds = round(time.perf_counter() - t0, 3)
    log.info("Chapter %s: %d chunk(s) from %d page(s) (%d OCR'd) in %.1f s", path.name, len(out.chunks),
             out.pages, out.ocr_pages, out.seconds)
    return out


def chapter_fingerprint(settings: Settings) -> str:
    parts = {"chunk_words": settings.context.chunk_words, "overlap": settings.context.chunk_overlap,
             "reading": reading_fingerprint(settings), "version": CHAPTER_VERSION}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def load_chapter_file(path: Path | str, settings: Settings) -> tuple[ChapterFile, bool]:
    """Chunks of one chapter file, from the cache when this exact file was read before. Returns (chunks, hit)."""
    cache = JsonCache(settings.resolve(settings.paths.cache_dir), f"chapters/{chapter_fingerprint(settings)}")
    key = file_hash(path)
    if (hit := cache.get(key, ChapterFile)) is not None:
        return hit, True
    chapter = read_chapter_file(path, settings)
    cache.put(key, chapter)
    return chapter, False


# ------------------------------------------------------------------ BM25 index
class RetrievedChunk(Chunk):
    score: float


class ChapterIndex:
    """In-memory BM25 (rank_bm25.BM25Okapi) over the chunks of one or more chapter files."""

    def __init__(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._bm25 = BM25Okapi([tokens(f"{c.section} {c.text}") or ["_"] for c in chunks]) if chunks else None

    @classmethod
    def from_files(cls, paths: list[Path | str], settings: Settings | None = None) -> "ChapterIndex":
        settings = settings or get_settings()
        chunks: list[Chunk] = []
        for p in paths:
            chapter, hit = load_chapter_file(p, settings)
            log.info("Chapter %s: %d chunk(s)%s", chapter.source, len(chapter.chunks), " (cache)" if hit else "")
            chunks += chapter.chunks
        return cls(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int = 3, min_score: float = 0.5, min_relative: float = 0.0) -> list[RetrievedChunk]:
        """Top-k chunks with score >= max(min_score, min_relative x best score), best first."""
        q = tokens(query)
        if self._bm25 is None or not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        floor = max(min_score, min_relative * float(scores[order[0]])) if order else min_score
        return [RetrievedChunk(**self.chunks[i].model_dump(), score=round(float(scores[i]), 3))
                for i in order if scores[i] >= floor]


# ------------------------------------------------------------------ per-question context
class ContextSummary(BaseModel):
    summary: str = Field(description="The facts from the excerpts that answer the question, in plain sentences")


class QuestionContext(BaseModel):
    """What the grader sees for one question, and which source decides the marks (shown in the report)."""

    question_no: int
    qtype: str
    question: str = ""
    max_marks: float
    used: ContextUsed
    marks_from: Literal["key", "chapter", "manual"]
    answer_key: str = ""
    checklist: list[ChecklistItem] = Field(default_factory=list)
    rubric_note: str = ""
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    summary: str = ""
    note: str = ""

    @property
    def gradable(self) -> bool:
        return self.marks_from != "manual"

    def excerpts(self) -> str:
        if self.summary:
            return self.summary
        return "\n".join(f"[{i}] ({c.source}{f' p.{c.page}' if c.page else ''}, {c.section}) {c.text}"
                         for i, c in enumerate(self.chunks, 1))

    def grading_material(self) -> str:
        """The text the marks are decided against (key entry, or chapter excerpts in chapter mode)."""
        if self.marks_from == "key":
            parts = [f"Model answer: {self.answer_key}"] if self.answer_key else []
            points = ["the key idea of the model answer" if c.point.startswith(DEFAULT_POINT_PREFIX) else c.point
                      for c in self.checklist]  # do not repeat the model answer (prompt tokens)
            parts.append("Checklist: " + "; ".join(f"({i}) {p} [{c.marks:g}]"
                                                   for i, (p, c) in enumerate(zip(points, self.checklist), 1)))
            if self.rubric_note:
                parts.append(f"Marking note: {self.rubric_note}")
            return "\n".join(parts)
        if self.marks_from == "chapter":
            return ("Chapter excerpts (judge only against these, not outside knowledge):\n" + self.excerpts()
                    + "\nChecklist: " + "; ".join(f"({i}) {c.point} [{c.marks:g}]"
                                                  for i, c in enumerate(self.checklist, 1)))
        return ""

    def comment_material(self) -> str:
        """Chapter excerpts that may enrich the teacher comment (key+chapter mode only; never change marks)."""
        if self.used != "key+chapter":
            return ""
        if self.summary:
            return self.summary
        top = self.chunks[0]
        words = top.text.split()
        return f"({top.source}, {top.section}) " + " ".join(words[:COMMENT_NOTE_WORDS]) + (
            " ..." if len(words) > COMMENT_NOTE_WORDS else "")

    def label(self) -> str:
        """Short description for the app table / JSON report."""
        refs = ", ".join(f"{c.source}{f' p.{c.page}' if c.page else ''} '{c.section}' ({c.score:.1f})"
                         for c in self.chunks)
        return {
            "key": "Answer key",
            "key+chapter": f"Answer key (marks); chapter for the comment only: {refs}",
            "chapter": f"Chapter material: {refs}",
            "none": "No key and no relevant chapter material: manual review",
        }[self.used] + (f" - {self.note}" if self.note else "")


def chapter_checklist(max_marks: float) -> list[ChecklistItem]:
    """Generic checklist for chapter mode (no key): core idea + supporting detail, half the marks each."""
    if max_marks < 2:
        return [ChecklistItem(point="Answers the question correctly, as the chapter excerpts state", marks=max_marks)]
    half = max_marks / 2
    return [ChecklistItem(point="States the core idea the question asks for, as in the chapter excerpts", marks=half),
            ChecklistItem(point="Explains or supports it with relevant detail from the chapter excerpts",
                          marks=max_marks - half)]


def build_context(q: QuestionKey, index: ChapterIndex | None, settings: Settings) -> QuestionContext:
    """Apply the precedence rule to one question."""
    cfg = settings.context
    base = dict(question_no=q.question_no, qtype=q.qtype, question=q.question, max_marks=q.max_marks)
    if q.qtype == "mcq":  # string match against the key letter; chapter material is never needed
        if q.has_key:
            return QuestionContext(**base, used="key", marks_from="key", answer_key=q.answer_key)
        return QuestionContext(**base, used="none", marks_from="manual", note="MCQ without a key letter")
    chunks: list[RetrievedChunk] = []
    if index is not None and len(index):
        query = f"{q.question} {q.answer_key}" if q.has_key else q.question
        chunks = index.search(query, cfg.bm25_top_k, cfg.min_bm25_score, cfg.min_relative_score)
    if q.has_key:
        return QuestionContext(**base, used="key+chapter" if chunks else "key", marks_from="key",
                               answer_key=q.answer_key, checklist=q.checklist, rubric_note=q.rubric_note,
                               chunks=chunks)
    if chunks:
        return QuestionContext(**base, used="chapter", marks_from="chapter", checklist=chapter_checklist(q.max_marks),
                               rubric_note=q.rubric_note, chunks=chunks)
    note = "no chapter material given" if index is None or not len(index) else "no chapter chunk matched the question"
    return QuestionContext(**base, used="none", marks_from="manual", note=note)


def build_contexts(key: AnswerKey, index: ChapterIndex | None = None, settings: Settings | None = None,
                   llm: LLM | None = None) -> dict[int, QuestionContext]:
    """Context for every question of the key (questions without an answer have an entry with no key)."""
    settings = settings or get_settings()
    contexts = {n: build_context(q, index, settings) for n, q in sorted(key.questions.items())}
    if settings.context.summarise:
        todo = [c for c in contexts.values() if c.chunks]
        if todo:
            if llm is None:
                from src.llm import get_llm

                llm = get_llm(settings)
            for ctx in todo:
                ctx.summary = summarise(ctx, llm, settings)
    return contexts


# ------------------------------------------------------------------ optional summarisation ("LLM 1")
def _summary_prompt(settings: Settings) -> str:
    path = settings.resolve(settings.paths.prompts_dir) / SUMMARY_PROMPT_FILE
    return path.read_text(encoding="utf-8")


def summarise(ctx: QuestionContext, llm: LLM, settings: Settings) -> str:
    """Condense the retrieved chunks to the facts that answer the question (fewer prompt tokens per sheet)."""
    n = settings.context.summary_max_words
    prompt = _summary_prompt(settings).format(question=ctx.question, max_words=n,
                                              excerpts="\n".join(f"[{i}] {c.text}" for i, c in enumerate(ctx.chunks, 1)))
    try:
        res = generate_json(llm, [{"role": "user", "content": prompt}], ContextSummary, max_tokens=2 * n + 64,
                            retries=settings.grader.max_retries,
                            meta={"task": "summarise_context", "chunks": [c.text for c in ctx.chunks], "max_words": n})
    except Exception as exc:  # noqa: BLE001 - fall back to the raw chunks
        log.warning("Q%d: context summary failed (%s); using the chunks", ctx.question_no, exc)
        return ""
    return " ".join(res.summary.split()[:n])


@register_mock("summarise_context")
def _mock_summary(meta: dict[str, Any]) -> dict[str, Any]:
    words = " ".join(meta.get("chunks", [])).split()
    return {"summary": " ".join(words[: int(meta.get("max_words", 80))])}


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    from src.config import load_settings

    parser = argparse.ArgumentParser(description="Show the grading context per question")
    parser.add_argument("--key", type=Path, required=True, help="Answer-key JSON (or a key text file)")
    parser.add_argument("--chapter", type=Path, nargs="*", default=[], help="Chapter files (PDF, images, .md, .txt)")
    parser.add_argument("--questions", type=int, nargs="*", help="Only these question numbers")
    parser.add_argument("--no-key", action="store_true", help="Drop the model answers (chapter mode)")
    args = parser.parse_args(argv)
    setup_logging()
    settings = load_settings()

    from src.keyfile import build_key_from_file

    key = build_key_from_file(args.key)
    if args.no_key:
        key = AnswerKey(exam=key.exam, questions={
            n: q.model_copy(update={"answer_key": "", "checklist": [], "rubric_note": ""})
            for n, q in key.questions.items() if q.qtype != "mcq"})
    index = ChapterIndex.from_files(args.chapter, settings) if args.chapter else None
    for n, ctx in build_contexts(key, index, settings).items():
        if args.questions and n not in args.questions:
            continue
        print(f"Q{n} [{ctx.used} -> marks from {ctx.marks_from}] {ctx.question}")
        print(f"   {ctx.label()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
