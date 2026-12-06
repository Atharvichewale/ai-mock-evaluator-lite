"""Context modes (no database): answer key, chapter chunks + BM25, and the precedence rule."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ROOT_DIR, load_settings
from src.context import (ChapterIndex, Chunk, build_context, build_contexts, chunk_words, load_chapter_file,
                         split_sections, tokens)
from src.schemas import AnswerKey, QuestionKey

CHAPTER_DIR = ROOT_DIR / "data" / "chapter"
DS_CHAPTER = CHAPTER_DIR / "synthetic_data_science.md"
SCIENCE_CHAPTER = CHAPTER_DIR / "synthetic_science.md"


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    return load_settings()


def short(n: int, question: str, answer: str = "", marks: float = 2.0) -> QuestionKey:
    return QuestionKey(question_no=n, qtype="short", question=question, answer_key=answer, max_marks=marks)


def test_tokens_drop_stopwords_and_unify_spelling():
    assert tokens("Define Normalisation of data") == tokens("normalization data")
    assert "what" not in tokens("What is regression?")


def test_chunking_overlaps_and_keeps_sections():
    words = " ".join(f"w{i}" for i in range(250))
    pieces = chunk_words(words, size=120, overlap=30)
    assert len(pieces) == 3 and pieces[1].split()[0] == "w90" and pieces[-1].split()[-1] == "w249"
    assert split_sections("intro\n# A\none two\n## B\nthree") == [("", "intro"), ("A", "one two"), ("B", "three")]


def test_chapter_cache_hit(settings):
    first, hit1 = load_chapter_file(SCIENCE_CHAPTER, settings)
    second, hit2 = load_chapter_file(SCIENCE_CHAPTER, settings)
    assert (hit1, hit2) == (False, True) and first.chunks == second.chunks and first.chunks


def test_text_pdf_chapter_is_chunked_per_page(settings, tmp_path):
    import pymupdf

    pdf = tmp_path / "notes.pdf"
    doc = pymupdf.open()
    for body in ("Gradient descent minimises the cost function step by step along the negative gradient.",
                 "K-Means divides the data into K clusters around centroids chosen by the algorithm."):
        doc.new_page().insert_text((72, 72), body, fontsize=11)
    doc.save(pdf)
    chapter, _ = load_chapter_file(pdf, settings)
    assert [c.page for c in chapter.chunks] == [1, 2] and chapter.ocr_pages == 0


def test_bm25_finds_the_right_section_for_every_dataset_question(settings):
    """Chapter mode on the 15 short answers: the top chunk is the section written for that topic."""
    expected = {21: "Supervised learning", 22: "Overfitting and underfitting", 23: "Regression analysis",
                24: "Challenges in machine learning", 25: "What data science is used for", 26: "Types of data",
                27: "Outliers", 28: "Data pre-processing", 29: "Normalisation and distance-based algorithms",
                30: "Discretisation of continuous attributes", 31: "Unsupervised learning and K-Means",
                32: "Hyperparameters", 33: "Gradient descent", 34: "Support vector machines and margins",
                35: "Kernels and the RBF kernel"}
    key = AnswerKey.load(ROOT_DIR / "data" / "answer_key.json")
    index = ChapterIndex.from_files([DS_CHAPTER], settings)
    for n, section in expected.items():
        hits = index.search(key.questions[n].question, k=3, min_score=0.5)
        assert hits and hits[0].section == section, (n, [h.section for h in hits])


def test_precedence_rule(settings):
    index = ChapterIndex.from_files([SCIENCE_CHAPTER], settings)
    keyed = build_context(short(1, "What is photosynthesis?", "Plants make glucose using light."), index, settings)
    assert keyed.used == "key+chapter" and keyed.marks_from == "key"
    assert "Model answer" in keyed.grading_material() and "Chapter excerpts" not in keyed.grading_material()
    assert "chlorophyll" in keyed.comment_material()

    chapter_only = build_context(short(2, "State Newton's first law of motion."), index, settings)
    assert chapter_only.used == "chapter" and chapter_only.marks_from == "chapter"
    assert chapter_only.chunks[0].section == "Newton's first law of motion"
    assert sum(c.marks for c in chapter_only.checklist) == 2.0 and chapter_only.comment_material() == ""

    key_only = build_context(short(3, "What is the capital of France?", "Paris", 1.0), index, settings)
    assert key_only.used == "key" and not key_only.chunks

    nothing = build_context(short(4, "What is the capital of France?"), index, settings)
    assert nothing.used == "none" and nothing.marks_from == "manual" and not nothing.gradable
    assert build_context(short(5, "Anything?"), None, settings).note == "no chapter material given"

    mcq = QuestionKey(question_no=6, qtype="mcq", question="Pick one", answer_key="B", max_marks=1)
    assert build_context(mcq, index, settings).used == "key"


def test_retrieval_ignores_unrelated_material(settings):
    index = ChapterIndex([Chunk(chunk_id="x#1", source="x", section="Cooking", text="Boil the rice for ten minutes.")])
    assert index.search("Define gradient descent", k=3) == []


def test_optional_summary_uses_grader_model(settings):
    settings.context.summarise = True
    settings.context.summary_max_words = 12
    key = AnswerKey(questions={1: short(1, "What is photosynthesis?")})
    ctx = build_contexts(key, ChapterIndex.from_files([SCIENCE_CHAPTER], settings), settings)[1]
    assert ctx.used == "chapter" and 0 < len(ctx.summary.split()) <= 12
    assert ctx.summary in ctx.grading_material()


def test_build_chapter_script_previews_context_rule(tmp_path, monkeypatch, capsys):
    from scripts.build_chapter import main

    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    root = Path(__file__).resolve().parent.parent
    assert main([str(root / "data/chapter/synthetic_science.md"),
                 "--key", str(root / "data/samples/demo_answer_key.json")]) == 0
    out = capsys.readouterr().out
    assert "key+chapter" in out and "Photosynthesis" in out


def test_prompt_files_named_as_in_the_brief():
    root = Path(__file__).resolve().parent.parent / "prompts"
    for name in ("grade_sheet.txt", "summarise_chunks.txt", "overall.txt"):
        assert (root / name).exists(), name
