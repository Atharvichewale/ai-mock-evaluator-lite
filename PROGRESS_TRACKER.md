# Progress tracker

Lower-cost redesign of [ai-mock-evaluator](https://github.com/Atharvichewale/ai-mock-evaluator): CPU-only
production, open-source models only, no vector database. Newest entries first.
"Measured" = observed in a run; everything else is an estimate until a run confirms it.

## Steps

| # | Step | State |
|---|---|---|
| 1 | Scaffold, config.yaml, MOCK mode, data prep, answer-key JSON with checklist rubric | **Done** (2026-12-03) |
| 2 | `src/transcribe.py`: PaddleOCR → TrOCR on low-confidence lines → optional VLM; cache by image hash | Next |
| 3 | `src/context.py`: key mode + chapter mode (BM25), synthetic chapter | |
| 4 | `src/grade.py`: MCQ string match, one llama.cpp call per sheet, JSON schema, escalation | |
| 5 | `src/integrity.py`: EXIF, pHash duplicates, AI-image detector, OCR consistency (flags only) | |
| 6 | `src/annotate.py`, `src/pipeline.py`, `app.py` (Gradio) | |
| 7 | Tests (MOCK mode) | Ongoing per step |
| 8 | `scripts/benchmark.py` + `data/labels/` template | |
| 9 | Kaggle CPU notebook | |
| 10 | `scripts/estimate_cost.py` + `docs/DEPLOYMENT.md` | |
| 11 | README (Mermaid diagram, decisions, risks, results) | |

## Decisions (agreed 2026-12-03)

- **Production: CPU only.** PaddleOCR (PP-OCRv5 mobile) + TrOCR (`microsoft/trocr-base-handwritten`, MIT) on
  low-confidence handwritten lines. VLM fallback (Qwen3.5-2B GGUF, Apache-2.0) optional, off by default.
- **Graders compared** (4-bit GGUF, llama-cpp-python, temperature 0, JSON schema): Qwen3-1.7B,
  Qwen3-4B-Instruct-2507, Qwen3.5-2B, Qwen3.5-4B (all Apache-2.0); Phi-4-mini (MIT) if time allows. First
  comparison with `--limit 4`. Gemma 3 excluded (Gemma Terms of Use, not OSI open source).
- **Context:** key decides marks when present; chapter chunks (BM25 top-k) grade when only chapter material
  exists; with both, chapter chunks only enrich the teacher comment; neither -> manual review. Shown per question.
- **Integrity:** flags only, never auto-rejects. AI-image detector default `Tamarillo/ai-image-forensics-guard-tiny`
  (Apache-2.0); `umm-maybe/AI-image-detector` optional (licence metadata CC-BY-4.0 vs card text CC BY-ND 4.0,
  deprecated by its author).
- **Feedback length:** mistakes short (<= 12 words); teacher comment up to ~25 words with one concrete
  improvement tip.
- **Volume default:** 5,000 sheets/month (~170/day), configurable.

## Log

### Step 1 (2026-12-03)
- Scaffold: `config.yaml` (every model + threshold, 5 grader profiles with model-card links and licences),
  `src/config.py` (env overrides `MOCK_MODELS`, `GRADER_PROFILE`, `DATA_PDF_DIR`, `CACHE_DIR`; fails fast on an
  unknown profile), `src/schemas.py`, `src/keyfile.py`.
- **Checklist rubric:** each short answer's key is a list of points with marks (adding up to max marks). The
  grader will judge each point yes / partly / no and code computes the marks, so the small model does no
  arithmetic. Dataset checklists written from the teacher-calibrated notes (old repo, Student_1/2 only).
- `data/answer_key.json` built by `scripts/build_key.py` (`--teacher-mcq-key` for Q1 = D as the teacher marked).
- Questions without a key are no longer graded from the model's own knowledge (old repo did, flagged); they use
  chapter material or go to manual review.
- Fixed an inherited parser bug: a short answer such as "A cat" was read as MCQ option A.
- Privacy: `.gitignore` keeps raw CSVs with names (`Student_MCQ.csv`, `file.txt`,
  `Teacher_manual_marks_Anonymized.csv`), all dataset PDFs and copyrighted chapter material out of git.
- Public sample added: `data/samples/Student_answer.pdf` + `demo_answer_key.txt` (owner's own handwriting).
- Found: `data/chapter/physics.pdf` is only the textbook front matter, not Chapter 1 -> synthetic chapter first.
