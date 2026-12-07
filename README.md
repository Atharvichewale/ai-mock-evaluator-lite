# AI Mock Evaluator Lite

Grades handwritten mock-test answer sheets **on CPU only**, with **open-source models only** and **no vector
database**. It is a lower-cost redesign of [ai-mock-evaluator](https://github.com/Atharvichewale/ai-mock-evaluator)
(the GPU version) that aims to keep its grading accuracy.

A teacher uploads a sheet (scanned PDF or phone photos) together with an answer key and/or chapter notes. The app
returns:
- marks and a short comment per question;
- a teacher comment for the whole sheet;
- integrity flags;
- the sheet annotated with ticks, crosses and marks.

![App: upload and settings](docs/images/app_upload.png)

*Screenshots are from MOCK mode (fake models, used for the UI and tests): the reading and marks in them are not
real results. Real results are in [Results](#results).*

## App flow

1. **Upload** the answer sheet: a PDF, or one photo per page. Phone photos are flattened, de-shadowed and rotated.
2. **Give the context**: an answer key (typed or as a file), chapter / notes files, or both. Questions without a key
   answer can still be graded from the chapter notes.
3. **Evaluate**. The app shows:
   - the score and the integrity flags;
   - a per-question table: status, marks, **which context was used**, a summary, the teacher comment, the
     student's answer as read, mistakes and checklist verdicts;
   - the annotated pages;
   - a JSON report to download.

![Results: score, integrity, and the per-question table with the context used (MOCK mode)](docs/images/app_results.png)

![Annotated sheet: tick / partial / review marks, marks per question, total box (MOCK mode)](docs/images/annotated_sheet.png)

## Architecture

```mermaid
flowchart LR
    A[Answer sheet<br/>PDF / photos] --> P[Preprocess<br/>flatten, deskew, de-shadow]
    P --> S1[Stage 1: transcribe<br/>PaddleOCR PP-OCRv5 mobile<br/>-> TrOCR on low-confidence lines<br/>-> optional VLM]
    S1 -->|JSON per page,<br/>cached by image hash| T[Answers per question<br/>+ boxes]
    P --> I[Integrity flags<br/>metadata, ORB near-duplicates,<br/>AI-image detector, OCR consistency]
    T --> I
    K[Answer key JSON<br/>+ checklist rubric] --> C[Context per question]
    CH[Chapter / notes<br/>md, txt, pdf] -->|chunks + BM25<br/>in memory| C
    T --> G
    C --> G[Stage 2: grade<br/>MCQ: string match<br/>short: ONE llama-server call per sheet<br/>Qwen3 GGUF Q4, temp 0, JSON schema]
    G -->|low confidence / invalid| E[Escalate to a<br/>bigger model]
    E -->|still unsure| R[Needs teacher review]
    G --> O[Report: marks, comments,<br/>context used, flags]
    I --> O
    O --> AN[Annotated pages + JSON]
```

| Module | Role |
|---|---|
| [src/preprocess.py](src/preprocess.py) | PDF/image loading, page flattening, deskew, shadow removal, blank-page detection |
| [src/transcribe.py](src/transcribe.py) | Stage 1: PaddleOCR -> TrOCR (lines below 0.80 confidence) -> optional VLM; question assignment; per-page cache |
| [src/context.py](src/context.py) | Context per question: answer key and/or chapter chunks (BM25, no database) |
| [src/grade.py](src/grade.py) | Stage 2: MCQ string match; checklist verdicts (yes / partly / no) from one model call per sheet; code computes marks; escalation |
| [src/integrity.py](src/integrity.py) | Flags only, never rejects: metadata, near-duplicate pages, AI-image detector, OCR consistency |
| [src/annotate.py](src/annotate.py) | Ticks / crosses / marks drawn next to each answer |
| [src/pipeline.py](src/pipeline.py), [app.py](app.py) | End-to-end run and the Gradio app |
| [scripts/run_batch.py](scripts/run_batch.py) | Resumable batch queue for production ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)) |
| [scripts/benchmark.py](scripts/benchmark.py), [scripts/estimate_cost.py](scripts/estimate_cost.py) | Accuracy vs the teacher, speed, RAM; monthly cost from the measured speed |
| [scripts/mcq_ablation.py](scripts/mcq_ablation.py) | MCQ letters read per reading source (rows / lines / final) vs the teacher CSV |
| [scripts/build_chapter.py](scripts/build_chapter.py) | Chunk chapter material once (cached) and preview `context_used` + the BM25 top chunk per question |
| [prompts/](prompts/) | `grade_sheet.txt` (one call per sheet), `overall.txt` (overall comment rules, same call), `summarise_chunks.txt` (optional chunk summary), `read_line.txt` (optional VLM) |

## Context rule: what decides the marks

Rule set by my senior: **the answer key decides the marks**. Chapter notes decide only when there is no key answer.
When both exist, the chapter only enriches the comment. Every question shows the context that was used.

| Answer key for the question | Relevant chapter material | Marks decided by | Chapter used for | Shown as |
|---|---|---|---|---|
| yes | no | key + checklist | - | "Answer key" |
| yes | yes | key + checklist | the improvement tip in the comment only | "Answer key (marks); chapter for the comment only: ..." |
| no | yes | the top BM25 chunks (the model is told to use only these, not its own knowledge) | grading and comment | "Chapter material: file, section, score" |
| no | no | nobody: **manual review**, never graded from the model's own knowledge | - | "No key and no relevant chapter material" |

"Relevant" means the chunk's BM25 score is at least `min_bm25_score` and at least `min_relative_score` of the best
chunk's score (`config.yaml` -> `context`).

## Run it

### Locally, MOCK mode (fake models, no downloads, any laptop)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-mock.txt
$env:MOCK_MODELS="1"
pytest                                   # all tests run in MOCK mode
python app.py                            # http://localhost:7860
python -m src.pipeline data/samples/Student_answer.pdf --key data/samples/demo_answer_key.json
```

### Locally with real models (CPU)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_models.py --server --profiles qwen3-1.7b --trocr --paddle
$env:MOCK_MODELS="0"; $env:GRADER_PROFILE="qwen3-1.7b"
python app.py
```

### Kaggle CPU (benchmark)

Open [notebooks/kaggle_cpu_benchmark.ipynb](notebooks/kaggle_cpu_benchmark.ipynb) in a Kaggle notebook:
1. Set Accelerator **None** and Internet **on**.
2. Add the private dataset `mock-test-answer-sheets` as input.
3. Run all cells.

The notebook installs the dependencies and downloads `llama-server` and the models. It then runs:
- the tests;
- Stage 1 on one sheet;
- the integrity false-positive check on all 50 sheets;
- the benchmark: `--limit 4` with Qwen3-1.7B and Qwen3-4B-Instruct;
- the cost estimate.

The last cell zips `results/` for download.

## Results

<!-- RESULTS_START -->
| Version | Where | Sheets | MCQ letters read | Short MAE (/2) | Short within ±1 | Sheet total MAE (/50) | Seconds / sheet | Peak RAM | Integrity false positives |
|---|---|---|---|---|---|---|---|---|---|
| Old version (GPU, Kaggle T4) | Kaggle T4 GPU | - | 97.5% | 0.53 | - | - | ~235 | - | - |
| Lite, `qwen3-1.7b` (before Fix A/B) | Laptop (CPU, 4 cores / 8 threads, 8 GB RAM) | 4 | 43.8% | 0.7 | 76.7% | 12 | 543 | 2.07 GB | 0/4 (pinned detector; 1/4 unpinned) |

- Laptop, integrity: The run used the unpinned upstream detector revision 656e994 (published 2026-12-05), which flagged Student_2 (P(AI) 0.92). Re-scored with the pinned revision 9f10e71 that the 50-sheet check used: Student_1-4 max P(AI) 0.21 / 0.48 / 0.32 / 0.47, none flagged.
- Laptop, 2026-12-05: Stage 1 154.9 s/sheet (+ integrity 3.6 s), grading shown per grader. CER: not measured (no hand-labelled sheets in `data/labels/`).
- Integrity false-positive rate on all 50 genuine sheets + the demo sheet (separate run, pinned detector 9f10e71, `scripts/integrity_fpr.py`): **0/51**; highest P(AI) 0.64 vs threshold 0.8.
- Seconds per sheet = Stage 1 + integrity + grading, one sheet at a time, averaged over the sheets; it includes the first sheet's cold start (the shared exam prefix is processed once, then cached by `llama-server`). Peak RAM includes `llama-server`.
- **Laptop numbers are from a 4-core / 8-thread, 8 GB laptop, not the 8 vCPU / 32 GB server** the cost section targets. They are a stand-in until the Kaggle CPU run is committed.
- Full tables: [results/summary.md](results/summary.md) (Kaggle) and [results/laptop/summary.md](results/laptop/summary.md) (laptop).
<!-- RESULTS_END -->

**Kaggle CPU, Stage 1 after the 2026-12-06 fixes** (4 vCPU / 2 physical cores, Student_1-4): MCQ letters read
**73/80 = 91.3%** (was 43.8%; old GPU 97.5%), reading ~60 s per 4-page sheet (laptop: 155 s). Grading numbers on
this machine: pending the FINISH cell of the notebook.

## Cost (5,000 sheets / month, one 8 vCPU / 32 GB server)

<!-- COST_START -->
At **543 s per sheet** (measured on Laptop (CPU, 4 cores / 8 threads, 8 GB RAM), grader `qwen3-1.7b`, 2026-12-05; NOT the 8 vCPU server: re-run on Kaggle CPU / the server before deciding), 5,000 sheets need about **759.2 server-hours a month**. **At this speed one server cannot do 5,000 sheets a month** (more hours of work than the month has): a second server, a faster CPU or a faster grader is needed. Cheapest on-demand option: **Hetzner Cloud CCX33 batch-only, $163.00 (₹13,855) per month** ($0.0326 (₹2.77) per sheet); always-on costs $163.00 (₹13,855). AWS spot batch: $106.28 (₹9,034) - $129.06 (₹10,970). List prices as quoted in July 2026; ₹85 per $.
<!-- COST_END -->

Full table, batch-queue design and server setup: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Decisions and trade-offs

- **CPU only, small models.** PaddleOCR mobile and TrOCR base read the handwriting; a 4-bit Qwen3 GGUF in
  llama.cpp grades. A Qwen2.5-VL reading whole pages on a GPU was more accurate per page, but it needed a GPU.
- **Two stages, cached.**
  - Transcription is stored as JSON per page, keyed by the image hash. Re-grading (a new key, another model)
    never re-reads the page.
  - Transcription and grading are measured separately, so each can be improved on its own.
- **Checklist verdicts, not free-form marks.** The model says yes / partly / no per marking point, and code adds
  up the marks. The JSON schema fixes the number of verdicts per question, and temperature 0 makes the output
  repeatable.
- **One call per sheet.**
  - All short answers go in one prompt. The exam material comes first, so `llama-server` reuses that cached prefix
    for every sheet of the same exam.
  - Low-confidence or invalid answers are escalated to a bigger model; if it is still unsure, a teacher reviews
    them.
- **No vector database.**
  - Chapter notes are split into 120-word chunks and searched with BM25 in memory. That is enough for one chapter
    and has nothing to operate.
  - Answer keys are plain JSON with a checklist per question.
- **Integrity only flags.**
  - The AI-image detector (Tamarillo, Apache-2.0) is calibrated, with a high threshold of 0.8.
  - Duplicate pages are found with ORB keypoints and RANSAC: whole-page hashes failed (0 of 186 re-captures
    detected) because every sheet shares the printed template.
  - A teacher always decides.
- **Short model output (2026-12-06).** On CPU, generated tokens are the cost. The grader writes only verdicts, a
  confidence, at most 2 short mistakes and the teacher comment; the one-line summary is built in code from the
  verdicts. The overall comment comes from the same call (`prompts/overall.txt`), so there is no extra call.
- **Teacher-like marking.** The prompt follows the brief: full credit for the right idea in any wording, generous
  partial credit, the higher verdict when torn (the old repo's "strict" prompt under-marked: 24 vs 33).
- **Licences.** Every model is Apache-2.0 or MIT. Gemma was excluded (custom terms), and `umm-maybe` is optional
  only (unclear licence, deprecated by its author).

## Known risks

- **MCQ letters are the biggest accuracy gap.** On the 2026-12-05 laptop run only 43.8% of MCQ letters were read
  correctly (old GPU version: 97.5%), and the sheet totals were off by 12 marks on average. Cause found
  (2026-12-06): the number and the letter of each row ("6.  B") were recognised as separate crops, so letters were
  misread or shifted to the next question. Fix A reads short rows as one crop, like the old repo's OCR reader
  (92.5% there), and re-joins split lines; **not re-measured yet** (`scripts/mcq_ablation.py`). If it stays low,
  next step: a small VLM on the MCQ block only.
- **Model drift.** The AI-image detector's author published a new revision on 2026-12-05 that scores genuine pages
  higher (one false flag in 4 sheets). The validated revision is now pinned in `config.yaml`; pin grader GGUFs
  by file name too, and re-run `scripts/integrity_fpr.py` before changing any pin.
- **Small benchmark.** `--limit 4` is 4 sheets, about 60 short answers. Grader differences of ±0.1 MAE are within
  noise; run on more sheets before trusting a small gap.
- **One exam, one teacher.** The benchmark is one Data Science exam marked by one teacher. Other subjects,
  languages and marking styles are untested.
- **Handwriting.**
  - TrOCR and PaddleOCR misread messy writing, and a misread answer is graded as read.
  - Answers below the OCR-confidence floor are flagged for review, but a confident misreading is not.
- **Self-reported confidence.** Small models under-report confidence on clearly wrong answers. One example:
  "Pune" for the capital of France got confidence 0.5. That sends some answers to review that don't need it.
- **CPU speed.**
  - Stage 1 time depends on how many lines need TrOCR (about 8 s per line on a 4-core laptop).
  - A sheet with very messy writing can take several times the average. The batch queue absorbs this, but the app
    would feel slow.
- **Integrity checks.**
  - AI-image detectors are an arms race: a low P(AI) is not proof of authenticity.
  - The duplicate check depends on the pHash pre-filter. Without it, two different students' pages reached 104
    matching points (threshold 60). Re-check on new exams.
- **Prices.** Prices are list prices from July 2026, and spot prices move; re-run the cost script before deciding.

## Future work

- **More data:**
  - Benchmark all 50 sheets, plus 5 hand-labelled sheets for the CER (`data/labels/`).
  - Add a second exam in another subject, using the real Physics chapter and Data Science notes.
- **Tuning:**
  - Calibrate the escalation threshold on the benchmark, instead of using a fixed 0.6.
  - Try 2 workers per 8 vCPU server: possibly more throughput, not yet measured.
  - Test Phi-4-mini (MIT) and the Qwen3.5 graders on the full benchmark.
- **Product:**
  - A teacher review screen: accept or adjust marks, and feed the corrections back into the rubric notes.
  - Email or LMS export of the reports.

## Repository

- [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md) holds the step log, decisions and measured numbers per step.
- [config.yaml](config.yaml) holds every model, threshold and price-independent setting.
- Data and privacy:
  - Only Student_N names are used anywhere.
  - Raw dataset files with names and the PDF sets stay out of git, as does copyrighted chapter material (see
    [.gitignore](.gitignore)).
