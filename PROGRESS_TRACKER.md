# Progress tracker

Lower-cost redesign of [ai-mock-evaluator](https://github.com/Atharvichewale/ai-mock-evaluator): CPU-only
production, open-source models only, no vector database. Newest entries first.
"Measured" = observed in a run; everything else is an estimate until a run confirms it.

## Steps

| # | Step | State |
|---|---|---|
| 1 | Scaffold, config.yaml, MOCK mode, data prep, answer-key JSON with checklist rubric | **Done** (2026-12-03) |
| 2 | `src/transcribe.py`: PaddleOCR → TrOCR on low-confidence lines → optional VLM; cache by image hash; `src/llm.py` backends | **Done** (2026-12-03) |
| 3 | `src/context.py`: key mode + chapter mode (BM25), synthetic chapter | **Done** (2026-12-03) |
| 4 | `src/grade.py`: MCQ string match, one llama.cpp call per sheet, JSON schema, escalation | **Done** (2026-12-03) |
| 5 | `src/integrity.py`: EXIF, near-duplicates, AI-image detector, OCR consistency (flags only) | **Done** (2026-12-04) |
| 6 | `src/annotate.py`, `src/pipeline.py`, `app.py` (Gradio) | **Done** (2026-12-04) |
| 6b | **Real grading smoke test on Kaggle CPU** (`llama-server`): Qwen3-1.7B and Qwen3-4B-Instruct; choose the default grader | **Waiting for Kaggle results** (default stays `qwen3-4b-instruct` until then) |
| 7 | Tests (MOCK mode) | Ongoing per step |
| 8 | `scripts/benchmark.py` + `data/labels/` template (labels optional) | **Done** (2026-12-05) |
| 9 | Kaggle CPU notebook (benchmark + cost cells) | **Done** (2026-12-05); Kaggle run pending |
| 10 | `scripts/estimate_cost.py`, `scripts/run_batch.py`, `docs/DEPLOYMENT.md` | **Done** (2026-12-05) |
| 11 | README (Mermaid diagram, decisions, risks, results) + `scripts/update_docs.py` | **Done** (2026-12-05); screenshots pending |
| A | Fix MCQ reading (whole-crop short rows + re-joined lines) + `scripts/mcq_ablation.py` | **Done** (2026-12-06); Kaggle measurement pending |
| B | Faster, teacher-like grading (shorter output, summary from verdicts, Q4_0 profiles) | **Done** (2026-12-06); Kaggle measurement pending |
| C | Brief gaps: prompt names, `scripts/build_chapter.py`, notebook name, README | **Done** (2026-12-06) |

## Decisions (agreed 2026-12-03)

- **Production: CPU only.** PaddleOCR (PP-OCRv5 mobile) + TrOCR (`microsoft/trocr-base-handwritten`, MIT) on
  low-confidence handwritten lines. VLM fallback (Qwen3.5-2B GGUF, Apache-2.0) optional, off by default.
- **Graders compared** (4-bit GGUF via llama.cpp, temperature 0, JSON schema): Qwen3-1.7B,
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
- **Model runtime (2026-12-03):** Kaggle is Python 3.13, so the default backend is the prebuilt llama.cpp
  `llama-server` binary (pinned build `b12952`; GitHub "latest" carries no binaries), called over its
  OpenAI-compatible HTTP API with JSON-schema constrained output. llama-cpp-python stays an optional in-process
  backend (`llm.backend: llama_cpp`) where a wheel exists.

## Log

### 2026-12-07: finishing
- Screenshots fixed (the pushed app_upload.png was a saved web page; annotated sheet was a folder) and labelled as
  MOCK mode. Results table: Q, Type, Status, Marks, Context used first (context_used visible without scrolling).
- Notebook: FINISH cell (cells 1-5 + FINISH: 2 sheets x qwen3-1.7b / qwen3-4b-instruct, prints summary.md and
  benchmark.json to paste back) and cell 13: launch the app with a public link (Gradio share, cloudflared quick
  tunnel via subprocess.Popen --protocol http2 as backup).
- **Left:** paste the FINISH output -> choose the default grader, `estimate_cost.py`, `update_docs.py`, push.

### Kaggle run 2026-12-06 (cell 10, Stage 1 part): MCQ 91.3%, ~60 s per sheet
- Kaggle CPU: 4 vCPU / **2 physical cores**, 33.7 GB RAM, Xeon 2.20 GHz, oneDNN off.
- MCQ letters read (benchmark Stage 1, Student_1-4): 18 + 18 + 17 + 20 = **73/80 = 91.3%**
  (start of the day: 43.8%; old repo OCR reader 92.5%; old GPU VLM 97.5%).
- Stage 1 seconds per 4-page sheet (measured, no cache): 61.7, 59.3; Student_3/4 60.0 / 71.1 (cached pages keep
  their measured time). Laptop was 155 s.
- Grading did not start: cell 2 re-cloned the repo with `rm -rf`, which deleted `models/` incl. llama-server.
  Fix: `MODELS_DIR` env (notebook: /kaggle/working/models, outside the repo); cell 2 updates in place; a missing
  llama-server is now downloaded on first use like the GGUFs. Tests: 140 passing.

### MCQ parser fix (2026-12-06), from Kaggle `--show` on Student_3/4
- OCR text was mostly right; the PARSER lost the letters:
  - Student_3: first clean cell is "2.A", so the counter started at 2, but the line above ("1.3") took slot 2 and
    shifted every answer by one (2/20). Now the counter starts at first-clean minus its position, and a read
    number within +-1 of the expected one re-syncs the sequence.
  - Student_4: two-column MCQs ("1.B 11.B"); only one answer per line was parsed (7/20, Q11-20 lost). Lines with
    2+ "number letter" cells are split and each column is numbered on its own. "IS" -> 15, "ig" -> 19.
- On the real OCR lines (as unit tests): Student_3 17/20 (3 left are OCR misreads: "1.3", "A5.", "20."),
  Student_4 20/20. Kaggle re-measure on Student_1-4: pending (`mcq_ablation.py --limit 4`, cached pages).
- Tests: 138 passing (MOCK).

### Kaggle run 2026-12-06: MCQ ablation (cell 9b), Student_1-4, 80 letters
| Source | Student_1 | Student_2 | Student_3 | Student_4 | Total |
|---|---|---|---|---|---|
| `lines_raw` (old lite) | 17 | 8 | 2 | 7 | 42.5% |
| `lines` (re-joined) | 17 | **18** | 2 | 7 | **55.0%** |
| `rows` (whole-crop) | 18 | 4 | 2 | 0 | 30.0% |
| `final` (rows first) | 18 | 4 | 3 | 7 | 40.0% |
- Re-joining split lines works (Student_2: 8 -> 18). Whole-row crops do NOT carry the old repo's 92.5% over to
  this handwriting (Student_2 page 1 is a clean "n. X" column, yet rows read 4/20).
- Change: `mcq.sources: [lines, rows]` (lines first, rows fill gaps) -> 55.0% on the same cached pages.
- Open: Student_3 and Student_4 fail with every source (2/20, 7/20) -> different cause (layout?). Needs
  `scripts/mcq_ablation.py --sheets Student_3,Student_4 --show` output.

### Kaggle run 2026-12-06 (cells 9b, 10): E-L1 Paddle oneDNN crash on Linux
- Both `scripts/mcq_ablation.py` and `scripts/benchmark.py` stopped at the first page:
  `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>]`
  (onednn_instruction.cc) in `TextDetection.predict`. Same Paddle 3.3 PIR bug as on the Windows laptop; the
  "auto" setting had turned oneDNN ON for Linux ("to confirm on Kaggle" - now confirmed: it crashes).
- Fix: `ocr.enable_mkldnn: null` now means OFF on every OS; if oneDNN is forced on and this error appears, the
  reader reloads det/rec without oneDNN once and retries (other errors are still raised). No numbers yet.
- Re-run: pull, then cells 9b and 10 (no re-download needed).

### Next Kaggle run (6b) - checklist
1. Cells 1-5 (download now also fetches `qwen3-4b-instruct-q4_0`). The page cache is version 3: pages are re-read.
2. Cell 9b `scripts/mcq_ablation.py --limit 4`: paste the table (`final` should be far above 43.8%).
3. Cell 10 benchmark `--limit 4 --profiles qwen3-1.7b qwen3-4b-instruct qwen3-4b-instruct-q4_0`: paste
   `results/summary.md`. Decide the default grader from MAE + s/sheet, then `estimate_cost.py` + `update_docs.py`.

### Fix C: brief gaps (2026-12-06)
- Prompts named as in the brief: `grade_sheet.txt`, `summarise_chunks.txt`, and `overall.txt` (the overall-comment
  rules, inserted into the same grading call, so no extra model call). `read_line.txt` (optional VLM) kept.
- `scripts/build_chapter.py`: chunk chapter files once (cache by file hash) and print `context_used`, marks source
  and the BM25 top chunk per question (`--no-key-text` previews chapter-only mode). Checked on both synthetic
  chapters: 15/15 data-science questions retrieve their own section; demo Q3 (capital of France) -> `key` only.
- Notebook renamed `notebooks/kaggle_cpu_benchmark.ipynb`; new cell 9b (MCQ ablation); Q4_0 4B in download + benchmark.
- README: module table, decisions (short output, teacher-like marking), MCQ risk updated with the cause and fix.
- Tests: 131 passing (MOCK).

### Fix B: faster, teacher-like grading (2026-12-06)
- **Where the time went (laptop run):** grading 385 of 543 s/sheet. On CPU the cost is generated tokens, and
  each short answer asked for checks + up to 3 mistakes + a 20-word summary + a 25-word comment (budget 140
  tokens/answer, ~2,200 for 15 answers).
- **Change:** the model now writes only verdicts, confidence, at most 2 mistakes (<= 12 words) and the teacher
  comment (<= 10 words when every verdict is "yes"). The summary is built in code from the verdicts
  (`summary_from_checks`, e.g. "1/2: covers 1 of 2 points; missing: labelled data with known outputs.").
  Budget 90 tokens/answer. Expected about half the grading time; **estimate, to be measured in 6b**.
- TrOCR: MCQ rows skipped, max 12 lines/page (Fix A) - cuts Stage 1 on messy pages.
- **Prompt aligned with the brief's teacher-like marking** (old repo E9 lesson: "strict" prompts under-marked,
  Student_1 24 vs 33): "yes" for the right idea in any wording, generous partial credit, higher verdict when torn,
  reasonable extra items accepted, no deduction for a missing example. Laptop short MAE 0.70 was measured with
  the old "strict but fair" prompt.
- New grader profiles `qwen3-1.7b-q4_0`, `qwen3-4b-instruct-q4_0` (llama.cpp repacks Q4_0 for AVX2/AVX-512):
  add them to the 6b comparison (`--profiles qwen3-4b-instruct qwen3-4b-instruct-q4_0`).
- Tests: 129 passing (MOCK).

### Fix A: MCQ reading (2026-12-06)
- **Cause found (code review, old vs lite):** the old repo merged detector boxes into rows by vertical centre and
  recognised each row as ONE crop ("6.  B"). Lite recognises every detector segment on its own crop and joins
  segments by facing edges (made for slanted long lines). A lone "B" or "6." crop is read badly, and when "6." and
  "B" stay separate lines the sequence reader sees "6." (no letter) then "B" (no number) and can shift every later
  answer by one. Same parser (`src/mcq.py`), same OCR models: this explains 43.8% vs the old reader's 92.5%.
- **Fix:** `PaddleReader.read_page` also returns short rows (centre-merged, <= 45% of the page width) recognised as
  one crop each (`PageReading.rows`; one extra batched rec call, no extra detection). MCQ letters now come from
  two sources: `rows` (old reader) and `lines` (segment lines re-joined by row centre, `mcq.join_split_lines`);
  `mcq.strategy: priority` (rows first, lines fill gaps). Each answer keeps `mcq_votes` for audit.
- MCQ-shaped lines ("6. B") never go to TrOCR; TrOCR capped at 12 lines per page (lowest confidence first).
- Page-cache version 3: pages are re-read once on the next run.
- **Not measured yet** (OCR model hosts are blocked in the build sandbox): run `python scripts/mcq_ablation.py
  --limit 4` on Kaggle/laptop; it prints `lines_raw` (old lite behaviour), `lines`, `rows`, `final` per sheet.
- Tests: 126 passing (MOCK), incl. the split-row shift reproduced and fixed, rows-vs-lines priority, TrOCR cap.

### Steps 8-11 (2026-12-05)
- **Laptop benchmark (real models, stand-in for Kaggle)**: 4-core / 8-thread, 8 GB laptop, Student_1-4,
  `qwen3-1.7b`, escalation off (`results/laptop/`):
  - MCQ letters read 43.8% (35/80; per sheet 17, 8, 3, 7 of 20). Old GPU version: 97.5%. **Biggest gap.**
  - Short answers: MAE 0.70 /2, within ±1 76.7%, exact 51.7%; 7 questions to review (all on Student_3).
  - Sheet totals: MAE 12 /50 (predicted 28/15/7/18 vs teacher 33/23/24/36), mostly from misread MCQs.
  - Speed: Stage 1 154.9 s + integrity 3.6 s + grading 384.6 s = **543 s/sheet**. Grading includes the
    first sheet's cold start (787 s; later sheets 143-310 s, the exam prefix is cached). Peak RAM 2.07 GB.
  - Cost at this speed: 759 server-hours/month for 5,000 sheets: more than one server-month; must be re-run
    on the 8 vCPU target (Kaggle) before deciding.
- **Detector drift found and fixed**: Tamarillo published revision 656e994 on 2026-12-05; it flagged Student_2
  (P(AI) 0.92). The 50-sheet 0/51 result used 9f10e71 (Student_2 max 0.48, reproduced exactly). Revision now
  pinned in `config.yaml` -> `integrity.ai_detector.revisions`.
- Benchmark machine label now shows physical cores / threads / RAM (it said "8 vCPU" for the 4-core laptop).
- `scripts/update_docs.py` fills the README results / cost and the DEPLOYMENT cost table from `benchmark.json`;
  re-run after the Kaggle results are committed (`results/benchmark.json` then takes priority).
- Known, left as is (owner's decision): paddlex 3.8.0 wants numpy<2.4 and PyYAML==6.0.2; we pin numpy 2.5.5 /
  PyYAML 6.0.4 (pip warnings only).
- Tests: 112 passing (MOCK mode).

### Step 6 (2026-12-04)
- `src/annotate.py`: Pillow annotation in the old repo's style (side panel with marks + one short note,
  bracket + tick / cross / "?" per answer, boxed total on page 1, integrity note in the header when the sheet
  needs review). Boxes come from Stage 1 (`StudentAnswer.segments`, one union box per page). Blank pages are
  skipped; a combined PNG is the last output.
- `src/pipeline.py`: `Evaluator.evaluate(sheet, key, chapter_files, exam)` = transcribe -> integrity (per-exam
  page store; flags never block grading) -> contexts -> grade -> annotate -> `<sheet>_report.json`
  (`EvaluationReport`: score, grades, integrity, context used per question incl. chunks, transcription, seconds).
  Exam id = key name + hash of the question texts. CLI: `python -m src.pipeline sheet.pdf --key k.json --chapter notes.md`.
- `app.py` (Gradio 6.33; theme passed to `launch()`): sheet files, questions / answer key / max marks (typed, or
  a .json / .txt / .pdf key), chapter files, optional exam id. Outputs: score, integrity flags, teacher comment
  + "needs a teacher's check" list, per-question table (OCR answer, status, marks, checklist verdicts, context
  used, summary, comment, mistakes, grader), annotated pages, downloads (JSON + combined PNG). Examples: demo
  sheet + key + science notes, biology phone photo, dataset sheets. Queue of 1 (CPU-bound).
- **Measured, real models on this laptop** (demo sheet, 3 short answers, key + synthetic science notes,
  Qwen3-1.7B, escalation off): 4/5 (expected 4/5), integrity "no concerns" (P(AI) 0.12). Time 105 s:
  transcribe 40 s (models loading included), integrity 1.9 s, grading 62 s, annotation 1.7 s. Peak RAM 2.15 GB
  (process + llama-server). Annotation boxes checked visually: on the right answers.
- Found in that run: comments mentioned "OCR errors" -> prompt now forbids mentioning spelling, handwriting or
  OCR in every field. Q3 ("Pune" for the capital of France) got confidence 0.5 -> flagged "check": the small
  model under-reports confidence on clear wrong answers; escalation to the 4B model is meant to catch it (6b).
- App checked in MOCK mode through its HTTP API (`gradio_client`, `/evaluate`). MOCK quirk: uploads are copied
  to a temp folder, so the sample's `.mock.json` fixture is not found and fake answers are made from the key.
- Tests: `tests/test_pipeline.py` (6): annotation output + notes, end-to-end MOCK run + JSON report, re-upload is
  not a duplicate, no key + no chapter -> manual review, app callback + input errors. 105 tests pass.

### Step 5 (2026-12-04)
- `src/integrity.py`: four checks, flags only (`auto_rejected` is always False; `integrity.auto_reject: true` fails
  validation). Combined score = noisy-OR of weight x strength; >= 0.5 -> "needs human review".
  - **Metadata:** an AI generator in EXIF / PNG text / PDF info -> review (weight 0.6); a photo editor or no
    camera EXIF -> info only (scanner and annotation tools such as Acrobat and xournalpp are not flagged).
  - **Near-duplicates:** first built as pHash 16x16 (256 bits, distance <= 18). The positive control showed it
    does not work on these sheets: **0/186** re-captured pages detected. A sweep of pHash / dHash / wHash / aHash at
    64 and 256 bits (12 sheets, 44 pages) found no whole-page hash that separates "same page re-captured" from
    "different student": all sheets share one printed template. Replaced by **ORB keypoints + RANSAC
    homography** (>= 60 matching points; 1000 features at 1000 px, ~5 ms per pair) with a 64-bit pHash
    pre-filter (distance <= 24) for the per-exam store (`cache/integrity/<exam>/`: index.json + one .npz per
    page, ~40 KB; no database). Pages with < 200 keypoints (almost no ink) are not compared.
  - **AI-image detector:** `Tamarillo/ai-image-forensics-guard-tiny`: card and metadata verified Apache-2.0,
    plain `Dinov2ForImageClassification` (no remote code), labels 0 = artificial / 1 = human, temperature
    T = 1.3757 from `calibration.json`; threshold 0.8 on the calibrated P(artificial).
  - **OCR consistency:** length-weighted mean line confidence < 0.55, or < 20 % of expected answers found.
- **Measured on the laptop** (`scripts/integrity_fpr.py`, results/integrity_fpr.csv):
  - **False positives: 0/51 sheets** (50 dataset sheets + the public sample, 201 pages; metadata + duplicates +
    AI detector). P(AI) per sheet (max page): median 0.33, p95 0.60, max 0.64 -> margin 0.16 to the 0.8 threshold.
  - With the OCR-consistency check (Stage 1 run): 0/3 on Student_1, Student_2 and the sample (266 s for 9 pages).
  - **Duplicate positive control: 176/181** re-captured pages detected (1.5 deg, 2 % crop, 90 % scale, brighter,
    JPEG 60); matching points median 202. Misses are pages with very little ink. Teacher-annotated copies match
    their own sheet on 176/180 pages (median 393 points).
  - Margin: across all 16,035 page pairs of different students, ORB alone gives >= 60 points for 3 pairs (66-93,
    all involving Student_17 page 4); none passes the pHash pre-filter (distance 30-36), so 0 flags. The
    pre-filter is part of the decision, not only a speed-up: re-check this margin on new exams.
  - Time: ~29 s per sheet for the 50-sheet run incl. preprocessing and the positive controls (~1500 s total).
- Kaggle notebook: new cell 9 runs the same script on all 50 sheets with `--ocr` (OCR consistency on every sheet;
  the page cache is reused by the benchmark).
- Tests: 99 passing.


### Step 4 (2026-12-03)
- `src/grade.py`. **MCQ:** letter string match, no model call. **Short answers:** one call per sheet (up to
  `grader.batch_size` = 16 answers), temperature 0. The JSON schema is built per call: one property per
  question whose `checks` array has exactly that question's checklist length (enum yes / partly / no), so the
  model cannot skip or invent points; code computes marks (partly = half). Feedback clipped in code: mistakes
  <= 12 words (max 3), summary <= 20, teacher comment <= 25 with one content tip, plus one overall comment.
- Prompt (`prompts/grade_sheet.txt`): exam material (questions, keys, checklists, comment-only chapter notes)
  first, student answers last, so every sheet of the same exam shares the prompt prefix (`cache_prompt`).
  The default one-point checklist no longer repeats the model answer; comment notes are the top chunk, <= 60 words.
- **Escalation:** confidence < 0.6 or an invalid reply -> the same items once more with `escalate_profile`
  (Qwen3.5-4B); still low -> `needs_review`. Also flagged: OCR confidence < 0.5 (handwriting hard to read),
  questions without key or chapter material (`manual_review`, never model-graded). Unattempted answers cost no
  call. Sheet summary is deterministic (no call).
- **Measured on the laptop** (Qwen3-1.7B Q4_K_M via `llama-server`, 4 threads, real OCR text of the sample):
  marks Q1 2/2, Q2 2/2, Q3 0/1 ("Pune" vs "Paris") = 4/5 as expected; identical output across two runs;
  27-70 s per call for 3 answers (laptop variance). First prompt: Q3 confidence 0.00 (the model rated the
  answer, not its verdict) and comments about spelling; after clarifying the prompt: 0.50 and content tips
  ("Add the concept of inertia", from the chapter note). Self-reported confidence of the 1.7B is coarse
  (0.8 / 0.5): calibration and the escalation threshold are checked in the benchmark (step 8).
- Tests: 91 passing (fake LLMs: one call per sheet, schema lengths, escalation, invalid output, review flags,
  prompt prefix identical across sheets).

### Step 3 (2026-12-03)
- `src/context.py`, no database. **Key mode:** only the question's own entry (model answer, checklist, marking
  note). **Chapter mode:** each chapter file (PDF text layer; scanned pages and images through the Stage-1 OCR;
  `.md`/`.txt`) is chunked once (120 words, 30 overlap, per section/page) into JSON cached by file hash
  (`cache/chapters/`); in-memory BM25 (`rank_bm25`) returns the top 3 chunks above an absolute (0.5) and a
  relative (0.5 x best) score floor. Optional summarisation by the grader model (`context.summarise`, off).
- **Precedence** (per question, stored as `used` + `marks_from` and shown as a label): key + chunks ->
  `key+chapter` (key decides marks, chunks only for the teacher comment); key only -> `key`; chunks only ->
  `chapter` (generic 2-point checklist: core idea + supporting detail, judged only against the excerpts);
  neither -> `none` (manual review). MCQs always use the key letter.
- The retrieval query is the question (+ model answer when keyed), never the student's answer.
- Synthetic chapters: `data/chapter/synthetic_science.md` (demo) and `synthetic_data_science.md` (placeholder
  notes for dataset Q21-35, until real notes are added).
- **Measured:** BM25 top-1 is the intended section for 15/15 dataset short-answer questions (chapter-only mode);
  the demo's Q3 (capital of France) correctly finds no chapter material. Scanned chapter page: OCR'd once
  (21.7 s on the laptop incl. model load), cache hit afterwards.
- Tests: 81 passing.

### Step 2 (2026-12-03)
- **Stage 1** (`src/transcribe.py`, `src/ocr.py`, `src/recognizers.py`, `src/geometry.py`, `src/cache.py`):
  preprocess (ported) → PaddleOCR PP-OCRv5 mobile det + rec at `ocr.max_side` 2000 px → TrOCR on lines below
  0.80 → optional VLM on lines still below 0.50 (off). Per-page JSON (question_no, text, bbox, segment quads,
  confidence, source, original OCR reading), cached by raw-pixel SHA-256 + a fingerprint of the reading settings.
- **Question assignment:** an unseen expected number starts a question; numbered points inside an answer stay
  in it; unnumbered lines continue across pages. New: a line that copies an unstarted question's text starts
  it even when the (circled) number is misread, and the copied question text is left out of the answer.
- **`src/llm.py`:** `ServerLLM` (starts/stops `llama-server`, or uses `LLAMA_SERVER_URL`), `LlamaCppLLM`,
  `MockLLM`; `generate_json` validates with Pydantic and retries with the error. `scripts/download_models.py
  --server` fetches the binary for the OS (zip/tar with path checks). `cache_prompt` configurable.
- **Measured on the laptop** (i5-1135G7, 4 cores / 8 threads, 7.7 GB RAM, Windows, Python 3.13):
  - `llama-server` b12952 + Qwen3-1.7B Q4_K_M: server start 6.3 s; ~12-13 s per call for 2 short answers;
    schema enforced, no `<think>` output. Quality with a crude prompt was poor (prompt + per-question schema
    are step 4). Repeated calls at temperature 0 gave identical output with `cache_prompt` on and off.
  - Real Stage 1 on `data/samples/Student_answer.pdf` (1 phone-photo page, 11 handwritten lines):
    **OCR 11.6 s/page** (det + rec, oneDNN off), preprocess 2.4 s, TrOCR 0 s (no line below 0.80);
    cached re-run 1.9 s (preprocess only). Model load ~40 s cold. Peak RSS 1.5-2.0 GB.
    Line confidence 0.80-0.97 (mean answer confidence 0.85-0.97). **CER 5.0 %** (17/337 characters, against a
    hand transcription of the page). All 3 answers assigned to the right question.
  - TrOCR forced on all 11 lines: 8.2 s/line (4 threads); better than PaddleOCR on 2 lines, worse on the rest
    -> keep it for low-confidence lines only. Cost per line is the reason the 0.80 threshold matters (benchmark).
- **Fixes found by the real run:**
  - Paddle 3.3 on Windows crashes in oneDNN (`ConvertPirAttribute2RuntimeAttribute not support`):
    `ocr.enable_mkldnn: null` = auto (off on Windows, on for Linux; to confirm on Kaggle).
  - Slanted handwritten lines: axis-aligned boxes of neighbouring lines overlap, so the old box-merge glued 2-3
    lines into one crop (unreadable text such as "thabbbh lans"; TrOCR then hallucinated). Now each detector quad is perspective-cropped
    and segments join only side by side on the same slope (`src/geometry.py`).
  - `whiten_above: 215` (tuned on white dataset scans) lost a whole line on grey phone-photo paper (median 183):
    now applied only when the paper is brighter than the threshold.
  - OpenCV 5 `HoughLinesP` returns (N, 4): deskew fixed with `reshape(-1, 4)`.
- Tests: 73 passing (MOCK mode), incl. a fake `llama-server` HTTP test, slanted-line grouping, question echo.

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
