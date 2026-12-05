# Benchmark results

- Date: 2026-12-05 11:43 | Mode: real models
- Machine: Windows AMD64, 8 vCPU (4 physical), 8 GB RAM, Python 3.13.6
- Sheets: 4 (Student_1, Student_2, Student_3, Student_4) | MCQ key: teacher key (Q1 = D) | escalation: off

## Transcription (Stage 1, model-independent)

| Metric | Value |
|---|---|
| MCQ letters read correctly (vs teacher CSV) | 43.8% (35/80) |
| CER of short answers (hand labels, optional) | not measured: no filled sheets in data/labels/ |
| Stage 1 seconds per sheet (OCR + TrOCR + preprocessing) | 154.9 |
| Integrity seconds per sheet | 3.6 |
| Peak RAM, Stage 1 + integrity (GB) | 1.79 |
| Integrity false positives (genuine sheets sent to review) | 1/4 = 25% with the unpinned detector; **0/4 with the pinned revision** (see note) |

## Grading (Stage 2) per grader

| Grader | Short MAE (/2) | Short within ±1 | Short exact | Total MAE (/50) | Total within ±1 / ±3 | Grading s/sheet | Total s/sheet | Peak RAM GB | Review / escalated / failed calls |
|---|---|---|---|---|---|---|---|---|---|
| `qwen3-1.7b` | 0.7 | 76.7% | 51.7% | 12 | 0% / 0% | 384.6 | 543 | 2.07 | 7 / 0 / 0 |

## Lite (CPU) vs old version (GPU)

| Version | MCQ letters read | Short MAE (/2) | Seconds per sheet | Hardware |
|---|---|---|---|---|
| Old version (GPU, Kaggle T4) | 97.5% | 0.53 | ~235 | T4 GPU (16 GB) |
| Lite, `qwen3-1.7b` | 43.8% | 0.7 | 543 | laptop CPU, 4 cores / 8 threads, 8 GB RAM |

## Per sheet

| Grader | Sheet | Predicted | Teacher | Abs. error | Grading s | Stage 1 s |
|---|---|---|---|---|---|---|
| `qwen3-1.7b` | Student_1 | 28 | 33 | 5 | 787.5 | 77.7 |
| `qwen3-1.7b` | Student_2 | 15 | 23 | 8 | 142.7 | 95.9 |
| `qwen3-1.7b` | Student_3 | 7 | 24 | 17 | 298.3 | 209.4 |
| `qwen3-1.7b` | Student_4 | 18 | 36 | 18 | 309.8 | 236.5 |

Small sample (4 sheets): treat differences between graders as indicative. Short answers: blank teacher cell = 0 (not attempted); non-numeric or > max teacher values are excluded. Questions that went to manual review have no marks and are excluded from the per-question metrics (they count 0 in the predicted total). Stage-1 seconds are the measured cost of reading each page (kept with the page cache).

**Integrity note.** The run used the unpinned upstream detector revision 656e994 (published 2026-12-05), which flagged Student_2 (P(AI) 0.92). Re-scored with the pinned revision 9f10e71 that the 50-sheet check used: Student_1-4 max P(AI) 0.21 / 0.48 / 0.32 / 0.47, none flagged. The detector is now pinned in `config.yaml`.

**Laptop, not the server.** These numbers are from a 4-core / 8-thread, 8 GB laptop, not the 8 vCPU / 32 GB server in docs/DEPLOYMENT.md. Grading time includes the first sheet's cold start (787 s: the shared exam prefix is processed once, then cached).
