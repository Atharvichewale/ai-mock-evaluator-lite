# Hand-labelled transcriptions (optional)

Used only for the character error rate (CER) of Stage 1 in `scripts/benchmark.py`. Grading accuracy (MAE vs the
teacher) and MCQ reading accuracy do **not** need these labels: they come from `data/teacher_marks.csv`.

1. Copy `template.json` to `Student_N.json` (one file per sheet, Student_N names only).
2. For each short answer (Q21-35), type exactly what the student wrote, spelling mistakes included. Leave an answer
   empty to skip it.
3. Run the benchmark on those sheets, e.g. `python scripts/benchmark.py --sheets Student_1,Student_2`.

Five labelled sheets are the target. With fewer, the benchmark still reports the CER, on the labelled sheets only,
and marks it as indicative. CER = edit distance / gold characters, after lower-casing and collapsing spaces.

Filled files are git-ignored by default (they contain student answer text from the private dataset); only this
README and the template are committed.
