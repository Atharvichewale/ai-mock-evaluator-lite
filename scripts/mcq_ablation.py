"""MCQ letter reading: accuracy per reading source, against the teacher CSV (Stage 1 only, no grader).

    python scripts/mcq_ablation.py --limit 4                 # Student_1..4 (Kaggle: DATA_PDF_DIR set)
    python scripts/mcq_ablation.py --sheets Student_2 --show # print every MCQ row as read

Sources compared on the SAME cached page readings (one OCR pass per page):
- `lines_raw`: segment-level lines as the laptop benchmark used them (43.8% on Student_1-4, 2026-12-05)
- `lines`:     the same lines re-joined by row centre (text-only fix: "6." + "B" -> "6. B")
- `rows`:      short rows recognised as ONE crop each (the old repo's reader, its run #3: 92.5%)
- `final`:     what the app grades (config mcq.sources + mcq.strategy)

Writes results/mcq_ablation.md. The page cache is shared with the app and the benchmark.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.benchmark import natural_key, teacher_key  # noqa: E402
from src.config import load_settings, setup_logging  # noqa: E402
from src.mcq import join_split_lines, ocr_mcq_lines  # noqa: E402
from src.schemas import AnswerKey, SheetTranscription  # noqa: E402
from src.transcribe import get_page_reader, transcribe_sheet  # noqa: E402

SOURCES = ("lines_raw", "lines", "rows", "final")


def letters_by_source(tx: SheetTranscription, mcq: list[int]) -> dict[str, dict[int, str]]:
    """{source: {question_no: letter}} for one sheet (first page that reads a question wins)."""
    out: dict[str, dict[int, str]] = {name: {} for name in SOURCES}
    for p in tx.pages:
        per_page = {
            "lines_raw": ocr_mcq_lines(p.lines, mcq),
            "lines": ocr_mcq_lines(join_split_lines(p.lines), mcq),
            "rows": ocr_mcq_lines(p.rows, mcq),
        }
        for name, found in per_page.items():
            for q, (letter, _) in found.items():
                out[name].setdefault(q, letter)
    out["final"] = {q: a.mcq_letter for q, a in tx.answers.items() if q in mcq and a.mcq_letter}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--sheets", help="Comma-separated sheet names")
    ap.add_argument("--sheet-dir", type=Path)
    ap.add_argument("--show", action="store_true", help="Print the rows read on each MCQ page")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    setup_logging("WARNING")
    s = load_settings()
    data = s.resolve(s.paths.data_dir)
    sheet_dir = args.sheet_dir or s.resolve(s.paths.pdf_dir) / "Student_Pdf"
    files = sorted(sheet_dir.glob("*.pdf"), key=lambda p: natural_key(p.stem))
    if args.sheets:
        wanted = {x.strip() for x in args.sheets.split(",")}
        files = [f for f in files if f.stem in wanted]
    elif args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No sheets found in {sheet_dir} (set DATA_PDF_DIR or --sheet-dir)")
    labels = pd.read_csv(data / s.dataset.teacher_marks_file, dtype=str, keep_default_na=False).set_index("sheet")
    key = teacher_key(AnswerKey.load(data / s.dataset.key_json), official=False)
    mcq = [q.question_no for q in key.questions.values() if q.qtype == "mcq"]
    reader = get_page_reader(s)

    rows = []
    for f in files:
        tx, _ = transcribe_sheet(f, s, sheet_name=f.stem, key=key, reader=reader)
        got = letters_by_source(tx, mcq)
        lab = labels.loc[f.stem] if f.stem in labels.index else None
        if lab is None:
            continue
        truth = {q: str(lab.get(f"Q{q}", "")).strip().upper() for q in mcq}
        truth = {q: v for q, v in truth.items() if v}
        row = {"sheet": f.stem, "labelled": len(truth)}
        for name in SOURCES:
            row[name] = sum(got[name].get(q, "").upper() == v for q, v in truth.items())
        rows.append(row)
        print(f"{f.stem}: " + "  ".join(f"{n}={row[n]}/{len(truth)}" for n in SOURCES), flush=True)
        if args.show:
            for p in tx.pages:
                if ocr_mcq_lines(p.rows, mcq) or ocr_mcq_lines(join_split_lines(p.lines), mcq):
                    print(f"  page {p.page} rows : " + " | ".join(r.text for r in sorted(p.rows, key=lambda r: r.bbox.y0)))
                    print(f"  page {p.page} lines: " + " | ".join(ln.text for ln in join_split_lines(p.lines)[:30]))
            print("  truth: " + " ".join(f"{q}{truth.get(q, '-')}" for q in mcq))
            print("  final: " + " ".join(f"{q}{got['final'].get(q, '-')}" for q in mcq))

    df = pd.DataFrame(rows)
    n = int(df["labelled"].sum()) if len(df) else 0
    lines = ["# MCQ letter reading by source", "",
             f"Sheets: {', '.join(df['sheet']) if len(df) else '-'} | letters labelled: {n}", "",
             "| Source | Read correctly |", "|---|---|"]
    for name in SOURCES:
        ok = int(df[name].sum()) if len(df) else 0
        lines.append(f"| `{name}` | {100 * ok / n:.1f}% ({ok}/{n}) |" if n else f"| `{name}` | - |")
    lines += ["", "Old GPU version: 97.5%. Old repo OCR reader alone (run #3): 92.5%."]
    out = args.out or s.resolve(s.paths.results_dir) / "mcq_ablation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
