"""Benchmark against the teacher's marks: transcription and grading measured separately (CPU).

    python scripts/benchmark.py --limit 4                                   # default grader, first 4 sheets
    python scripts/benchmark.py --limit 4 --profiles qwen3-1.7b qwen3-4b-instruct   # grader comparison
    python scripts/benchmark.py --sheets Student_1,Student_7 --no-escalate
    MOCK_MODELS=1 python scripts/benchmark.py --sheet-dir data/samples --sheets Student_1   # pipeline check only

Ground truth: data/teacher_marks.csv (Student_N only, built by scripts/prepare_data.py).
- MCQ Q1-20: the CSV holds the option each student chose -> "letters read correctly" (transcription) and
  marks against the TEACHER key (Q1 = D, as the sheets were marked; --official-key for answerkey.txt).
- Short Q21-35: the teacher's marks; blank = not attempted (0); 'NC' etc. and values > max are excluded.
- Sheet totals: the CSV's total column.
- CER (optional): only for sheets with a filled data/labels/<sheet>.json (see data/labels/README.md); with
  fewer than 5 labelled sheets the CER is reported on those only and marked as indicative.

Timing: Stage 1 = preprocessing + OCR + TrOCR (+ VLM) per page, as measured when the page was read (cached pages
keep their original timing, so a cached re-run still reports the real cost). Grading = wall time per sheet per
profile. Peak RAM = this process + its children (llama-server), sampled every 0.25 s, per phase.

Writes results/summary.md (committed), results/benchmark.json (read by estimate_cost.py and the README),
results/benchmark_questions.csv and results/benchmark_sheets.csv (Student_N only).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings, load_settings, setup_logging  # noqa: E402
from src.context import build_contexts  # noqa: E402
from src.grade import Grader  # noqa: E402
from src.integrity import PageStore, check_sheet, get_detector  # noqa: E402
from src.llm import close_all  # noqa: E402
from src.schemas import AnswerKey, SheetTranscription  # noqa: E402
from src.transcribe import get_page_reader, transcribe_sheet  # noqa: E402

TEACHER_MCQ_KEY = {1: "D"}  # the teacher accepted D for Q1 (answerkey.txt says B); fitting the MCQ totals confirms it
OLD_GPU = {  # ai-mock-evaluator (Qwen2.5-VL on a Kaggle T4), as reported for that project
    "label": "Old version (GPU, Kaggle T4)", "mcq_read": 97.5, "short_mae": 0.53, "seconds_per_sheet": 235.0}
LABELS_WANTED = 5


# ------------------------------------------------------------------ helpers
def natural_key(name: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name))


class PeakRam:
    """Peak RSS of this process + children (llama-server), sampled in a thread; reset per phase."""

    def __init__(self, interval: float = 0.25) -> None:
        self.peak, self._stop = 0, False
        self._proc = psutil.Process()
        threading.Thread(target=self._run, args=(interval,), daemon=True).start()

    def _sample(self) -> int:
        total = 0
        for p in [self._proc, *self._proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total

    def _run(self, interval: float) -> None:
        while not self._stop:
            self.peak = max(self.peak, self._sample())
            time.sleep(interval)

    def reset(self) -> None:
        self.peak = self._sample()

    def gb(self) -> float:
        return round(max(self.peak, self._sample()) / 1e9, 2)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_labels(labels_dir: Path) -> dict[str, dict[int, str]]:
    """Filled gold transcriptions: {sheet: {question_no: text}} (template / empty files are skipped)."""
    out: dict[str, dict[int, str]] = {}
    for p in sorted(labels_dir.glob("*.json")):
        if p.stem == "template":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        answers = {int(k): v for k, v in data.get("answers", {}).items() if str(v).strip()}
        if answers:
            out[data.get("sheet", p.stem)] = answers
    return out


def teacher_key(key: AnswerKey, official: bool) -> AnswerKey:
    if official:
        return key
    k = key.model_copy(deep=True)
    for n, letter in TEACHER_MCQ_KEY.items():
        if n in k.questions:
            k.questions[n] = k.questions[n].model_copy(update={"answer_key": letter})
    return k


def teacher_value(raw: str, max_marks: float) -> tuple[float | None, str]:
    raw = str(raw).strip()
    if raw == "":
        return 0.0, ""
    try:
        v = float(raw)
    except ValueError:
        return None, f"teacher value '{raw}'"
    return (None, f"teacher value {raw} > max") if v > max_marks else (v, "")


def pct(x: pd.Series) -> float | None:
    return round(100 * float(x.mean()), 1) if len(x) else None


def mean(x: pd.Series, nd: int = 2) -> float | None:
    return round(float(x.mean()), nd) if len(x) else None


def fmt(v: Any, suffix: str = "") -> str:
    return "n/a" if v is None else f"{v:g}{suffix}" if isinstance(v, (int, float)) else str(v)


# ------------------------------------------------------------------ phases
def run_stage1(sheets: list[Path], s: Settings, key: AnswerKey, ram: PeakRam, integrity: bool,
               labels: pd.DataFrame) -> tuple[dict[str, SheetTranscription], list[dict], dict[str, Any]]:
    reader = get_page_reader(s)
    detector = get_detector(s) if integrity else None
    store = PageStore(None, s.integrity.duplicates.hash_size ** 2)  # these sheets compared with each other only
    txs, rows = {}, []
    ram.reset()
    for i, path in enumerate(sheets, 1):
        t = time.perf_counter()
        tx, pages = transcribe_sheet(path, s, sheet_name=path.stem, key=key, reader=reader)
        wall = time.perf_counter() - t
        measured = tx.seconds.get("preprocess", 0.0) + sum(sum(p.seconds.get(k, 0.0) for k in ("ocr", "trocr", "vlm"))
                                                          for p in tx.pages)
        rep = None
        if integrity:
            rep = check_sheet(path.stem, pages, s, paths=[path], tx=tx, expected_questions=len(key.questions),
                              store=store, detector=detector)
        txs[path.stem] = tx
        lab = labels.loc[path.stem] if path.stem in labels.index else None
        mcq_ok = mcq_n = 0
        for n, q in key.questions.items():
            if q.qtype != "mcq" or lab is None or not str(lab.get(f"Q{n}", "")).strip():
                continue
            a = tx.answers.get(n)
            mcq_n += 1
            mcq_ok += bool(a and a.mcq_letter and a.mcq_letter.upper() == str(lab[f"Q{n}"]).strip().upper())
        rows.append({"sheet": path.stem, "pages": len(tx.pages), "cache_hits": tx.cache_hits,
                     "stage1_seconds": round(measured, 1), "stage1_wall_this_run": round(wall, 1),
                     "ocr_s": round(sum(p.seconds.get("ocr", 0.0) for p in tx.pages), 1),
                     "trocr_s": round(sum(p.seconds.get("trocr", 0.0) for p in tx.pages), 1),
                     "answers_found": len(tx.answers), "mcq_read_ok": mcq_ok, "mcq_labelled": mcq_n,
                     "integrity_seconds": round(sum(rep.seconds.values()), 1) if rep else 0.0,
                     "integrity_review": bool(rep and rep.needs_review),
                     "integrity_flags": "; ".join(f"{f.check}: {f.message}" for f in rep.flags) if rep else "",
                     "max_p_ai": max(rep.ai_probabilities, default=0.0) if rep else None})
        print(f"[stage 1 {i}/{len(sheets)}] {path.stem}: {rows[-1]['stage1_seconds']} s measured "
              f"({tx.cache_hits} cached page(s)), MCQ read {mcq_ok}/{mcq_n}, integrity review={rows[-1]['integrity_review']}",
              flush=True)
        del pages
    return txs, rows, {"peak_ram_gb": ram.gb()}


def run_grading(profile: str, txs: dict[str, SheetTranscription], s: Settings, key: AnswerKey,
                labels: pd.DataFrame, ram: PeakRam, escalate: bool) -> tuple[list[dict], list[dict], dict[str, Any]]:
    gs = s.model_copy(deep=True)
    gs.grader.profile = profile
    if not escalate:
        gs.grader.escalate_profile = None
    grader = Grader(gs)
    contexts = build_contexts(key, None, gs)
    qrows, srows = [], []
    ram.reset()
    for i, (sheet, tx) in enumerate(txs.items(), 1):
        t = time.perf_counter()
        g = grader.grade_sheet(tx, contexts)
        secs = time.perf_counter() - t
        lab = labels.loc[sheet] if sheet in labels.index else None
        for n, q in g.questions.items():
            row = {"profile": profile, "sheet": sheet, "question_no": n, "qtype": q.qtype, "pred_marks": q.marks,
                   "max_marks": q.max_marks, "status": q.status, "needs_review": q.needs_review,
                   "escalated": q.escalated, "confidence": q.confidence, "student_answer": q.student_answer[:200],
                   "teacher_marks": None, "excluded": ""}
            if lab is None:
                row["excluded"] = "no label"
            elif q.status == "manual_review":
                row["excluded"] = "manual review (no marks)"
            elif q.qtype == "mcq":
                letter = str(lab.get(f"Q{n}", "")).strip().upper()
                row["teacher_marks"] = q.max_marks if letter and letter == key.questions[n].answer_key else 0.0
            else:
                row["teacher_marks"], row["excluded"] = teacher_value(lab.get(f"Q{n}", ""), q.max_marks)
            if row["teacher_marks"] is not None:
                row["abs_err"] = abs(q.marks - row["teacher_marks"])
            qrows.append(row)
        teacher_total = None
        if lab is not None:
            try:
                teacher_total = float(lab.get("total", ""))
            except ValueError:
                pass
        srows.append({"profile": profile, "sheet": sheet, "pred_total": g.total, "teacher_total": teacher_total,
                      "total_abs_err": None if teacher_total is None else round(abs(g.total - teacher_total), 2),
                      "grade_seconds": round(secs, 1), "calls": len(g.calls),
                      "failed_calls": sum(not c.ok for c in g.calls),
                      "escalated": sum(q.escalated for q in g.questions.values()),
                      "needs_review": sum(q.needs_review for q in g.questions.values())})
        print(f"[grade {profile} {i}/{len(txs)}] {sheet}: {g.total:g} vs teacher {fmt(teacher_total)} in {secs:.1f} s",
              flush=True)
    peak = ram.gb()
    close_all()  # stop this profile's llama-server(s) before the next profile
    return qrows, srows, {"peak_ram_gb": peak}


def profile_metrics(q: pd.DataFrame, sh: pd.DataFrame, stage1: pd.DataFrame) -> dict[str, Any]:
    ok = q[(q["excluded"] == "") & q["teacher_marks"].notna()]
    short, mcq = ok[ok["qtype"] == "short"], ok[ok["qtype"] == "mcq"]
    tot = sh["total_abs_err"].dropna()
    grade_s = float(sh["grade_seconds"].mean())
    stage1_s = float(stage1["stage1_seconds"].mean()) + float(stage1["integrity_seconds"].mean())
    return {
        "short_mae": mean(short["abs_err"]), "short_within_1": pct(short["abs_err"] <= 1),
        "short_exact": pct(short["abs_err"] == 0), "short_compared": int(len(short)),
        "mcq_marks_agree": pct(mcq["abs_err"] == 0),
        "total_mae": mean(tot), "total_within_1": pct(tot <= 1), "total_within_3": pct(tot <= 3),
        "grade_seconds_per_sheet": round(grade_s, 1),
        "seconds_per_sheet": round(stage1_s + grade_s, 1),
        "needs_review_questions": int(q["needs_review"].sum()), "escalated_questions": int(q["escalated"].sum()),
        "failed_calls": int(sh["failed_calls"].sum()),
        "excluded_questions": int((q["excluded"] != "").sum()),
    }


def cer_metrics(labels: dict[str, dict[int, str]], txs: dict[str, SheetTranscription]) -> dict[str, Any]:
    dist = chars = 0
    sheets = [s for s in labels if s in txs]
    for sheet in sheets:
        for n, gold in labels[sheet].items():
            a = txs[sheet].answers.get(n)
            g, p = norm_text(gold), norm_text(a.text if a else "")
            dist += edit_distance(p, g)
            chars += len(g)
    return {"cer": round(100 * dist / chars, 1) if chars else None, "labelled_sheets": len(sheets),
            "labelled_sheets_total": len(labels), "chars": chars,
            "note": ("" if len(sheets) >= LABELS_WANTED else
                     f"CER on {len(sheets)} labelled sheet(s) only (fewer than {LABELS_WANTED}): indicative")}


# ------------------------------------------------------------------ report
def summary_markdown(res: dict[str, Any]) -> str:
    st, cer = res["stage1"], res["cer"]
    lines = [
        "# Benchmark results",
        "",
        f"- Date: {res['date']} | Mode: {'**MOCK (fake models: numbers are meaningless)**' if res['mock'] else 'real models'}",
        f"- Machine: {res['machine']}",
        f"- Sheets: {res['n_sheets']} ({', '.join(res['sheets'])}) | MCQ key: {res['mcq_key']} | "
        f"escalation: {'on' if res['escalate'] else 'off'}",
        "",
        "## Transcription (Stage 1, model-independent)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| MCQ letters read correctly (vs teacher CSV) | {fmt(st['mcq_read'], '%')} ({st['mcq_read_ok']}/{st['mcq_labelled']}) |",
        "| CER of short answers (hand labels, optional) | "
        + ("not measured: no filled sheets in data/labels/" if cer["cer"] is None else
           f"{cer['cer']:g}%" + (f" - {cer['note']}" if cer["note"] else f" ({cer['labelled_sheets']} sheets)")) + " |",
        f"| Stage 1 seconds per sheet (OCR + TrOCR + preprocessing) | {fmt(st['seconds_per_sheet'])} |",
        f"| Integrity seconds per sheet | {fmt(st['integrity_seconds_per_sheet'])} |",
        f"| Peak RAM, Stage 1 + integrity (GB) | {fmt(st['peak_ram_gb'])} |",
        f"| Integrity false positives (genuine sheets sent to review) | {st['integrity_review']}/{res['n_sheets']} "
        f"= {fmt(st['integrity_fpr'], '%')} |",
        "",
        "## Grading (Stage 2) per grader",
        "",
        "| Grader | Short MAE (/2) | Short within ±1 | Short exact | Total MAE (/50) | Total within ±1 / ±3 | "
        "Grading s/sheet | Total s/sheet | Peak RAM GB | Review / escalated / failed calls |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p, m in res["profiles"].items():
        lines.append(f"| `{p}` | {fmt(m['short_mae'])} | {fmt(m['short_within_1'], '%')} | {fmt(m['short_exact'], '%')} | "
                     f"{fmt(m['total_mae'])} | {fmt(m['total_within_1'], '%')} / {fmt(m['total_within_3'], '%')} | "
                     f"{fmt(m['grade_seconds_per_sheet'])} | {fmt(m['seconds_per_sheet'])} | {fmt(m['peak_ram_gb'])} | "
                     f"{m['needs_review_questions']} / {m['escalated_questions']} / {m['failed_calls']} |")
    o = res["old_gpu"]
    lines += [
        "",
        "## Lite (CPU) vs old version (GPU)",
        "",
        "| Version | MCQ letters read | Short MAE (/2) | Seconds per sheet | Hardware |",
        "|---|---|---|---|---|",
        f"| {o['label']} | {o['mcq_read']:g}% | {o['short_mae']:g} | ~{o['seconds_per_sheet']:g} | T4 GPU (16 GB) |",
        *[f"| Lite, `{p}` | {fmt(st['mcq_read'], '%')} | {fmt(m['short_mae'])} | {fmt(m['seconds_per_sheet'])} | "
          f"{res['machine_short']} |" for p, m in res["profiles"].items()],
        "",
        "## Per sheet",
        "",
        "| Grader | Sheet | Predicted | Teacher | Abs. error | Grading s | Stage 1 s |",
        "|---|---|---|---|---|---|---|",
        *[f"| `{r['profile']}` | {r['sheet']} | {r['pred_total']:g} | {fmt(r['teacher_total'])} | "
          f"{fmt(r['total_abs_err'])} | {r['grade_seconds']:g} | {res['stage1_by_sheet'].get(r['sheet'], '')} |"
          for r in res["sheet_rows"]],
        "",
        f"Small sample ({res['n_sheets']} sheets): treat differences between graders as indicative. Short answers: "
        "blank teacher cell = 0 (not attempted); non-numeric or > max teacher values are excluded. Questions that went "
        "to manual review have no marks and are excluded from the per-question metrics (they count 0 in the "
        "predicted total). Stage-1 seconds are the measured cost of reading each page (kept with the page cache).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="First N sheets (Student_1..N)")
    parser.add_argument("--sheets", help="Comma-separated sheet names, e.g. Student_1,Student_7")
    parser.add_argument("--sheet-dir", type=Path, help="Folder with the sheet PDFs (default: <DATA_PDF_DIR>/Student_Pdf)")
    parser.add_argument("--profiles", nargs="+", help="Grader profiles to compare (default: config grader.profile)")
    parser.add_argument("--no-escalate", action="store_true", help="Do not escalate low-confidence answers")
    parser.add_argument("--no-integrity", action="store_true", help="Skip the integrity checks")
    parser.add_argument("--official-key", action="store_true", help="MCQ marks against answerkey.txt (Q1 = B)")
    parser.add_argument("--out", type=Path, help="Output folder (default: results/)")
    args = parser.parse_args(argv)
    setup_logging("WARNING")
    s = load_settings()
    data = s.resolve(s.paths.data_dir)
    sheet_dir = args.sheet_dir or s.resolve(s.paths.pdf_dir) / "Student_Pdf"
    files = sorted(sheet_dir.glob("*.pdf"), key=lambda p: natural_key(p.stem))
    if args.sheets:
        wanted = [x.strip() for x in args.sheets.split(",") if x.strip()]
        files = [f for f in files if f.stem in wanted]
    files = files[: args.limit] if args.limit else files
    if not files:
        raise SystemExit(f"No sheets found in {sheet_dir} (set DATA_PDF_DIR or --sheet-dir)")
    labels = pd.read_csv(data / s.dataset.teacher_marks_file, dtype=str, keep_default_na=False).set_index("sheet")
    key = teacher_key(AnswerKey.load(data / s.dataset.key_json), args.official_key)
    profiles = args.profiles or [s.grader.profile]
    out = args.out or s.resolve(s.paths.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    ram = PeakRam()
    vm = psutil.virtual_memory()
    machine = (f"{platform.system()} {platform.machine()}, {psutil.cpu_count()} vCPU ({psutil.cpu_count(logical=False)} "
               f"physical), {vm.total / 1e9:.0f} GB RAM, Python {platform.python_version()}")

    t0 = time.perf_counter()
    txs, s1_rows, s1_info = run_stage1(files, s, key, ram, not args.no_integrity, labels)
    stage1 = pd.DataFrame(s1_rows)
    qrows, srows, prof_info = [], [], {}
    for p in profiles:
        q, sh, info = run_grading(p, txs, s, key, labels, ram, not args.no_escalate)
        qrows += q
        srows += sh
        prof_info[p] = info
    qdf, sdf = pd.DataFrame(qrows), pd.DataFrame(srows)
    profiles_out = {}
    for p in profiles:
        m = profile_metrics(qdf[qdf["profile"] == p], sdf[sdf["profile"] == p], stage1)
        profiles_out[p] = {**m, **prof_info[p]}

    res = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}", "mock": s.mock_models, "machine": machine,
        "machine_short": f"CPU, {psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads, "
                         f"{psutil.virtual_memory().total / 2**30:.0f} GB RAM", "vcpus": psutil.cpu_count(),
        "n_sheets": len(files), "sheets": [f.stem for f in files],
        "mcq_key": "official answerkey.txt" if args.official_key else "teacher key (Q1 = D)",
        "escalate": not args.no_escalate and bool(s.grader.escalate_profile),
        "stage1": {
            "mcq_read": round(100 * stage1["mcq_read_ok"].sum() / stage1["mcq_labelled"].sum(), 1)
            if stage1["mcq_labelled"].sum() else None,
            "mcq_read_ok": int(stage1["mcq_read_ok"].sum()), "mcq_labelled": int(stage1["mcq_labelled"].sum()),
            "seconds_per_sheet": round(float(stage1["stage1_seconds"].mean()), 1),
            "integrity_seconds_per_sheet": round(float(stage1["integrity_seconds"].mean()), 1),
            "peak_ram_gb": s1_info["peak_ram_gb"],
            "integrity_review": int(stage1["integrity_review"].sum()),
            "integrity_fpr": None if args.no_integrity else round(100 * float(stage1["integrity_review"].mean()), 1),
        },
        "cer": cer_metrics(load_labels(data / "labels"), txs),
        "profiles": profiles_out, "old_gpu": OLD_GPU,
        "stage1_by_sheet": dict(zip(stage1["sheet"], stage1["stage1_seconds"])),
        "sheet_rows": srows, "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "benchmark.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    qdf.to_csv(out / "benchmark_questions.csv", index=False)
    stage1.merge(sdf, on="sheet", how="right").to_csv(out / "benchmark_sheets.csv", index=False)
    md = summary_markdown(res)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
