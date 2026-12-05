"""Fill the results and cost sections of README.md and docs/DEPLOYMENT.md from a benchmark run.

    python scripts/update_docs.py                                   # results/benchmark.json, else results/laptop/
    python scripts/update_docs.py --benchmark results/benchmark.json --laptop results/laptop/benchmark.json

Replaces the text between the <!-- RESULTS_START/END -->, <!-- COST_START/END --> and <!-- COST_TABLE_START/END -->
markers, so it can be re-run after every benchmark (e.g. when the Kaggle results are added).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import estimate_cost  # noqa: E402

from src.config import ROOT_DIR, load_settings  # noqa: E402


def fmt(v: Any, suffix: str = "") -> str:
    return "n/a" if v is None else f"{v:g}{suffix}"


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {name}_START -->\n).*?(<!-- {name}_END -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"Marker {name}_START/END not found")
    return pat.sub(lambda m: m.group(1) + body.rstrip() + "\n" + m.group(2), text)


def integrity_cell(b: dict[str, Any]) -> str:
    rc, n = b.get("integrity_recheck"), b["n_sheets"]
    if rc:
        return f"{rc['review']}/{n} (pinned detector; {b['stage1']['integrity_review']}/{n} unpinned)"
    return f"{b['stage1']['integrity_review']}/{n}"


def results_block(runs: list[tuple[str, dict[str, Any]]]) -> str:
    old = runs[0][1]["old_gpu"]
    lines = ["| Version | Where | Sheets | MCQ letters read | Short MAE (/2) | Short within ±1 | Sheet total MAE (/50) | "
             "Seconds / sheet | Peak RAM | Integrity false positives |",
             "|---|---|---|---|---|---|---|---|---|---|",
             f"| {old['label']} | Kaggle T4 GPU | - | {old['mcq_read']:g}% | {old['short_mae']:g} | - | - | "
             f"~{old['seconds_per_sheet']:g} | - | - |"]
    notes = []
    for where, b in runs:
        st = b["stage1"]
        for p, m in b["profiles"].items():
            lines.append(f"| Lite, `{p}`{' + escalation' if b['escalate'] else ''} | {where} ({b['machine_short']}) | "
                         f"{b['n_sheets']} | {fmt(st['mcq_read'], '%')} | {fmt(m['short_mae'])} | "
                         f"{fmt(m['short_within_1'], '%')} | {fmt(m['total_mae'])} | {fmt(m['seconds_per_sheet'])} | "
                         f"{fmt(m['peak_ram_gb'])} GB | {integrity_cell(b)} |")
        if b.get("integrity_recheck"):
            notes.append(f"- {where}, integrity: {b['integrity_recheck']['note']}")
        cer = b["cer"]
        notes.append(f"- {where}, {b['date'][:10]}: Stage 1 {fmt(st['seconds_per_sheet'])} s/sheet (+ integrity "
                     f"{fmt(st['integrity_seconds_per_sheet'])} s), grading shown per grader. CER: "
                     + ("not measured (no hand-labelled sheets in `data/labels/`)" if cer["cer"] is None else
                        f"{cer['cer']:g}%" + (f", {cer['note']}" if cer["note"] else "")) + ".")
    return "\n".join(lines + [""] + notes + [
        "- Integrity false-positive rate on all 50 genuine sheets + the demo sheet (separate run, pinned detector "
        "9f10e71, `scripts/integrity_fpr.py`): **0/51**; highest P(AI) 0.64 vs threshold 0.8.",
        "- Seconds per sheet = Stage 1 + integrity + grading, one sheet at a time, averaged over the sheets; it includes "
        "the first sheet's cold start (the shared exam prefix is processed once, then cached by `llama-server`). "
        "Peak RAM includes `llama-server`.",
        "- **Laptop numbers are from a 4-core / 8-thread, 8 GB laptop, not the 8 vCPU / 32 GB server** the cost section "
        "targets. They are a stand-in until the Kaggle CPU run is committed.",
        "- Full tables: [results/summary.md](results/summary.md) (Kaggle) and "
        "[results/laptop/summary.md](results/laptop/summary.md) (laptop)."])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, default=ROOT_DIR / "results" / "benchmark.json")
    parser.add_argument("--laptop", type=Path, default=ROOT_DIR / "results" / "laptop" / "benchmark.json")
    parser.add_argument("--profile", help="Grader whose speed drives the cost (default: config grader.profile)")
    args = parser.parse_args(argv)
    s = load_settings()
    runs = []
    for where, path in (("Kaggle CPU", args.benchmark), ("Laptop", args.laptop)):
        if path.exists():
            b = json.loads(path.read_text(encoding="utf-8"))
            if not b.get("mock"):
                runs.append((where, b))
    if not runs:
        raise SystemExit("No real (non-MOCK) benchmark.json found")
    where, bench = runs[0]
    profile = args.profile if args.profile in bench["profiles"] else (
        s.grader.profile if s.grader.profile in bench["profiles"] else next(iter(bench["profiles"])))
    sps = bench["profiles"][profile]["seconds_per_sheet"]
    e = estimate_cost.estimate(sps, s.cost.sheets_per_month, s.cost.working_days_per_month, 10.0, 85.0)
    source = f"measured on {where} ({bench['machine_short']}), grader `{profile}`, {bench['date'][:10]}"
    if where == "Laptop":
        source += "; NOT the 8 vCPU server: re-run on Kaggle CPU / the server before deciding"
    table = estimate_cost.to_markdown(e, source)
    cheapest = min(e["rows"], key=lambda r: r["batch"])
    fit = "" if e["fits"] else (" **At this speed one server cannot do 5,000 sheets a month** (more hours of work "
                                "than the month has): a second server, a faster CPU or a faster grader is needed.")
    summary = (f"At **{sps:g} s per sheet** ({source}), 5,000 sheets need about **{e['batch_hours']:g} server-hours "
               f"a month**.{fit} Cheapest on-demand option: **{cheapest['provider']} batch-only, "
               f"{estimate_cost.usd_inr(cheapest['batch'], 85)} per month** "
               f"({estimate_cost.per_sheet(cheapest['batch'], e['sheets'], 85)} per sheet); always-on costs "
               f"{estimate_cost.usd_inr(cheapest['always_on'], 85)}. AWS spot batch: "
               f"{estimate_cost.usd_inr(e['spot'][0], 85)} - {estimate_cost.usd_inr(e['spot'][1], 85)}. "
               f"List prices as quoted in July 2026; ₹85 per $.")

    readme = ROOT_DIR / "README.md"
    text = replace_block(readme.read_text(encoding="utf-8"), "RESULTS", results_block(runs))
    text = replace_block(text, "COST", summary)
    readme.write_text(text, encoding="utf-8", newline="\n")
    dep = ROOT_DIR / "docs" / "DEPLOYMENT.md"
    dep.write_text(replace_block(dep.read_text(encoding="utf-8"), "COST_TABLE", table), encoding="utf-8", newline="\n")
    print(f"Updated README.md and docs/DEPLOYMENT.md from {', '.join(w for w, _ in runs)} ({profile}, {sps:g} s/sheet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
