"""Monthly cost of grading on one 8 vCPU / 32 GB CPU server: always-on vs batch-only vs spot, USD and INR.

    python scripts/estimate_cost.py                              # seconds/sheet from results/benchmark.json
    python scripts/estimate_cost.py --profile qwen3-1.7b --sheets-per-month 5000
    python scripts/estimate_cost.py --seconds-per-sheet 180 --markdown docs/cost_table.md

Seconds per sheet are MEASURED by scripts/benchmark.py (Stage 1 + integrity + grading, one sheet at a time). The
benchmark machine may differ from the 8 vCPU server: --speedup scales the measured time (default 1.0 = assume the
server is as fast as the benchmark machine; anything else is an estimate and is labelled as such).

Prices are list prices noted in July 2026 (see PRICES); check the provider's page before committing to them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings  # noqa: E402

PRICE_DATE = "July 2026"
HOURS_PER_MONTH = 730
PRICES: list[dict[str, Any]] = [
    {"name": "Hetzner Cloud CCX33", "spec": "8 dedicated vCPU, 32 GB", "region": "",
     "hourly": 0.2233, "monthly": 163.0,
     "batch_note": "billed while the server exists, even powered off: batch = create from snapshot, delete after"},
    {"name": "DigitalOcean g-8vcpu-32gb", "spec": "8 dedicated vCPU, 32 GB", "region": "",
     "hourly": 0.3452, "monthly": 252.0,
     "batch_note": "billed while the droplet exists, even powered off: batch = create from snapshot, destroy after"},
    {"name": "AWS m7i.2xlarge", "spec": "8 vCPU, 32 GB", "region": "Linux on-demand",
     "hourly": 0.4032, "monthly": round(0.4032 * HOURS_PER_MONTH, 2),
     "batch_note": "stopped instances do not pay compute (the EBS disk still costs a little)"},
]
SPOT = {"name": "AWS m7i.2xlarge spot", "low": 0.14, "high": 0.17,
        "note": "approx. range, varies by zone and hour; can be interrupted (the batch queue resumes)"}


def load_benchmark(paths: list[Path]) -> tuple[dict[str, Any] | None, Path | None]:
    for p in paths:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), p
    return None, None


def estimate(seconds_per_sheet: float, sheets: int, days: int, startup_minutes: float, inr: float,
             workers: int = 1) -> dict[str, Any]:
    """All scenarios for one sheet time. Batch hours = work hours + one start-up per batch day."""
    work_h = sheets * seconds_per_sheet / 3600 / workers
    batch_h = work_h + days * startup_minutes / 60
    capacity = int(HOURS_PER_MONTH * 3600 / seconds_per_sheet * workers)
    rows = []
    for p in PRICES:
        always = p["monthly"]
        batch = min(batch_h * p["hourly"], p["monthly"])
        rows.append({"provider": p["name"], "spec": p["spec"], "region": p["region"], "hourly": p["hourly"],
                     "always_on": always, "batch": round(batch, 2), "note": p["batch_note"]})
    spot = (round(batch_h * SPOT["low"], 2), round(batch_h * SPOT["high"], 2))
    return {"seconds_per_sheet": seconds_per_sheet, "sheets": sheets, "work_hours": round(work_h, 1),
            "batch_hours": round(batch_h, 1), "hours_per_day": round(batch_h / days, 2), "capacity": capacity,
            "fits": capacity >= sheets, "rows": rows, "spot": spot, "inr": inr}


def usd_inr(usd: float, inr: float) -> str:
    return f"${usd:,.2f} (₹{usd * inr:,.0f})"


def per_sheet(usd: float, sheets: int, inr: float) -> str:
    return f"${usd / sheets:.4f} (₹{usd / sheets * inr:.2f})"


def to_markdown(e: dict[str, Any], source: str) -> str:
    n, inr = e["sheets"], e["inr"]
    lines = [
        f"Inputs: **{e['seconds_per_sheet']:g} s per sheet** ({source}), **{n:,} sheets/month**, one sheet at a "
        f"time per server. Work: {e['work_hours']:g} h/month; with a daily start-up: **{e['batch_hours']:g} h/month** "
        f"(~{e['hours_per_day']:g} h per day). One always-on server can grade about {e['capacity']:,} sheets/month "
        f"({'enough' if e['fits'] else '**not enough: add servers or workers**'}). "
        f"Prices: list prices as quoted in {PRICE_DATE} (they vary by region: check before buying); ₹{inr:g} per $.",
        "",
        "| Option | Price (list, " + PRICE_DATE + ") | Always-on / month | Batch-only / month | Batch per sheet |",
        "|---|---|---|---|---|",
    ]
    for r in e["rows"]:
        spec = r['spec'] + (f", {r['region']}" if r['region'] else "")
        lines.append(f"| {r['provider']} ({spec}) | ${r['hourly']:.4f}/h | "
                     f"{usd_inr(r['always_on'], inr)} | {usd_inr(r['batch'], inr)} | {per_sheet(r['batch'], n, inr)} |")
    lo, hi = e["spot"]
    lines.append(f"| {SPOT['name']} (batch only) | ~${SPOT['low']:.2f}-{SPOT['high']:.2f}/h | - | "
                 f"{usd_inr(lo, inr)} - {usd_inr(hi, inr)} | {per_sheet(lo, n, inr)} - {per_sheet(hi, n, inr)} |")
    lines += ["", "Batch notes: " + "; ".join(f"{r['provider']}: {r['note']}" for r in e["rows"])
              + f"; spot: {SPOT['note']}.",
              "Not included: disk / snapshot storage, backups, bandwidth (small at this volume), and the 1-2 h of "
              "engineering per month to look after the server."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, help="benchmark.json (default: results/, then results/laptop/)")
    parser.add_argument("--profile", help="Grader profile row of the benchmark (default: config grader.profile)")
    parser.add_argument("--seconds-per-sheet", type=float, help="Override the measured time")
    parser.add_argument("--speedup", type=float, default=1.0,
                        help="Target server vs benchmark machine (>1 = faster); != 1 makes the time an estimate")
    parser.add_argument("--sheets-per-month", type=int)
    parser.add_argument("--days", type=int, help="Batch days per month (default: config cost.working_days_per_month)")
    parser.add_argument("--startup-minutes", type=float, default=10.0,
                        help="Per batch day: create the server, load models (estimate)")
    parser.add_argument("--workers", type=int, default=1, help="Sheets graded in parallel per server (1 = measured)")
    parser.add_argument("--inr", type=float, default=85.0, help="Rupees per US dollar")
    parser.add_argument("--markdown", type=Path, help="Also write the table to this file")
    args = parser.parse_args(argv)
    s = load_settings()
    results = s.resolve(s.paths.results_dir)
    sheets = args.sheets_per_month or s.cost.sheets_per_month
    days = args.days or s.cost.working_days_per_month

    if args.seconds_per_sheet:
        sps, source = args.seconds_per_sheet, "given on the command line"
    else:
        bench, path = load_benchmark([args.benchmark] if args.benchmark else
                                     [results / "benchmark.json", results / "laptop" / "benchmark.json"])
        if bench is None:
            raise SystemExit("No benchmark.json found: run scripts/benchmark.py first, or pass --seconds-per-sheet")
        if bench.get("mock"):
            raise SystemExit(f"{path} is a MOCK run (meaningless times): run the benchmark with real models")
        profile = args.profile if args.profile in bench["profiles"] else (
            s.grader.profile if s.grader.profile in bench["profiles"] else next(iter(bench["profiles"])))
        sps = bench["profiles"][profile]["seconds_per_sheet"]
        source = (f"measured, grader `{profile}`, {bench['n_sheets']} sheets, {bench['machine_short']}, "
                  f"{bench['date'][:10]}")
    if args.speedup != 1.0:
        sps = round(sps / args.speedup, 1)
        source += f"; scaled by an assumed speed-up of {args.speedup:g}x (ESTIMATE)"
    e = estimate(sps, sheets, days, args.startup_minutes, args.inr, args.workers)
    if args.workers != 1:
        source += f"; {args.workers} parallel workers (not measured: ESTIMATE)"
    md = to_markdown(e, source)
    print(md)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
