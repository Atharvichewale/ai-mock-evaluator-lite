"""Batch queue: grade every sheet waiting in a folder, resumably (for batch-only and spot servers).

    python scripts/run_batch.py queue/                 # all exams in queue/
    python scripts/run_batch.py queue/ --exam physics-unit-3

Queue layout (one folder per exam; no database):

    queue/<exam>/key.json             answer key (our JSON format), or key.txt / key.pdf with sections
    queue/<exam>/chapter/*            optional chapter / notes files (.md .txt .pdf)
    queue/<exam>/sheets/*.pdf|*.jpg   one file per student sheet (a sub-folder of images = one multi-page sheet)

Results go to <queue>/<exam>/results/<sheet>/ (JSON report + annotated PNGs). A sheet whose report already exists
is skipped, so a run that was interrupted (spot reclaim, reboot) simply continues where it stopped. Models load
once per run; sheets are graded one at a time (the measured setting). Exit code 1 if any sheet failed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings, setup_logging  # noqa: E402
from src.keyfile import build_key_from_file  # noqa: E402
from src.llm import close_all  # noqa: E402
from src.pipeline import Evaluator  # noqa: E402
from src.preprocess import IMAGE_EXTS  # noqa: E402

log = logging.getLogger("batch")
SHEET_EXTS = {".pdf", *IMAGE_EXTS}


def find_key(exam_dir: Path) -> Path | None:
    for name in ("key.json", "key.txt", "key.md", "key.pdf"):
        if (exam_dir / name).exists():
            return exam_dir / name
    return None


def list_sheets(sheets_dir: Path) -> list[tuple[str, list[Path]]]:
    """(sheet name, files): one file per sheet, or a sub-folder of page images (sorted by name)."""
    out = []
    for p in sorted(sheets_dir.iterdir()) if sheets_dir.exists() else []:
        if p.is_file() and p.suffix.lower() in SHEET_EXTS:
            out.append((p.stem, [p]))
        elif p.is_dir():
            pages = sorted(f for f in p.iterdir() if f.suffix.lower() in SHEET_EXTS)
            if pages:
                out.append((p.name, pages))
    return out


def run(queue: Path, exam: str | None = None, evaluator: Evaluator | None = None) -> dict[str, int]:
    s = evaluator.settings if evaluator else load_settings()
    ev = evaluator or Evaluator(s)
    counts = {"graded": 0, "skipped": 0, "failed": 0}
    exams = [queue / exam] if exam else sorted(d for d in queue.iterdir() if d.is_dir())
    for exam_dir in exams:
        key_path = find_key(exam_dir)
        if key_path is None:
            log.warning("%s: no key.json / key.txt / key.pdf, skipped", exam_dir.name)
            continue
        key = build_key_from_file(key_path, default_marks=s.app.default_max_marks)
        chapter = sorted(f for f in (exam_dir / "chapter").glob("*") if f.is_file()) \
            if (exam_dir / "chapter").exists() else []
        for name, files in list_sheets(exam_dir / "sheets"):
            out = exam_dir / "results" / name
            if (out / f"{name}_report.json").exists():
                counts["skipped"] += 1
                continue
            t = time.perf_counter()
            try:
                r = ev.evaluate(files, key, chapter_files=chapter, sheet_name=name, exam=exam_dir.name, out_dir=out)
            except Exception as exc:  # noqa: BLE001 - one bad sheet must not stop the batch
                log.exception("%s/%s failed", exam_dir.name, name)
                out.mkdir(parents=True, exist_ok=True)
                (out / "error.json").write_text(json.dumps({"sheet": name, "error": repr(exc)}), encoding="utf-8")
                counts["failed"] += 1
                continue
            counts["graded"] += 1
            print(f"{exam_dir.name}/{name}: {r.score} | integrity: "
                  f"{r.integrity.status if r.integrity else 'off'} | {time.perf_counter() - t:.0f} s", flush=True)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queue", type=Path, help="Queue folder (one sub-folder per exam)")
    parser.add_argument("--exam", help="Only this exam folder")
    args = parser.parse_args(argv)
    setup_logging()
    t0 = time.perf_counter()
    try:
        counts = run(args.queue, args.exam)
    finally:
        close_all()
    print(f"Batch done in {time.perf_counter() - t0:.0f} s: {counts}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
