"""Chunk chapter material once (cached by file hash) and preview what BM25 retrieves for each question.

    python scripts/build_chapter.py data/chapter/synthetic_data_science.md
    python scripts/build_chapter.py notes.pdf page1.jpg --key data/answer_key.json      # per-question preview
    python scripts/build_chapter.py data/chapter/synthetic_science.md --key data/samples/demo_answer_key.json --no-key-text

Supported files: PDF (text layer; scanned pages go through the Stage-1 OCR), images (OCR), .md / .txt.
The chunks are written to cache/chapters/<file hash>.json - the app and the benchmark reuse them, so the
first upload of a scanned chapter is the only slow one. With --key the context rule is applied per question
(key+chapter / key / chapter / none) exactly as the grader will see it; --no-key-text previews chapter-only
mode (as if the teacher gave no answer key).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings, setup_logging  # noqa: E402
from src.context import ChapterIndex, build_contexts  # noqa: E402
from src.keyfile import build_key_from_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="Chapter files (PDF, images, .md, .txt)")
    ap.add_argument("--key", type=Path, help="Answer key / question file: preview the context per question")
    ap.add_argument("--no-key-text", action="store_true", help="Drop model answers: preview chapter-only mode")
    args = ap.parse_args(argv)
    setup_logging("INFO")
    s = load_settings()
    missing = [str(f) for f in args.files if not f.exists()]
    if missing:
        raise SystemExit(f"File(s) not found: {', '.join(missing)}")

    t = time.perf_counter()
    index = ChapterIndex.from_files(args.files, s)
    print(f"{len(index)} chunk(s) from {len(args.files)} file(s) in {time.perf_counter() - t:.1f} s "
          f"(cache: {s.resolve(s.paths.cache_dir) / 'chapters'})")
    sections = sorted({c.section for c in index.chunks if c.section})
    if sections:
        print("Sections:", "; ".join(sections[:15]) + (" ..." if len(sections) > 15 else ""))
    if not args.key:
        return 0

    key = build_key_from_file(args.key)
    if args.no_key_text:
        for q in key.questions.values():
            if q.qtype != "mcq":
                q.answer_key, q.checklist = "", []
    contexts = build_contexts(key, index, s)
    print(f"\n{'Q':>3}  {'context_used':<12} {'marks from':<10} top chunk")
    for n, ctx in contexts.items():
        top = ctx.chunks[0] if ctx.chunks else None
        where = f"{top.section or top.source} (BM25 {top.score:g})" if top else "-"
        print(f"{n:>3}  {ctx.used:<12} {str(ctx.marks_from):<10} {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
