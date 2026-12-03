"""Build an answer-key JSON (key mode): one entry per question number, with a checklist rubric.

Dataset exam (default): Question.txt + answerkey.txt + rubric_notes.yaml -> data/answer_key.json
Any text/PDF key file:  python scripts/build_key.py --from-file data/samples/demo_answer_key.txt --out key.json

Usage:
    python scripts/build_key.py                      # dataset, official MCQ key
    python scripts/build_key.py --teacher-mcq-key    # Q1 = D, as the teacher marked it (benchmark)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_settings, setup_logging  # noqa: E402
from src.keyfile import build_dataset_key, build_key_from_file  # noqa: E402

log = logging.getLogger("build_key")

# The teacher marked Q1 = D where answerkey.txt says B (fitting the teacher's MCQ totals confirms it).
TEACHER_MCQ_OVERRIDES = {1: "D"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-file", type=Path, help="Build from a .txt/.pdf key file instead of the dataset")
    parser.add_argument("--out", type=Path, help="Output JSON (default: data/answer_key.json)")
    parser.add_argument("--teacher-mcq-key", action="store_true", help="Use the teacher's MCQ key (Q1 = D)")
    args = parser.parse_args(argv)

    setup_logging()
    s = get_settings()
    data_dir = s.resolve(s.paths.data_dir)
    if args.from_file:
        key = build_key_from_file(args.from_file, default_marks=s.app.default_max_marks)
        out = args.out or args.from_file.with_suffix(".json")
    else:
        key = build_dataset_key(data_dir / s.dataset.questions_file, data_dir / s.dataset.answer_key_file,
                                data_dir / s.dataset.rubric_file, mcq_marks=s.dataset.mcq_marks,
                                short_marks=s.dataset.short_marks,
                                mcq_overrides=TEACHER_MCQ_OVERRIDES if args.teacher_mcq_key else None)
        out = args.out or data_dir / s.dataset.key_json
    key.save(out)
    log.info("Wrote %s: %d questions, %g marks", out, len(key.questions), key.total_marks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
