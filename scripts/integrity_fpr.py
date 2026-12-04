"""False-positive rate of the integrity checks on genuine answer sheets (every review flag here is a false positive).

    python scripts/integrity_fpr.py                    # all 50 dataset sheets: metadata + duplicates + AI detector
    python scripts/integrity_fpr.py --limit 5 --ocr    # + OCR-consistency check (runs Stage 1: slow on a laptop)
    python scripts/integrity_fpr.py --extra data/samples/Student_answer.pdf

Positive control for the duplicate check: every genuine page is "re-captured" (1.5 deg rotation, 2 % crop, 90 %
scale, brighter, JPEG quality 60), preprocessed like an upload, and must still match its original, while
different students' pages must not. For information, the teacher-annotated copies in Corrected_Pdf/ are also
compared with their own sheets.

Writes results/integrity_fpr.csv (one row per sheet, Student_N only) and results/integrity_fpr.md.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings, setup_logging  # noqa: E402
from src.integrity import PageStore, check_sheet, get_detector, match_inliers, page_features  # noqa: E402
from src.ocr import get_orientation_fn  # noqa: E402
from src.preprocess import prepare_sheet, preprocess_page  # noqa: E402


def recapture(img: Image.Image) -> Image.Image:
    """Simulate re-submitting the same page: re-photo / re-scan (rotation, crop, scale, light, JPEG)."""
    w, h = img.size
    out = img.convert("RGB").rotate(1.5, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    out = out.crop((int(0.02 * w), int(0.02 * h), int(0.98 * w), int(0.98 * h)))
    out = out.resize((int(out.width * 0.9), int(out.height * 0.9)), Image.Resampling.LANCZOS)
    out = ImageEnhance.Brightness(out).enhance(1.08)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=60)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def student_no(path: Path) -> int:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else 10**6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="First N sheets (Student_1..N)")
    parser.add_argument("--ocr", action="store_true", help="Also run Stage 1 and the OCR-consistency check")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="More genuine sheets (e.g. the sample)")
    parser.add_argument("--no-control", action="store_true", help="Skip the duplicate positive controls")
    parser.add_argument("--name", default="integrity_fpr", help="Output file stem in results/")
    args = parser.parse_args()
    setup_logging("WARNING")
    s = load_settings()
    pdf_dir = s.resolve(s.paths.pdf_dir)
    sheets = sorted((pdf_dir / "Student_Pdf").glob("*.pdf"), key=student_no)[: args.limit] + list(args.extra)
    if not sheets:
        raise SystemExit(f"No sheets in {pdf_dir / 'Student_Pdf'} (set DATA_PDF_DIR)")
    d = s.integrity.duplicates
    store = PageStore(None, d.hash_size ** 2)  # in memory: compare these sheets with each other only
    orient = get_orientation_fn(s)
    detector = get_detector(s)
    key = None
    if args.ocr:
        from src.schemas import AnswerKey
        from src.transcribe import transcribe_sheet

        key = AnswerKey.load(s.resolve(s.paths.data_dir) / s.dataset.key_json)

    rows, feats_by_sheet, recaptured, t0 = [], {}, [], time.perf_counter()
    for i, f in enumerate(sheets, 1):
        t = time.perf_counter()
        pages = prepare_sheet(f, s.preprocess, s.pdf.max_side, orient)
        dataset_sheet = f.parent.name == "Student_Pdf"
        tx = None
        if args.ocr:
            tx, _ = transcribe_sheet(f, s, sheet_name=f.stem, key=key if dataset_sheet else None, pages=pages)
        rep = check_sheet(f.stem, pages, s, paths=[f], tx=tx, detector=detector, store=store,
                          expected_questions=len(key.questions) if key and dataset_sheet else 0)
        live = [p for p in pages if not p.is_blank]
        feats_by_sheet[f.stem] = [page_features(p.display, d) for p in live]
        if not args.no_control:
            for p, fe in zip(live, feats_by_sheet[f.stem]):
                if fe.n < d.min_features:
                    continue
                again = preprocess_page(recapture(p.raw if p.raw is not None else p.display), s.preprocess, p.index,
                                        orient)
                recaptured.append(match_inliers(page_features(again.display, d), fe))
        rows.append({"sheet": f.stem, "pages": len(pages), "blank_pages": len(pages) - len(live),
                     "score": rep.score, "needs_review": rep.needs_review,
                     "review_flags": "; ".join(f"{x.check}: {x.message}" for x in rep.flags if x.severity == "review"),
                     "info_flags": "; ".join(f"{x.check}: {x.message}" for x in rep.flags if x.severity == "info"),
                     "max_p_ai": max(rep.ai_probabilities, default=0.0),
                     "seconds": round(time.perf_counter() - t, 2)})
        print(f"[{i}/{len(sheets)}] {f.stem}: score {rep.score:.2f} review={rep.needs_review} "
              f"P(AI) max {rows[-1]['max_p_ai']:.2f} {rows[-1]['review_flags']}", flush=True)

    # margin of the duplicate check: most matching points between pages of DIFFERENT students (all pairs)
    names = list(feats_by_sheet)
    cross = []
    for a, b in itertools.combinations(names, 2):
        for fa in feats_by_sheet[a]:
            for fb in feats_by_sheet[b]:
                if fa.n >= d.min_features and fb.n >= d.min_features:
                    cross.append((match_inliers(fa, fb), a, b))
    worst = max(cross, default=(0, "", ""))

    annotated = []
    corrected = pdf_dir / "Corrected_Pdf"
    if not args.no_control and corrected.exists():
        for f in sheets:
            c = corrected / f.name
            if f.parent.name != "Student_Pdf" or not c.exists():
                continue
            cp = [page_features(p.display, d) for p in prepare_sheet(c, s.preprocess, s.pdf.max_side, orient)
                  if not p.is_blank]
            own = [fe for fe in feats_by_sheet[f.stem] if fe.n >= d.min_features]
            annotated += [max(match_inliers(x, o) for o in own) for x in cp if x.n >= d.min_features and own]

    n = len(rows)
    flagged = [r for r in rows if r["needs_review"]]
    by_check = {c: sum(1 for r in rows if f"{c}:" in r["review_flags"])
                for c in ("metadata", "duplicate", "ai_image", "ocr_consistency")}
    p_ai = np.array([r["max_p_ai"] for r in rows])
    out_dir = s.resolve(s.paths.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{args.name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# Integrity false-positive rate (genuine sheets)",
        "",
        f"- Sheets: {n} ({sum(r['pages'] for r in rows)} pages), OCR-consistency check: {'on' if args.ocr else 'off'}",
        f"- Detector: {getattr(detector, 'name', 'none')}, threshold {s.integrity.ai_detector.threshold:g}; "
        f"duplicates: ORB {d.orb_features} @ {d.orb_side} px, >= {d.min_inliers} matching points",
        f"- **Needs human review (false positives): {len(flagged)}/{n} = {100 * len(flagged) / n:.1f}%**",
        "- Review flags by check: " + ", ".join(f"{k} {v}/{n}" for k, v in by_check.items()),
        f"- P(AI-generated), max page per sheet: median {np.median(p_ai):.2f}, p95 {np.percentile(p_ai, 95):.2f}, "
        f"max {p_ai.max():.2f}",
        f"- Different students, most matching points between two pages: {worst[0]} ({worst[1]} vs {worst[2]}; "
        f"{len(cross)} page pairs); threshold {d.min_inliers}",
    ]
    if recaptured:
        rec = np.array(recaptured)
        lines.append(f"- **Duplicate check, positive control (re-captured pages): {int((rec >= d.min_inliers).sum())}/"
                     f"{len(rec)} detected**; matching points median {np.median(rec):.0f}, min {rec.min()}")
    if annotated:
        ann = np.array(annotated)
        lines.append(f"- Teacher-annotated copies vs own sheet (info): {int((ann >= d.min_inliers).sum())}/{len(ann)} "
                     f"pages matched; median {np.median(ann):.0f} matching points")
    lines.append(f"- Time: {time.perf_counter() - t0:.0f} s total")
    (out_dir / f"{args.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
