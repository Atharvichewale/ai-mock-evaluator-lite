"""Draw the grading results onto the answer-sheet pages (Pillow, CPU, no model).

Layout per page (same style as ai-mock-evaluator): the preprocessed page, a white side panel on the right with
marks and a short note per answer, a coloured bracket + tick / cross / "?" next to each answer, and a header band.
Page 1's header holds the boxed total. Handwriting is never covered by text.

Boxes come from Stage 1 (`StudentAnswer.segments`: one union box per page the answer is written on), in the
pixel coordinates of `PreparedPage.display`.
"""

from __future__ import annotations

import logging
import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.grade import QuestionGrade, SheetGrade
from src.preprocess import PreparedPage
from src.schemas import BBox, SheetTranscription, score_text

log = logging.getLogger(__name__)

GREEN, ORANGE, RED, AMBER = (22, 150, 60), (230, 130, 0), (210, 30, 30), (200, 150, 0)
INK, GREY = (30, 30, 30), (120, 120, 120)
COLORS = {"correct": GREEN, "partial": ORANGE, "incorrect": RED, "manual_review": AMBER, "not_attempted": GREY}
FONT_CANDIDATES = ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf",
                   "C:/Windows/Fonts/arial.ttf")
COMBINED_WIDTH = 1400


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A TrueType font, falling back to Pillow's built-in scalable font."""
    bold_names = [n.replace("Sans.ttf", "Sans-Bold.ttf").replace("arial.ttf", "arialbd.ttf")
                  for n in FONT_CANDIDATES] if bold else []
    for name in [*bold_names, *FONT_CANDIDATES]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _size(f: ImageFont.FreeTypeFont | ImageFont.ImageFont, fallback: int) -> int:
    return int(getattr(f, "size", fallback))


def draw_mark(d: ImageDraw.ImageDraw, q: QuestionGrade, x: int, y: int, s: int, w: int) -> None:
    """Green tick (correct), orange tick (partial), red cross (incorrect), amber "?" (manual review)."""
    color = COLORS[q.status]
    if q.status == "manual_review":
        d.text((x + s // 2, y + s // 2), "?", font=font(int(s * 1.25), bold=True), fill=color, anchor="mm")
    elif q.status == "incorrect":
        d.line([(x, y), (x + s, y + s)], fill=color, width=w)
        d.line([(x + s, y), (x, y + s)], fill=color, width=w)
    else:
        d.line([(x, y + s * 0.55), (x + s * 0.38, y + s), (x + s, y)], fill=color, width=w, joint="curve")


def mark_label(q: QuestionGrade) -> str:
    if q.status == "manual_review":
        return f"Q{q.question_no}  review"
    return f"Q{q.question_no}  {q.marks:g}/{q.max_marks:g}" + ("  (check)" if q.needs_review else "")


def note_text(q: QuestionGrade) -> str:
    """The short note next to an answer: why it needs review, the right MCQ letter, or the first mistake."""
    if q.status == "manual_review" or (q.needs_review and q.review_reasons):
        return q.review_reasons[0] if q.review_reasons else "Needs manual review"
    if q.status == "correct":
        return ""
    if q.qtype == "mcq":
        return f"Ans: {q.expected}" if q.expected else ""
    return q.mistakes[0] if q.mistakes else q.teacher_comment


def answer_boxes(tx: SheetTranscription) -> dict[int, dict[int, BBox]]:
    """{page: {question_no: union box of the answer's lines on that page}}."""
    out: dict[int, dict[int, BBox]] = {}
    for n, ans in tx.answers.items():
        for seg in ans.segments:
            boxes = out.setdefault(seg.page, {})
            boxes[n] = BBox.union([boxes[n], seg.bbox]) if n in boxes else seg.bbox  # type: ignore[assignment]
    return out


def annotate_page(page: PreparedPage, items: list[tuple[QuestionGrade, BBox]], *, header: str,
                  total_label: str = "", total_color: tuple[int, int, int] = GREEN,
                  notes: list[str] | None = None) -> Image.Image:
    """Render one annotated page."""
    src = page.display.convert("RGB")
    w, h = src.size
    unit = max(1, w // 400)                     # everything scales with the page
    panel_w, header_h = int(w * 0.36), int(h * 0.075) + (10 * unit * len(notes or []))
    canvas = Image.new("RGB", (w + panel_w, h + header_h), "white")
    canvas.paste(src, (0, header_h))
    d = ImageDraw.Draw(canvas)
    f_note, f_mark, f_head, f_small = font(9 * unit), font(11 * unit, bold=True), font(13 * unit, bold=True), \
        font(8 * unit)
    px = w + 6 * unit
    d.line([(w, header_h), (w, h + header_h)], fill=(200, 200, 200), width=unit)

    # header band: sheet / page, notes, total box (page 1)
    d.rectangle([0, 0, w + panel_w, header_h - 1], fill=(246, 247, 250))
    d.text((12 * unit, 8 * unit), header, font=f_head, fill=INK, anchor="lt")
    for i, note in enumerate(notes or []):
        d.text((12 * unit, 8 * unit + _size(f_head, 13) + 4 * unit + i * 10 * unit), note[:120], font=f_small,
               fill=AMBER if note.startswith("Integrity") else GREY, anchor="lt")
    if total_label:
        tw = d.textlength(total_label, font=f_head)
        bx1, by0, by1 = w + panel_w - 12 * unit, 8 * unit, 8 * unit + _size(f_head, 13) + 16 * unit
        bx0 = int(bx1 - tw - 24 * unit)
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=6 * unit, outline=total_color, width=3 * unit, fill="white")
        d.text(((bx0 + bx1) // 2, (by0 + by1) // 2), total_label, font=f_head, fill=total_color, anchor="mm")

    cursor = header_h
    line_h = int(_size(f_note, 9) * 1.25)
    chars = max(20, int((panel_w - 12 * unit) / (_size(f_note, 9) * 0.52)))
    for q, b in sorted(items, key=lambda it: it[1].y0):
        color = COLORS[q.status]
        y0, y1 = b.y0 + header_h, b.y1 + header_h
        bx = min(w - 4 * unit, b.x1 + 6 * unit)
        d.line([(bx, y0), (bx, y1)], fill=color, width=2 * unit)                       # bracket
        s = min(18 * unit, max(10 * unit, y1 - y0))
        draw_mark(d, q, max(2 * unit, b.x0 - s - 4 * unit), y0, s, 3 * unit)          # tick / cross / ?
        ny = max(y0, cursor)
        d.line([(bx, y0 + 4 * unit), (px - 2 * unit, ny + 6 * unit)], fill=color, width=unit)  # leader line
        label = mark_label(q)
        d.text((px, ny), label, font=f_mark, fill=color)
        note = note_text(q)
        if q.qtype == "mcq" and q.status != "manual_review":   # one line per MCQ so 20 fit on a page
            if note:
                d.text((px + d.textlength(label, font=f_mark) + 8 * unit, ny + 2 * unit), note, font=f_note,
                       fill=INK)
            ny += int(_size(f_mark, 11) * 1.25)
        else:
            ny += int(_size(f_mark, 11) * 1.3)
            wrapped = textwrap.wrap(note, chars)
            if len(wrapped) > 3:
                wrapped = wrapped[:3]
                wrapped[2] = wrapped[2][: chars - 1].rstrip() + "…"
            for ln in wrapped:
                d.text((px, ny), ln, font=f_note, fill=INK)
                ny += line_h
        cursor = ny + 4 * unit
    return canvas


def total_color(grade: SheetGrade, pending: int) -> tuple[int, int, int]:
    pct = 100 * grade.total / grade.max_total if grade.max_total else 0.0
    return AMBER if pending else GREEN if pct >= 60 else ORANGE if pct >= 40 else RED


def annotate_sheet(pages: list[PreparedPage], tx: SheetTranscription, grade: SheetGrade, out_dir: Path | str,
                   *, integrity_note: str = "") -> list[Path]:
    """Annotate every non-blank page and save PNGs; the last path is all pages stacked (one download)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes = answer_boxes(tx)
    pending = sum(q.status == "manual_review" for q in grade.questions.values())
    placed = {n for per_page in boxes.values() for n in per_page}
    missing = [n for n, q in grade.questions.items() if n not in placed and q.status != "not_attempted"]
    notes = [n for n in (
        integrity_note,
        "Not attempted: " + ", ".join(f"Q{n}" for n, q in grade.questions.items() if q.status == "not_attempted")
        if any(q.status == "not_attempted" for q in grade.questions.values()) else "",
        "Graded but not located on the page: " + ", ".join(f"Q{n}" for n in missing) if missing else "",
    ) if n]

    shown = [p for p in pages if not p.is_blank] or pages[:1]
    paths, images = [], []
    for i, page in enumerate(shown):
        items = [(grade.questions[n], b) for n, b in boxes.get(page.index, {}).items() if n in grade.questions]
        first = i == 0
        img = annotate_page(page, items, header=f"{tx.sheet_name}  -  page {page.index + 1}/{len(pages)}",
                            total_label=f"Total: {score_text(grade.total, grade.max_total, pending)}" if first else "",
                            total_color=total_color(grade, pending), notes=notes if first else None)
        path = out_dir / f"{tx.sheet_name}_page{page.index + 1}_annotated.png"
        img.save(path, compress_level=6)
        paths.append(path)
        images.append(img)

    scaled = [im.resize((COMBINED_WIDTH, int(im.height * COMBINED_WIDTH / im.width)), Image.Resampling.LANCZOS)
              for im in images]
    combined = Image.new("RGB", (COMBINED_WIDTH, sum(im.height for im in scaled)), "white")
    y = 0
    for im in scaled:
        combined.paste(im, (0, y))
        y += im.height
    combined_path = out_dir / f"{tx.sheet_name}_annotated.png"
    combined.save(combined_path, compress_level=6)
    paths.append(combined_path)
    log.info("Annotated %d page(s) of %s -> %s", len(images), tx.sheet_name, out_dir)
    return paths
