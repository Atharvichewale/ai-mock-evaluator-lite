"""Multiple-choice (MCQ) letter reading from OCR lines (ported from the old repo).

PaddleOCR line texts are parsed as "number letter", numbered by line ORDER (handwritten numbers are often
misread, e.g. "S." for 5, while the letter is fine). Old repo, Kaggle run #3: 92.5% of letters read correctly
with this reader alone. Letter rules handle "D, All of the mentioned", corrections ("6. B C" -> C), circled
numbers and boxed letters. Graded by string match, no model.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from src.schemas import Line

log = logging.getLogger(__name__)

LEADING_NUM_RE = re.compile(r"^[^0-9A-Za-z]{0,2}([0-9SIlOig]{1,2})(?=[^0-9A-Za-z]|[A-Da-d]|$)")
DIGIT_FIX = str.maketrans({"S": "5", "I": "1", "l": "1", "O": "0", "i": "1", "g": "9"})  # "ig" -> 19
# Circled numbers (1)-(20) that students draw, as OCR returns them: U+2460..U+2473
CIRCLED = {chr(0x2460 + i): f"{i + 1}." for i in range(20)}


def _uncircle(text: str) -> str:
    return "".join(CIRCLED.get(ch, ch) for ch in text)


TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")


def choice_from_text(text: str, numbered: bool = True) -> str | None:
    """Extract the chosen option letter from an MCQ answer as written by a student.

    Handles "D", "b)", "D, All of the mentioned", "B. regression", "A.TP/(TP+FN)", and
    corrections such as "B,8. C, Margin points" or "BC" (crossed-out B, then C): the LAST
    standalone A-D before the option text starts wins. Lower-case letters are accepted only when
    the line had a question number (`numbered`), so stray text is not taken as an answer.
    """
    letters: list[str] = []
    for tok in TOKEN_RE.findall(text):
        if tok.isdigit():
            continue
        if len(tok) == 1:
            if tok.upper() in "ABCD" and (tok.isupper() or numbered):
                letters.append(tok.upper())
            continue
        if set(tok.upper()) <= set("ABCD") and len(tok) <= 3 and (tok.isupper() or numbered):
            letters.append(tok[-1].upper())  # "BC" -> corrected to C
            continue
        break  # option text / words start here
    return letters[-1] if letters else None


# ------------------------------------------------------------------ OCR source
def _leading_number(text: str) -> tuple[int | None, str]:
    text = _uncircle(text)
    m = LEADING_NUM_RE.match(text.strip())
    if not m:
        return None, text
    raw = m.group(1).translate(DIGIT_FIX)
    return (int(raw) if raw.isdigit() else None), text.strip()[m.end():]


# A "number letter" cell inside a line: "1.B", "2. A", "IS .B" (15), "ig. B" (19), "12C". Used to split
# two-column MCQ lines ("1.B 11.B") into cells; single cells keep the full letter rules of choice_from_text.
CELL_RE = re.compile(r"(?<![A-Za-z0-9])([0-9SIlOig]{1,2})\s*[.,:)\-]?\s*(?=[A-Da-d](?![A-Za-z]))")


def _cells(text: str) -> list[str]:
    """Split a line into "number letter" cells when it holds two or more (multi-column MCQ layout)."""
    starts = [m.start() for m in CELL_RE.finditer(text)]
    if len(starts) < 2:
        return [text]
    return [text[a:b].strip() for a, b in zip(starts, [*starts[1:], len(text)])]


def _parse_cell(text: str, ln: Line) -> tuple[int | None, str | None, Line] | None:
    num, rest = _leading_number(text)
    rest = rest.replace("[", " ").replace("]", " ").replace("|", " ")  # boxed letters: [C], |C|
    letter = choice_from_text(rest, numbered=num is not None)
    if num is None and (letter is None or len(text) > 6):
        return None
    return num, letter, ln


def _assign_sequence(items: list[tuple[int | None, str | None, Line]], valid: set[int], top: int
                     ) -> dict[int, tuple[str, Line]]:
    """Number one column of MCQ cells by ORDER, re-synced by OCR'd numbers that fit the sequence.

    The counter starts at the first clean "number letter" cell minus its position, so lines above it
    (e.g. "1.3" with the letter misread) keep their own slot instead of shifting every later answer by one.
    A read number within +-1 of the expected one wins (re-sync); others are OCR misreads ("2C" for 12).
    """
    first = next((i for i, (n, letter, _) in enumerate(items) if n in valid and letter), None)
    if first is None:
        return {}
    out: dict[int, tuple[str, Line]] = {}
    expected = max(min(valid), items[first][0] - first)  # type: ignore[operator]
    for num, letter, ln in items:
        fits = num is not None and num in valid and abs(num - expected) <= 1 and num not in out
        q = num if fits else expected
        if q > top:
            break
        if letter and q in valid and q not in out:
            out[q] = (letter, ln)
        expected = q + 1
    return out


def ocr_mcq_lines(lines: list[Line], mcq_numbers: list[int]) -> dict[int, tuple[str, Line]]:
    """Read "n. X" lines on ONE page. Returns {question_no: (letter, line it was read from)}.

    Numbers come from line order, corrected by OCR'd numbers: handwritten numbers are often misread
    ("S." for 5, "IS" for 15) while the letter is fine, and students write the MCQs top to bottom, so the
    sequence position is the reliable signal. Lines holding several "number letter" cells ("1.B 11.B", a
    two-column layout) are split into cells and each column is numbered on its own. A page only counts as an
    MCQ page if at least 4 cells parse as a clean "number letter" pair.
    """
    if not mcq_numbers:
        return {}
    valid, top = set(mcq_numbers), max(mcq_numbers)
    columns: list[list[tuple[int | None, str | None, Line]]] = []
    for ln in sorted(lines, key=lambda x: x.bbox.y0):
        text = _uncircle(ln.text.strip())
        if not text:
            continue
        for k, cell in enumerate(_cells(text)):
            parsed = _parse_cell(cell, ln)
            if parsed is None:
                continue
            while len(columns) <= k:
                columns.append([])
            columns[k].append(parsed)
    if sum(1 for col in columns for n, letter, _ in col if n in valid and letter) < 4:
        return {}
    out: dict[int, tuple[str, Line]] = {}
    for col in columns:
        for q, v in _assign_sequence(col, valid, top).items():
            out.setdefault(q, v)
    return out


def join_split_lines(lines: list[Line], tolerance: float = 0.5) -> list[Line]:
    """Join lines that sit on the same row by vertical centre (e.g. "6." and "B" read as two lines).

    Segment-level line grouping (src/geometry.group_segments) follows slanted handwriting by comparing facing
    edges, which can leave a small number and a tall letter apart. Then the sequence reader saw "6." (no
    letter) and "B" (no number) as two rows and could shift every later answer by one. Text only: works on
    cached readings too.
    """
    from src.geometry import merge_rows
    from src.schemas import BBox

    if not lines:
        return []
    out = []
    for row in merge_rows([ln.bbox for ln in lines], tolerance):
        if len(row) == 1:
            out.append(lines[row[0]])
            continue
        parts = [lines[i] for i in row]
        weight = sum(max(1, len(p.text)) for p in parts)
        conf = sum(max(1, len(p.text)) * p.confidence for p in parts) / weight
        out.append(parts[0].model_copy(update={
            "text": " ".join(p.text for p in parts), "confidence": conf,
            "bbox": BBox.union([p.bbox for p in parts]), "polys": [q for p in parts for q in p.polys]}))
    return out


def ocr_mcq_letters(lines: list[Line], mcq_numbers: list[int]) -> dict[int, str]:
    """{question_no: letter} for one page (see `ocr_mcq_lines`)."""
    return {q: letter for q, (letter, _) in ocr_mcq_lines(lines, mcq_numbers).items()}


# ----------------------------------------------------------------- combine
def combine(sources: dict[str, dict[int, str]], mcq_numbers: list[int],
            priority: tuple[str, ...] = ("ocr",), strategy: str = "vote") -> dict[int, str]:
    """Combine the readings per question.

    strategy="priority": the first source in `priority` that read a letter wins (others fill gaps).
    strategy="vote": majority vote across sources; ties broken by `priority`.
    """
    final: dict[int, str] = {}
    for q in mcq_numbers:
        votes = {name: src[q] for name, src in sources.items() if src.get(q)}
        if not votes:
            continue
        if strategy == "priority":
            final[q] = next(votes[name] for name in (*priority, *votes) if name in votes)
            continue
        counts = Counter(votes.values())
        best = max(counts.values())
        tied = {letter for letter, c in counts.items() if c == best}
        for name in priority:
            if votes.get(name) in tied:
                final[q] = votes[name]
                break
        else:
            final[q] = sorted(tied)[0]
    return final
