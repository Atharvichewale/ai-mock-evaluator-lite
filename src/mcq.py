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

LEADING_NUM_RE = re.compile(r"^[^0-9A-Za-z]{0,2}([0-9SIlO]{1,2})(?=[^0-9A-Za-z]|[A-Da-d]|$)")
DIGIT_FIX = str.maketrans({"S": "5", "I": "1", "l": "1", "O": "0"})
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


def ocr_mcq_lines(lines: list[Line], mcq_numbers: list[int]) -> dict[int, tuple[str, Line]]:
    """Read "n. X" lines on ONE page. Returns {question_no: (letter, line it was read from)}.

    Numbers come from line order, corrected by OCR'd numbers: handwritten numbers are often misread
    ("S." for 5, "IS" for 15) while the letter is fine, and students write the MCQs top to bottom, so the
    sequence position is the reliable signal. A page only counts as an MCQ page if at least 4 lines parse
    as a clean "number letter" pair.
    """
    if not mcq_numbers:
        return {}
    valid, top = set(mcq_numbers), max(mcq_numbers)
    parsed: list[tuple[int | None, str | None, Line]] = []
    for ln in sorted(lines, key=lambda x: x.bbox.y0):
        text = ln.text.strip()
        if not text:
            continue
        num, rest = _leading_number(text)
        rest = rest.replace("[", " ").replace("]", " ").replace("|", " ")  # boxed letters: [C], |C|
        letter = choice_from_text(rest, numbered=num is not None)
        if num is None and (letter is None or len(text) > 6):
            continue
        parsed.append((num, letter, ln))
    clean = [n for n, letter, _ in parsed if n in valid and letter]
    if len(clean) < 4:
        return {}
    out: dict[int, tuple[str, Line]] = {}
    expected = clean[0]
    for num, letter, ln in parsed:
        q = num if num is not None and num in valid and expected <= num <= expected + 1 else expected
        if q > top or (num is not None and num > top and num != q):
            break
        if letter and q in valid:
            out[q] = (letter, ln)
        expected = q + 1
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
