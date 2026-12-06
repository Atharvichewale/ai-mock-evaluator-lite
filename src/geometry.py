"""Line geometry shared by OCR, TrOCR and the VLM: rotated crops of slanted handwriting and line grouping.

Handwritten lines on a phone photo slope. Their axis-aligned boxes overlap the next line by half a line
height, so cropping (or merging) by box pulls neighbouring lines into one crop and the recogniser returns
garbage. PaddleOCR's detector gives a 4-point quad per text segment; we crop along the quad (perspective
warp, as PaddleOCR's own pipeline does) and join segments into a line only when they sit side by side.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.schemas import BBox

Quad = list[list[int]]  # 4 points (x, y): top-left, top-right, bottom-right, bottom-left


def as_quad(points: object) -> np.ndarray:
    """Any 4-point polygon -> float32 (4, 2) ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:  # irregular polygon: fall back to its minimum-area rectangle
        import cv2

        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def quad_height(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


def quad_width(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)


def quad_bbox(q: np.ndarray, width: int | None = None, height: int | None = None) -> BBox:
    x1 = int(np.ceil(q[:, 0].max()))
    y1 = int(np.ceil(q[:, 1].max()))
    if width is not None:
        x1 = min(x1, width - 1)
    if height is not None:
        y1 = min(y1, height - 1)
    return BBox(x0=max(0, int(q[:, 0].min())), y0=max(0, int(q[:, 1].min())), x1=x1, y1=y1)


def warp_quad(img: np.ndarray, quad: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """Perspective-crop a (possibly slanted) quad to an upright strip.

    `pad` grows the quad by that fraction of its height on every side (TrOCR likes a margin).
    """
    import cv2

    q = quad.astype(np.float32).copy()
    if pad:
        h = quad_height(q)
        centre = q.mean(axis=0)
        ux = (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6)
        uy = (q[3] - q[0]) / max(np.linalg.norm(q[3] - q[0]), 1e-6)
        for i in range(4):
            sx = 1 if np.dot(q[i] - centre, ux) > 0 else -1
            sy = 1 if np.dot(q[i] - centre, uy) > 0 else -1
            q[i] += pad * h * (sx * ux + sy * uy)
    w, h = max(1, round(quad_width(q))), max(1, round(quad_height(q)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w, h),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h >= 1.5 * w:  # vertical strip -> rotate (PaddleOCR does the same)
        out = np.rot90(out)
    return out


def hstack_strips(strips: list[np.ndarray], gap: int = 16) -> np.ndarray:
    """Join several segment strips of one line into one image (same height, white gap between)."""
    import cv2

    if len(strips) == 1:
        return strips[0]
    h = max(s.shape[0] for s in strips)
    parts = []
    for i, s in enumerate(strips):
        if s.shape[0] != h:
            s = cv2.resize(s, (max(1, round(s.shape[1] * h / s.shape[0])), h), interpolation=cv2.INTER_CUBIC)
        if i:
            parts.append(np.full((h, gap, s.shape[2]), 255, dtype=s.dtype))
        parts.append(s)
    return np.hstack(parts)


def crop_line(image: Image.Image, box: BBox, polys: list[Quad] | None = None, pad_x: int = 8, pad_y: int = 4,
              quad_pad: float = 0.08) -> Image.Image:
    """Crop one text line from a page: along its quads when known (slanted handwriting), else by its box."""
    if polys:
        rgb = np.array(image.convert("RGB"))
        return Image.fromarray(hstack_strips([warp_quad(rgb, as_quad(p), pad=quad_pad) for p in polys]))
    w, h = image.size
    return image.crop((max(0, box.x0 - pad_x), max(0, box.y0 - pad_y), min(w, box.x1 + pad_x + 1),
                       min(h, box.y1 + pad_y + 1))).convert("RGB")


def drop_specks(quads: list[np.ndarray], min_area_frac: float = 0.25) -> list[np.ndarray]:
    """Remove tiny detections (dots, stray marks) smaller than `min_area_frac` x median height squared.

    A circled question number alone is about one line-height square, so it survives.
    """
    if len(quads) < 3:
        return quads
    med_h = float(np.median([quad_height(q) for q in quads]))
    return [q for q in quads if quad_width(q) * quad_height(q) >= min_area_frac * med_h * med_h]


def group_segments(quads: list[np.ndarray], tolerance: float = 0.5, overlap: float = 0.3) -> list[list[int]]:
    """Group segment quads into text lines; returns indices, left to right within a line, lines top to bottom.

    Segment B continues the line ending in segment A when B starts right of A (up to `overlap` x height of
    horizontal overlap) and B's left-edge centre is within `tolerance` x height of A's right-edge centre.
    Comparing the facing edges (not box centres) follows the slope of the line.
    """
    rows: list[list[int]] = []
    for i in sorted(range(len(quads)), key=lambda k: float(quads[k][:, 0].min())):
        q = quads[i]
        hq, left_y, x0 = quad_height(q), float((q[0, 1] + q[3, 1]) / 2), float(q[:, 0].min())
        best: tuple[float, list[int]] | None = None
        for row in rows:
            last = quads[row[-1]]
            hl = quad_height(last)
            h = min(hq, hl)
            right_y = float((last[1, 1] + last[2, 1]) / 2)
            if x0 >= float(last[:, 0].max()) - overlap * h and abs(left_y - right_y) <= tolerance * h:
                dist = abs(left_y - right_y)
                if best is None or dist < best[0]:
                    best = (dist, row)
        if best is None:
            rows.append([i])
        else:
            best[1].append(i)
    rows.sort(key=lambda r: float(quads[r[0]][:, 1].mean()))
    return rows


def merge_rows(boxes: list[BBox], tolerance: float = 0.5) -> list[list[int]]:
    """Group boxes into rows by vertical CENTRE (the old repo's rule); returns indices, left to right.

    A box joins the current row when its centre is within `tolerance` x min(row height, box height) of the
    row's mean centre. Used for short rows such as MCQ answers ("6.  B"): the number and the letter are
    separate detections, often of very different heights, and `group_segments` (facing edges, made for long
    slanted lines) can leave them apart. Whole-row crops are then recognised in one piece, as in the old repo
    (old run #3: 92.5% of MCQ letters read with this reader alone).
    """
    rows: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda k: (boxes[k].y0 + boxes[k].y1) / 2):
        b = boxes[i]
        cy, bh = (b.y0 + b.y1) / 2, max(1, b.y1 - b.y0)
        if rows:
            row = rows[-1]
            row_cy = sum((boxes[r].y0 + boxes[r].y1) / 2 for r in row) / len(row)
            row_h = sum(max(1, boxes[r].y1 - boxes[r].y0) for r in row) / len(row)
            if abs(cy - row_cy) <= tolerance * min(row_h, bh):
                row.append(i)
                continue
        rows.append([i])
    for row in rows:
        row.sort(key=lambda k: boxes[k].x0)
    return rows
