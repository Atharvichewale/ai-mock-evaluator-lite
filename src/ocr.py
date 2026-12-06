"""Line OCR on CPU: PaddleOCR text-line detection + recognition, with per-line confidence.

Backends (all return `Line`s in the coordinates of the image they are given):
- `PaddleReader`: PaddleOCR 3.x modules (PP-OCRv5 mobile det/rec) called directly. The all-in-one
  `PaddleOCR` pipeline was ~15x slower on CPU in the old repo's tests (about 50 s vs 3 s per page).
- `MockReader`: MOCK mode. OpenCV line boxes (`CvLineDetector`) + text from hand-made fixtures, so the
  rest of the pipeline runs for real on a laptop without models.

Paddle import handling, CPU forcing and the orientation classifier are ported from the old repo
(errors E2, E3, E7 in its PROGRESS_TRACKER).
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import textwrap
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image

from src.config import Settings
from src.preprocess import INK_THRESHOLD
from src.geometry import as_quad, drop_specks, group_segments, merge_rows, quad_bbox, warp_quad
from src.schemas import BBox, Line

log = logging.getLogger(__name__)


class LineReader(Protocol):
    name: str

    def read(self, image: Image.Image, *, hint: dict[str, Any] | None = None) -> list[Line]: ...


def read_page(reader: LineReader, image: Image.Image, hint: dict[str, Any] | None = None
              ) -> tuple[list[Line], list[Line]]:
    """(lines, short rows) from any reader; readers without row reading return no rows."""
    if hasattr(reader, "read_page"):
        return reader.read_page(image, hint=hint)  # type: ignore[attr-defined]
    return reader.read(image, hint=hint), []


# --------------------------------------------------------------- OpenCV lines
class CvLineDetector:
    """Find handwritten text lines with a horizontal ink projection profile (boxes only, no text)."""

    name = "cv"

    def detect(self, image: Image.Image) -> list[BBox]:
        gray = np.array(image.convert("L"))
        h, w = gray.shape
        ink = (gray < INK_THRESHOLD).astype(np.uint8)
        # Remove ruled lines / margins (long straight strokes) so they don't merge text rows.
        vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(1, h // 10))))
        horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, w // 5), 1)))
        ink = ink & (1 - vert) & (1 - horiz)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop specks

        rows = ink.sum(axis=1) > max(4, int(0.003 * w))
        bands: list[list[int]] = []
        for y, on in enumerate(rows):
            if on:
                if bands and y - bands[-1][1] <= 3:
                    bands[-1][1] = y
                else:
                    bands.append([y, y])
        bands = [b for b in bands if b[1] - b[0] >= max(8, h // 200)]
        if not bands:
            return []
        median_h = float(np.median([b[1] - b[0] for b in bands]))
        bands = [b for b in bands if b[1] - b[0] >= 0.5 * median_h]
        split: list[tuple[int, int]] = []
        for y0, y1 in bands:  # split bands much taller than a typical line (touching descenders)
            n = max(1, round((y1 - y0) / (median_h * 1.15))) if (y1 - y0) > 1.8 * median_h else 1
            step = (y1 - y0) / n
            split += [(int(y0 + i * step), int(y0 + (i + 1) * step)) for i in range(n)]
        boxes: list[BBox] = []
        for y0, y1 in split:
            cols = np.where(ink[y0 : y1 + 1].sum(axis=0) > 0)[0]
            if cols.size:
                boxes.append(BBox(x0=int(cols[0]), y0=y0, x1=int(cols[-1]), y1=y1))
        return boxes


# ------------------------------------------------------------------ mock
def _stable_unit(*parts: Any) -> float:
    """Deterministic pseudo-random number in [0, 1) from the given parts."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class MockReader:
    """MOCK mode: text lines from fixtures placed on OpenCV line boxes, with deterministic confidences.

    `hint["answers"]` is a list of {"question_no", "answer", "question_text"?} for this page (from
    src/mock_data/sample_transcriptions.json or a `<file>.mock.json` sidecar). Each answer becomes
    "n. text" wrapped into lines of ~45 characters. About 1 line in 4 gets a confidence below the
    TrOCR threshold so the re-read path is exercised.
    """

    name = "mock-ocr"
    CHARS_PER_LINE = 45

    def __init__(self) -> None:
        self.detector = CvLineDetector()

    def read(self, image: Image.Image, *, hint: dict[str, Any] | None = None) -> list[Line]:
        hint = hint or {}
        texts: list[str] = []
        for a in hint.get("answers", []):
            body = " ".join(x for x in (a.get("question_text", ""), a.get("answer", "")) if x).strip()
            prefix = f"{a['question_no']}. " if a.get("question_no") else ""
            texts += textwrap.wrap(prefix + body, self.CHARS_PER_LINE) or [prefix.strip()]
        if not texts:
            return []
        boxes = self.detector.detect(image)
        w, h = image.size
        if len(boxes) < len(texts):  # not enough ink rows: evenly spaced synthetic lines
            step = h / (len(texts) + 1)
            boxes = [BBox(x0=int(0.06 * w), y0=int((i + 0.6) * step), x1=int(0.94 * w), y1=int((i + 1.2) * step))
                     for i in range(len(texts))]
        else:  # spread the text lines over the detected rows in order
            boxes = [boxes[round(i * len(boxes) / len(texts))] for i in range(len(texts))]
        lines = []
        for i, (text, box) in enumerate(zip(texts, boxes)):
            u = _stable_unit(hint.get("sheet", ""), hint.get("page", 0), i, text)
            conf = round(0.62 + 0.16 * u, 3) if u < 0.25 else round(0.82 + 0.17 * u, 3)
            lines.append(Line(text=text, bbox=box, confidence=conf, source="ocr", ocr_text=text, ocr_confidence=conf))
        return lines

    def read_page(self, image: Image.Image, *, hint: dict[str, Any] | None = None) -> tuple[list[Line], list[Line]]:
        lines = self.read(image, hint=hint)
        return lines, [ln.model_copy() for ln in lines if len(ln.text) <= 12]


# ------------------------------------------------------------ PaddleOCR import
class PaddleUnavailable(RuntimeError):
    """PaddleOCR could not be imported; the message carries the REAL underlying error."""


_PADDLE: dict[str, object] = {}


def _ensure_langchain_compat() -> None:
    """Make `import paddleocr` work when langchain >= 1.0 is installed (e.g. preinstalled on Kaggle).

    PaddleX imports `langchain.docstore.document.Document`, `langchain.text_splitter` and
    `langchain_community.vectorstores.FAISS` whenever *any* langchain is installed. They are only used by
    PaddleX's RAG retriever, which this project never calls, but langchain 1.x removed them, so the import
    fails ("No module named 'langchain.docstore'", old repo E7). For each missing name we register a module
    pointing to the class's new home or a placeholder. Nothing changes when the real modules exist.
    """
    import importlib
    import importlib.util
    import sys
    import types

    shims = [
        ("langchain", "langchain.docstore.document", "Document", ["langchain_core.documents"]),
        ("langchain", "langchain.text_splitter", "RecursiveCharacterTextSplitter", ["langchain_text_splitters"]),
        ("langchain_community", "langchain_community.vectorstores", "FAISS", []),
    ]
    for package, module_name, attr, providers in shims:
        if importlib.util.find_spec(package) is None:
            continue
        try:
            getattr(importlib.import_module(module_name), attr)
            continue
        except Exception:  # noqa: BLE001 - missing or broken: replace below
            pass
        obj = None
        for prov in providers:
            try:
                obj = getattr(importlib.import_module(prov), attr)
                break
            except Exception:  # noqa: BLE001
                continue
        if obj is None:
            obj = type(attr, (), {"__doc__": "Placeholder: unused by this project (PaddleX RAG retriever)."})
        parts = module_name.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name in sys.modules and i < len(parts):
                continue
            try:
                if i < len(parts):
                    importlib.import_module(name)
                    continue
            except Exception:  # noqa: BLE001
                pass
            mod = sys.modules.get(name) if i == len(parts) and name in sys.modules else None
            if mod is None:
                mod = types.ModuleType(name)
                mod.__path__ = []
                sys.modules[name] = mod
            if i > 1:
                setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        setattr(sys.modules[module_name], attr, obj)
        log.info("langchain compat shim: %s.%s", module_name, attr)


def paddleocr_module():  # noqa: ANN201 - returns the paddleocr module
    """Import PaddleOCR exactly once per process and cache the module (or the original error).

    PaddleX refuses to initialise twice ("PDX has already been initialized", old repo E3), so a failed
    import is never retried; the real exception is logged with its traceback (old repo E2).
    """
    if "module" in _PADDLE:
        return _PADDLE["module"]
    if "error" in _PADDLE:
        raise _PADDLE["error"]  # type: ignore[misc]
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # skip slow connectivity checks
    try:
        _ensure_langchain_compat()
        import paddleocr
    except Exception as exc:  # noqa: BLE001
        log.error("PaddleOCR import failed: %s: %s", type(exc).__name__, exc, exc_info=True)
        err = PaddleUnavailable(f"PaddleOCR import failed: {type(exc).__name__}: {exc}")
        _PADDLE["error"] = err
        raise err from exc
    try:
        import paddle

        paddle.set_device("cpu")
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not force PaddlePaddle to CPU: %s", exc)
    _PADDLE["module"] = paddleocr
    return paddleocr


def mkldnn_enabled(setting: bool | None) -> bool:
    """oneDNN on CPU. Paddle 3.3 crashes in the PIR executor with oneDNN on BOTH Windows (laptop, 2026-12-03)
    and Linux (Kaggle CPU, 2026-12-06): "ConvertPirAttribute2RuntimeAttribute not support
    [pir::ArrayAttribute<pir::DoubleAttribute>]" at the first detection. `null` (auto) therefore means OFF;
    set `ocr.enable_mkldnn: true` only after checking your Paddle build (the reader falls back on this error)."""
    return False if setting is None else setting


ONEDNN_ERROR = "ConvertPirAttribute2RuntimeAttribute"


def is_onednn_error(exc: BaseException) -> bool:
    return ONEDNN_ERROR in str(exc) or "onednn" in str(exc).lower()


class PaddleReader:
    """PaddleOCR 3.x on CPU: text detection -> merge boxes into lines -> batched line recognition."""

    name = "paddleocr"

    def __init__(self, lang: str = "en", det_model: str | None = "PP-OCRv5_mobile_det",
                 rec_model: str | None = None, whiten_above: int | None = None,
                 enable_mkldnn: bool | None = None, row_reading: bool = True, row_max_width: float = 0.45) -> None:
        paddleocr = paddleocr_module()
        self.rec_model = rec_model or ("en_PP-OCRv5_mobile_rec" if lang == "en" else "PP-OCRv5_mobile_rec")
        self.det_model = det_model or "PP-OCRv5_mobile_det"
        self.whiten_above = whiten_above
        self.row_reading, self.row_max_width = row_reading, row_max_width
        self._load(mkldnn_enabled(enable_mkldnn))
        self.name = f"paddleocr:{self.det_model}+{self.rec_model}"

    def _load(self, mkldnn: bool) -> None:
        paddleocr = paddleocr_module()
        self.mkldnn = mkldnn
        self.det = paddleocr.TextDetection(model_name=self.det_model, device="cpu", enable_mkldnn=mkldnn)
        self.rec = paddleocr.TextRecognition(model_name=self.rec_model, device="cpu", enable_mkldnn=mkldnn)
        log.info("Loaded PaddleOCR modules (det=%s, rec=%s, mkldnn=%s)", self.det_model, self.rec_model, mkldnn)

    def _predict(self, module: str, data: Any, batch_size: int) -> list[Any]:
        """Run det/rec; on the Paddle oneDNN crash, reload once without oneDNN and retry (never silently wrong)."""
        try:
            return list(getattr(self, module).predict(data, batch_size=batch_size))
        except Exception as exc:  # noqa: BLE001
            if not (self.mkldnn and is_onednn_error(exc)):
                raise
            log.warning("PaddleOCR oneDNN crash (%s) - reloading with enable_mkldnn=False", str(exc)[:120])
            self._load(False)
            return list(getattr(self, module).predict(data, batch_size=batch_size))

    def read(self, image: Image.Image, *, hint: dict[str, Any] | None = None) -> list[Line]:
        return self.read_page(image, hint=hint)[0]

    def read_page(self, image: Image.Image, *, hint: dict[str, Any] | None = None) -> tuple[list[Line], list[Line]]:
        """Segment-level lines (slanted handwriting) + whole-crop SHORT rows (MCQ answers such as "6.  B")."""
        img = np.array(image.convert("RGB"))
        if self.whiten_above is not None:  # push faint bleed-through to white (config ocr.whiten_above) ...
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            if float(np.median(gray)) > self.whiten_above:  # ... only on white paper (scans): on a grey phone
                gray[gray > self.whiten_above] = 255        # photo the cut lands in the paper texture and
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)  # breaks lines apart / loses whole lines
        quads: list[np.ndarray] = []
        for res in self._predict("det", img, 1):
            data = res if "dt_polys" in res else res.json.get("res", {})
            quads.extend(as_quad(poly) for poly in data.get("dt_polys", []))
        quads = drop_specks(quads)
        if not quads:
            return [], []
        h, w = img.shape[:2]
        boxes = [quad_bbox(q, w, h) for q in quads]
        # Short rows (centre-merged, axis-aligned): recognised as ONE crop, like the old repo. A lone "B" or
        # "6." crop is read badly by a line recogniser; "6.  B" in one crop is read well.
        row_idx = [r for r in merge_rows(boxes) if self.row_reading
                   and (BBox.union([boxes[i] for i in r]).x1 - BBox.union([boxes[i] for i in r]).x0) <= self.row_max_width * w]
        # recognise every segment on its own upright (perspective-warped) crop, then join segments into lines
        crops = [warp_quad(img, q) for q in quads]
        row_boxes = [BBox.union([boxes[i] for i in r]) for r in row_idx]
        pad = 4
        crops += [img[max(0, b.y0 - pad): b.y1 + pad + 1, max(0, b.x0 - pad): b.x1 + pad + 1] for b in row_boxes]
        seg: list[tuple[str, float]] = []
        for res in self._predict("rec", crops, 16):
            data = res if "rec_text" in res else res.json.get("res", {})
            seg.append((str(data.get("rec_text", "")).strip(), min(max(float(data.get("rec_score", 0.0)), 0.0), 1.0)))
        row_read, seg = seg[len(quads):], seg[: len(quads)]
        lines = []
        for row in group_segments(quads):
            parts = [seg[i] for i in row if seg[i][0]]
            if not parts:
                continue
            text = " ".join(t for t, _ in parts)
            weight = sum(len(t) for t, _ in parts)
            conf = sum(len(t) * c for t, c in parts) / weight if weight else 0.0
            bbox = BBox.union([boxes[i] for i in row])
            polys = [[[round(float(x)), round(float(y))] for x, y in quads[i]] for i in row]
            lines.append(Line(text=text, bbox=bbox, confidence=conf, source="ocr", ocr_text=text,
                              ocr_confidence=conf, polys=polys))
        rows = [Line(text=t, bbox=b, confidence=c, source="ocr", ocr_text=t, ocr_confidence=c)
                for b, (t, c) in zip(row_boxes, row_read) if t]
        return lines, rows


def get_line_reader(settings: Settings) -> LineReader | None:
    """MOCK mode -> MockReader; `ocr.backend: none` -> None; otherwise PaddleOCR (errors are raised:
    there is no silent fallback, because without OCR there is nothing to grade)."""
    if settings.mock_models:
        return MockReader()
    if settings.ocr.backend == "none":
        return None
    return PaddleReader(settings.ocr.lang, settings.ocr.det_model, settings.ocr.rec_model, settings.ocr.whiten_above,
                        settings.ocr.enable_mkldnn, settings.ocr.row_reading, settings.ocr.row_max_width)


# ------------------------------------------------------------- orientation
def get_orientation_fn(settings: Settings):  # noqa: ANN201 - returns OrientationFn | None
    """PaddleOCR page-orientation classifier (PP-LCNet doc_ori: 0/90/180/270) for real mode.

    Returns a function rgb -> clockwise degrees to rotate so the page is upright, or None (MOCK mode,
    disabled in config, or PaddleOCR missing).
    """
    if settings.mock_models or not settings.ocr.orientation_classifier or settings.ocr.backend == "none":
        return None
    try:
        clf = paddleocr_module().DocImgOrientationClassification(
            model_name="PP-LCNet_x1_0_doc_ori", device="cpu", enable_mkldnn=mkldnn_enabled(settings.ocr.enable_mkldnn))
    except Exception as exc:  # noqa: BLE001
        log.warning("Orientation classifier unavailable (%s: %s) - relying on EXIF orientation only",
                    type(exc).__name__, exc)
        return None

    def orientation(rgb: np.ndarray) -> int:
        try:
            first = next(iter(clf.predict(rgb, batch_size=1)))
            data = first if "label_names" in first else first.json.get("res", {})
            angle, score = int(str(data["label_names"][0])), float(data["scores"][0])
        except Exception as exc:  # noqa: BLE001
            log.warning("Orientation classification failed: %s", exc)
            return 0
        if score < 0.8:
            return 0
        # The label is how far the content is rotated CLOCKWISE (verified in the old repo with pages rotated
        # by known amounts), so rotating clockwise by (360 - label) makes it upright.
        return (360 - angle) % 360

    log.info("Loaded PaddleOCR page-orientation classifier")
    return orientation
