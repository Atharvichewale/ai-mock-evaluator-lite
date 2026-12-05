"""Integrity checks: flags for a human, never an automatic rejection.

Four checks, each producing flags (`info` = shown only, `review` = contributes to "needs human review"):

1. **Metadata** (EXIF for images, document info for PDFs): an AI image generator named in the metadata is a
   strong signal; a photo editor is informational; missing EXIF is normal for scans and PDFs.
2. **Near-duplicate pages** (ORB keypoints + RANSAC, pHash pre-filter): the same page twice within a sheet, or
   a page that matches another student's page of the same exam seen earlier (per-exam store: JSON + .npz files).
3. **AI-generated image** detector on CPU: `Tamarillo/ai-image-forensics-guard-tiny` (Apache-2.0, DINOv2-S,
   temperature-calibrated with the repo's `calibration.json`); `umm-maybe/AI-image-detector` optional.
4. **OCR consistency**: very low mean line confidence (not handwriting / unreadable) or almost no expected
   question found (wrong document?).

The combined score is a noisy-OR of `weight x strength` per check; at or above `integrity.review_score` the
sheet is marked "needs human review". `auto_reject` is fixed to False in the config schema.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from src.config import AiDetectorCheck, DuplicateCheck, Settings, get_settings, setup_logging
from src.preprocess import IMAGE_EXTS, PreparedPage
from src.schemas import SheetTranscription

log = logging.getLogger(__name__)

CheckName = Literal["metadata", "duplicate", "ai_image", "ocr_consistency"]

GENERATOR_RE = re.compile(r"midjourney|dall[\s\-·]?e|stable[\s\-]?diffusion|sdxl|firefly|imagen|comfyui|"
                          r"automatic1111|novelai|leonardo\.?ai|ideogram|flux|\bai[\s\-]generated\b|gpt-?image",
                          re.IGNORECASE)
EDITOR_RE = re.compile(r"photoshop|gimp|lightroom|canva|snapseed|picsart|pixlr|affinity photo|paint\.net|"
                       r"facetune|photopea", re.IGNORECASE)
EXIF_TAGS = {271: "Make", 272: "Model", 305: "Software", 306: "DateTime", 315: "Artist", 37510: "UserComment",
             270: "ImageDescription"}


# ------------------------------------------------------------------ results
class IntegrityFlag(BaseModel):
    check: CheckName
    severity: Literal["info", "review"]
    message: str
    page: int | None = None
    score: float = 1.0  # strength in [0, 1]


class IntegrityReport(BaseModel):
    sheet_name: str
    score: float
    needs_review: bool
    auto_rejected: Literal[False] = False  # integrity only flags; rejecting is a human decision
    status: str
    flags: list[IntegrityFlag] = Field(default_factory=list)
    check_scores: dict[str, float] = Field(default_factory=dict)
    ai_probabilities: list[float] = Field(default_factory=list)  # P(AI-generated) per non-blank page
    seconds: dict[str, float] = Field(default_factory=dict)


# ------------------------------------------------------------------ 1. metadata
def file_metadata(path: Path) -> dict[str, str]:
    """EXIF fields of an image, or the document info of a PDF ({} if none)."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            import pymupdf

            with pymupdf.open(path) as doc:
                return {k: str(v) for k, v in (doc.metadata or {}).items() if v and k != "format"}
        if suffix in IMAGE_EXTS:
            with Image.open(path) as im:
                exif = im.getexif()
                meta = {name: str(exif.get(tag)) for tag, name in EXIF_TAGS.items() if exif.get(tag)}
                if (text := im.info.get("parameters") or im.info.get("prompt")) is not None:  # SD/ComfyUI PNG text
                    meta["png_text"] = str(text)[:200]
                return meta
    except Exception as exc:  # noqa: BLE001 - unreadable metadata is not a finding
        log.debug("No metadata for %s: %s", path, exc)
    return {}


def check_metadata(paths: list[Path]) -> list[IntegrityFlag]:
    flags = []
    for path in paths:
        meta = file_metadata(path)
        blob = " ".join(f"{k}={v}" for k, v in meta.items())
        if meta.get("png_text") or (m := GENERATOR_RE.search(blob)):
            what = "generation parameters in the PNG" if meta.get("png_text") else f"'{m.group(0)}'"  # type: ignore[union-attr]
            flags.append(IntegrityFlag(check="metadata", severity="review",
                                       message=f"{path.name}: metadata names an AI image generator ({what})"))
        elif m := EDITOR_RE.search(blob):
            flags.append(IntegrityFlag(check="metadata", severity="info", score=0.5,
                                       message=f"{path.name}: edited with '{m.group(0)}' (metadata)"))
        elif path.suffix.lower() in IMAGE_EXTS and not any(k in meta for k in ("Make", "Model")):
            flags.append(IntegrityFlag(check="metadata", severity="info", score=0.3,
                                       message=f"{path.name}: no camera EXIF (normal for scans and screenshots)"))
    return flags


# ------------------------------------------------------------------ 2. duplicates
# Measured on the dataset (12 sheets, 44 pages): no whole-page hash (pHash/dHash/wHash/aHash, 64 or 256 bits)
# separates a re-captured page from a different student's page - the sheets share one printed template. Local
# features do: ORB keypoints + RANSAC homography inliers (re-capture median 200, different students max 49).
# A 64-bit pHash only pre-filters candidates from the store (keeps every re-capture, ~21 % of other pairs).
class PageFeatures:
    """What is kept of a page for near-duplicate search: a 64-bit pHash and ORB keypoints/descriptors."""

    def __init__(self, bits: np.ndarray, points: np.ndarray, desc: np.ndarray | None) -> None:
        self.bits, self.points, self.desc = bits, points, desc

    @property
    def n(self) -> int:
        return 0 if self.desc is None else len(self.desc)


def page_hash(image: Image.Image, kind: str = "phash", size: int = 8) -> np.ndarray:
    import imagehash

    fn = {"phash": imagehash.phash, "dhash": imagehash.dhash, "whash": imagehash.whash}[kind]
    return np.asarray(fn(image.convert("L"), hash_size=size).hash, dtype=bool).ravel()


def page_features(image: Image.Image, cfg: DuplicateCheck) -> PageFeatures:
    import cv2

    gray = np.asarray(image.convert("L"))
    scale = cfg.orb_side / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kps, desc = cv2.ORB_create(nfeatures=cfg.orb_features).detectAndCompute(gray, None)
    points = np.float32([k.pt for k in kps]).reshape(-1, 2)
    return PageFeatures(page_hash(image, cfg.hash, cfg.hash_size), points, desc)


def match_inliers(a: PageFeatures, b: PageFeatures) -> int:
    """Keypoint matches consistent with one homography (same page, any crop/rotation/scale/JPEG)."""
    import cv2

    if a.n < 8 or b.n < 8:
        return 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.desc, b.desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return 0
    _, mask = cv2.findHomography(a.points[[m.queryIdx for m in good]], b.points[[m.trainIdx for m in good]],
                                 cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


def _hex(bits: np.ndarray) -> str:
    return np.packbits(bits).tobytes().hex()


def _bits(hexstr: str, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes.fromhex(hexstr), dtype=np.uint8))[:n].astype(bool)


class PageStore:
    """Pages of sheets seen before (per exam): index.json (sheet, page, pHash) + one .npz of ORB features per page.

    `directory=None` keeps everything in memory (benchmarks, tests). No database: ~40 KB per page.
    """

    def __init__(self, directory: Path | None, n_bits: int = 64) -> None:
        self.dir, self.n_bits = directory, n_bits
        self.entries: list[dict[str, Any]] = []
        self._mem: dict[int, PageFeatures] = {}
        self._lock = threading.Lock()
        if directory and (directory / "index.json").exists():
            self.entries = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        self._bits = np.array([_bits(e["hash"], n_bits) for e in self.entries], dtype=bool).reshape(-1, n_bits)

    def features(self, i: int) -> PageFeatures:
        if i in self._mem:
            return self._mem[i]
        e = self.entries[i]
        with np.load(self.dir / e["file"]) as z:  # type: ignore[operator]
            desc = z["desc"] if z["desc"].size else None
            feats = PageFeatures(_bits(e["hash"], self.n_bits), z["points"], desc)
        return feats

    def candidates(self, bits: np.ndarray, max_distance: int, exclude_sheet: str) -> list[int]:
        if not self.entries:
            return []
        dist = (self._bits != bits).sum(axis=1)
        return [int(i) for i in np.argsort(dist) if dist[i] <= max_distance
                and self.entries[i]["sheet"] != exclude_sheet]

    def add(self, sheet: str, page: int, feats: PageFeatures) -> None:
        with self._lock:
            if any(e["sheet"] == sheet and e["page"] == page for e in self.entries):
                return
            entry: dict[str, Any] = {"sheet": sheet, "page": page, "hash": _hex(feats.bits)}
            i = len(self.entries)
            if self.dir is None:
                self._mem[i] = feats
            else:
                self.dir.mkdir(parents=True, exist_ok=True)
                entry["file"] = f"{i:07d}.npz"
                np.savez_compressed(self.dir / entry["file"], points=feats.points,
                                    desc=feats.desc if feats.desc is not None else np.zeros((0, 32), np.uint8))
            self.entries.append(entry)
            self._bits = np.vstack([self._bits, feats.bits[None, :]])

    def save(self) -> None:
        if self.dir is None:
            return
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / "index.json.tmp"
            tmp.write_text(json.dumps(self.entries), encoding="utf-8")
            tmp.replace(self.dir / "index.json")


def page_store(settings: Settings, exam: str = "default") -> PageStore:
    """The persistent store for one exam (duplicates matter between students of the same exam)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", exam or "default")[:80]
    d = settings.integrity.duplicates
    return PageStore(settings.resolve(settings.paths.cache_dir) / "integrity" / safe, d.hash_size ** 2)


def check_duplicates(sheet: str, pages: list[PreparedPage], settings: Settings,
                     store: PageStore | None) -> tuple[list[IntegrityFlag], list[tuple[int, PageFeatures]]]:
    d = settings.integrity.duplicates
    feats = [(p.index, page_features(p.display, d)) for p in pages if not p.is_blank]
    feats = [(i, f) for i, f in feats if f.n >= d.min_features]  # too little ink to compare
    flags = []
    for k, (pa, fa) in enumerate(feats):  # within the sheet
        for pb, fb in feats[k + 1:]:
            if (inl := match_inliers(fa, fb)) >= d.min_inliers:
                flags.append(IntegrityFlag(check="duplicate", severity="review", page=pb + 1,
                                           message=f"page {pb + 1} repeats page {pa + 1} ({inl} matching points)"))
    if store is not None:  # against other students' sheets of the same exam
        for page, f in feats:
            best = (0, None)
            for i in store.candidates(f.bits, d.prefilter_distance, exclude_sheet=sheet):
                inl = match_inliers(f, store.features(i))
                if inl > best[0]:
                    best = (inl, store.entries[i])
            if best[1] is not None and best[0] >= d.min_inliers:
                e = best[1]
                flags.append(IntegrityFlag(check="duplicate", severity="review", page=page + 1,
                                           message=f"page {page + 1} matches {e['sheet']} page {e['page'] + 1} "
                                                   f"({best[0]} matching points)"))
    return flags, feats


# ------------------------------------------------------------------ 3. AI-image detector
class ImageDetector(Protocol):
    name: str

    def predict(self, images: list[Image.Image]) -> list[float]: ...


class HfImageDetector:
    """Hugging Face image classifier on CPU -> P(AI-generated) per image (temperature-calibrated if available)."""

    def __init__(self, cfg: AiDetectorCheck) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        repo = cfg.models[cfg.backend]
        rev = cfg.revisions.get(cfg.backend)  # None = latest (unpinned)
        self.name, self.cfg, self.torch = repo, cfg, torch
        self.processor = AutoImageProcessor.from_pretrained(repo, revision=rev)
        self.model = AutoModelForImageClassification.from_pretrained(repo, revision=rev).eval()
        labels = {i: str(lbl).lower() for i, lbl in self.model.config.id2label.items()}
        fake = [i for i, lbl in labels.items() if any(w in lbl for w in ("artificial", "fake", "ai", "generated"))]
        if len(fake) != 1:
            raise ValueError(f"{repo}: cannot tell which label means AI-generated: {labels}")
        self.fake_index = fake[0]
        self.temperature = self._temperature(repo, rev)
        log.info("Loaded AI-image detector %s (label %r, T=%.3f)", repo, labels[self.fake_index], self.temperature)

    @staticmethod
    def _temperature(repo: str, revision: str | None = None) -> float:
        try:
            from huggingface_hub import hf_hub_download

            return float(json.loads(Path(hf_hub_download(repo, "calibration.json", revision=revision)).read_text())["temperature"])
        except Exception:  # noqa: BLE001 - repos without calibration use raw softmax
            return 1.0

    def predict(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        small = []
        for im in images:
            im = im.convert("RGB")
            if max(im.size) > self.cfg.max_side:
                im = im.copy()
                im.thumbnail((self.cfg.max_side, self.cfg.max_side), Image.Resampling.LANCZOS)
            small.append(im)
        inputs = self.processor(images=small, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits / self.temperature
        return [round(float(p), 4) for p in self.torch.softmax(logits, dim=-1)[:, self.fake_index]]


class MockDetector:
    name = "mock-detector"

    def predict(self, images: list[Image.Image]) -> list[float]:
        return [0.02 for _ in images]


_DETECTORS: dict[str, ImageDetector] = {}


def get_detector(settings: Settings) -> ImageDetector | None:
    cfg = settings.integrity.ai_detector
    if cfg.backend == "none":
        return None
    key = "mock" if settings.mock_models else cfg.backend
    if key not in _DETECTORS:
        _DETECTORS[key] = MockDetector() if settings.mock_models else HfImageDetector(cfg)
    return _DETECTORS[key]


def check_ai_image(pages: list[PreparedPage], settings: Settings,
                   detector: ImageDetector | None) -> tuple[list[IntegrityFlag], list[float]]:
    if detector is None:
        return [], []
    live = [p for p in pages if not p.is_blank]
    probs = detector.predict([p.raw if p.raw is not None else p.display for p in live])
    thr = settings.integrity.ai_detector.threshold
    flags = [IntegrityFlag(check="ai_image", severity="review", page=p.index + 1, score=1.0,
                           message=f"page {p.index + 1} looks AI-generated (P={prob:.2f} >= {thr:g}, {detector.name})")
             for p, prob in zip(live, probs) if prob >= thr]
    return flags, probs


# ------------------------------------------------------------------ 4. OCR consistency
def check_ocr_consistency(tx: SheetTranscription | None, expected: int, settings: Settings) -> list[IntegrityFlag]:
    cfg = settings.integrity.ocr_consistency
    if tx is None or not cfg.enabled:
        return []
    lines = [ln for p in tx.pages if not p.blank for ln in p.lines if ln.text.strip()]
    flags = []
    if not lines:
        return [IntegrityFlag(check="ocr_consistency", severity="review", message="no handwriting was read on any page")]
    weights = [max(1, len(ln.text)) for ln in lines]
    mean = sum(w * ln.confidence for w, ln in zip(weights, lines)) / sum(weights)
    if mean < cfg.min_mean_confidence:
        flags.append(IntegrityFlag(check="ocr_consistency", severity="review",
                                   message=f"mean OCR confidence {mean:.2f} < {cfg.min_mean_confidence:g} "
                                           "(unreadable, or not handwriting)"))
    if expected:
        found = sum(1 for a in tx.answers.values() if a.attempted)
        if found / expected < cfg.min_answered_ratio:
            flags.append(IntegrityFlag(check="ocr_consistency", severity="review",
                                       message=f"only {found} of {expected} expected answers found (wrong document?)"))
    return flags


# ------------------------------------------------------------------ combine
def combine(flags: list[IntegrityFlag], settings: Settings) -> tuple[float, dict[str, float]]:
    cfg = settings.integrity
    weights = {"metadata": cfg.exif.weight, "duplicate": cfg.duplicates.weight,
               "ai_image": cfg.ai_detector.weight, "ocr_consistency": cfg.ocr_consistency.weight}
    per_check: dict[str, float] = {}
    for f in flags:
        w = cfg.exif.generator_weight if (f.check == "metadata" and f.severity == "review") else weights[f.check]
        per_check[f.check] = max(per_check.get(f.check, 0.0), w * f.score)
    keep = 1.0
    for s in per_check.values():
        keep *= 1.0 - s
    return round(1.0 - keep, 3), {k: round(v, 3) for k, v in per_check.items()}


def check_sheet(sheet_name: str, pages: list[PreparedPage], settings: Settings | None = None, *,
                paths: list[Path] | None = None, tx: SheetTranscription | None = None, expected_questions: int = 0,
                store: PageStore | None = None, detector: ImageDetector | None = None,
                register: bool = True) -> IntegrityReport:
    """Run every enabled check on one sheet. Registers its page hashes in `store` afterwards."""
    settings = settings or get_settings()
    cfg = settings.integrity
    flags: list[IntegrityFlag] = []
    seconds: dict[str, float] = {}
    probs: list[float] = []
    feats: list[tuple[int, PageFeatures]] = []
    if cfg.enabled:
        t = time.perf_counter()
        if cfg.exif.enabled and paths:
            flags += check_metadata(paths)
        seconds["metadata"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        if cfg.duplicates.enabled:
            dup, feats = check_duplicates(sheet_name, pages, settings, store)
            flags += dup
        seconds["duplicate"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        ai, probs = check_ai_image(pages, settings, detector if detector is not None else get_detector(settings))
        flags += ai
        seconds["ai_image"] = round(time.perf_counter() - t, 3)
        flags += check_ocr_consistency(tx, expected_questions, settings)
    score, per_check = combine(flags, settings)
    needs_review = score >= cfg.review_score
    if store is not None and register:
        for page, f in feats:
            store.add(sheet_name, page, f)
    status = ("Needs human review: " + "; ".join(f.message for f in flags if f.severity == "review")
              if needs_review else "No integrity concerns" if not flags else "Notes only (no review needed)")
    return IntegrityReport(sheet_name=sheet_name, score=score, needs_review=needs_review, status=status, flags=flags,
                           check_scores=per_check, ai_probabilities=probs, seconds=seconds)


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    from src.config import load_settings
    from src.ocr import get_orientation_fn
    from src.preprocess import prepare_sheet

    parser = argparse.ArgumentParser(description="Integrity flags for answer sheets (never rejects)")
    parser.add_argument("files", nargs="+", type=Path, help="One PDF/image per sheet")
    parser.add_argument("--fresh-store", action="store_true", help="Compare only within this run")
    args = parser.parse_args(argv)
    setup_logging()
    settings = load_settings()
    store = PageStore(None, settings.integrity.duplicates.hash_size ** 2) if args.fresh_store else page_store(settings)
    orient = get_orientation_fn(settings)
    for f in args.files:
        pages = prepare_sheet(f, settings.preprocess, settings.pdf.max_side, orient)
        rep = check_sheet(f"{f.parent.name}/{f.stem}", pages, settings, paths=[f], store=store)
        print(f"{f.name}: score {rep.score:.2f} | {rep.status} | P(AI) {rep.ai_probabilities}")
        for fl in rep.flags:
            print(f"   [{fl.severity}] {fl.check}: {fl.message}")
    store.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
