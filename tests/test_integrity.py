"""Integrity: flags only (never auto-reject), metadata, near-duplicates, AI-image detector, OCR consistency."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from pydantic import ValidationError

from src.config import IntegrityConfig, load_settings
from src.integrity import IntegrityFlag, PageStore, check_metadata, check_sheet, combine, page_features
from src.preprocess import PreparedPage
from src.schemas import BBox, Line, PageTranscription, SheetTranscription, StudentAnswer


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    return load_settings()


def handwriting(seed: int, size=(900, 1200)) -> Image.Image:
    """A page of random scribbles (different seeds -> different pages, rich in ORB keypoints)."""
    import cv2

    rng = np.random.default_rng(seed)
    arr = np.full((size[1], size[0]), 245, dtype=np.uint8)
    for _ in range(400):
        pts = rng.integers(0, [size[0], size[1]], size=(rng.integers(3, 7), 2)).astype(np.int32)
        pts = (pts[:1] + (pts - pts[:1]) // 12).reshape(-1, 1, 2)  # short strokes
        cv2.polylines(arr, [pts], False, int(rng.integers(0, 90)), int(rng.integers(1, 4)))
    return Image.fromarray(arr).convert("RGB")


def page(img: Image.Image, i: int = 0, blank: bool = False) -> PreparedPage:
    return PreparedPage(index=i, display=img, enhanced=img, angle=0.0, ink_ratio=0.05, is_blank=blank, raw=img)


class FakeDetector:
    name = "fake"

    def __init__(self, probs):
        self.probs = probs

    def predict(self, images):
        return self.probs[: len(images)]


def test_auto_reject_cannot_be_enabled():
    with pytest.raises(ValidationError):
        IntegrityConfig(auto_reject=True)


def test_clean_sheet_has_no_flags(settings):
    rep = check_sheet("Student_A", [page(handwriting(1), 0), page(handwriting(2), 1)], settings,
                      detector=FakeDetector([0.1, 0.2]), store=PageStore(None))
    assert not rep.flags and not rep.needs_review and rep.auto_rejected is False
    assert rep.status == "No integrity concerns" and rep.ai_probabilities == [0.1, 0.2]


def test_near_duplicate_within_sheet_and_across_students(settings):
    a = handwriting(7)
    noisy = Image.fromarray(np.clip(np.asarray(a).astype(int) + 6, 0, 255).astype(np.uint8))  # re-scan
    store = PageStore(None)
    rep = check_sheet("Student_A", [page(a, 0), page(noisy, 1), page(handwriting(8), 2, blank=True)], settings,
                      detector=FakeDetector([0.0] * 3), store=store)
    assert rep.needs_review and [f.check for f in rep.flags] == ["duplicate"] and "repeats page 1" in rep.flags[0].message

    other = check_sheet("Student_B", [page(noisy, 0)], settings, detector=FakeDetector([0.0]), store=store)
    assert other.needs_review and "matches Student_A" in other.flags[0].message
    again = check_sheet("Student_A", [page(a, 0)], settings, detector=FakeDetector([0.0]), store=store)
    assert not any("matches Student_A" in f.message for f in again.flags)  # re-upload of the same sheet
    fresh = check_sheet("Student_C", [page(handwriting(9), 0)], settings, detector=FakeDetector([0.0]), store=store)
    assert not fresh.flags


def test_page_store_round_trip(tmp_path, settings):
    from src.integrity import match_inliers

    feats = page_features(handwriting(3), settings.integrity.duplicates)
    store = PageStore(tmp_path / "exam")
    store.add("Student_A", 0, feats)
    store.save()
    loaded = PageStore(tmp_path / "exam")
    [i] = loaded.candidates(feats.bits, 24, exclude_sheet="Student_B")
    assert loaded.entries[i]["sheet"] == "Student_A" and match_inliers(feats, loaded.features(i)) >= 60
    assert loaded.candidates(feats.bits, 24, exclude_sheet="Student_A") == []


def test_ai_detector_flags_only_above_threshold(settings):
    pages = [page(handwriting(1), 0), page(handwriting(2), 1)]
    rep = check_sheet("S", pages, settings, detector=FakeDetector([0.79, 0.93]), store=None)
    assert [f.page for f in rep.flags] == [2] and rep.needs_review and rep.auto_rejected is False
    assert "Needs human review" in rep.status


def test_metadata_flags(tmp_path):
    gen = tmp_path / "gen.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a handwritten exam page, Steps: 30, Sampler: Euler")
    handwriting(1).save(gen, pnginfo=info)
    edited = tmp_path / "edited.jpg"
    exif = Image.Exif()
    exif[271], exif[272], exif[305] = "Phone", "X1", "Adobe Photoshop 25.0"
    handwriting(2).save(edited, exif=exif)
    plain = tmp_path / "scan.jpg"
    handwriting(3).save(plain)
    flags = check_metadata([gen, edited, plain])
    assert [(f.severity, f.check) for f in flags] == [("review", "metadata"), ("info", "metadata"),
                                                      ("info", "metadata")]
    assert "generator" in flags[0].message and "Photoshop" in flags[1].message and "no camera EXIF" in flags[2].message


def test_metadata_alone_info_is_not_review(settings):
    score, _ = combine([IntegrityFlag(check="metadata", severity="info", message="x", score=0.5)], settings)
    assert score < settings.integrity.review_score
    score, _ = combine([IntegrityFlag(check="metadata", severity="review", message="x")], settings)
    assert score >= settings.integrity.review_score
    # two weaker signals together can reach review (noisy-OR)
    score, per = combine([IntegrityFlag(check="ocr_consistency", severity="review", message="x"),
                          IntegrityFlag(check="metadata", severity="info", message="y", score=0.5)], settings)
    assert per == {"ocr_consistency": 0.3, "metadata": 0.05} and score < 0.5


def _tx(confs: list[float], answered: int) -> SheetTranscription:
    lines = [Line(text="some words here", bbox=BBox(x0=0, y0=i * 20, x1=100, y1=i * 20 + 15), confidence=c)
             for i, c in enumerate(confs)]
    answers = {n: StudentAnswer(question_no=n, text="answer", confidence=0.9, min_confidence=0.9)
               for n in range(1, answered + 1)}
    return SheetTranscription(sheet_name="S", pages=[PageTranscription(page=0, image_hash="h", width=100, height=100,
                                                                       lines=lines)], answers=answers)


def test_ocr_consistency(settings):
    pages = [page(handwriting(1))]
    ok = check_sheet("S", pages, settings, tx=_tx([0.9, 0.85], 10), expected_questions=12,
                     detector=FakeDetector([0.0]))
    assert not ok.flags
    low = check_sheet("S", pages, settings, tx=_tx([0.3, 0.4], 10), expected_questions=12,
                      detector=FakeDetector([0.0]))
    assert [f.check for f in low.flags] == ["ocr_consistency"] and "mean OCR confidence" in low.flags[0].message
    few = check_sheet("S", pages, settings, tx=_tx([0.9], 1), expected_questions=35, detector=FakeDetector([0.0]))
    assert "1 of 35" in few.flags[0].message and not few.needs_review  # weak signal alone: shown, not review
