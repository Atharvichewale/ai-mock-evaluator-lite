"""Content-addressed JSON cache for Stage 1 (page readings) and chapter material.

A page is cached under the hash of its raw pixels, inside a folder named after a fingerprint of every
setting that changes the reading (preprocessing, OCR/TrOCR/VLM models and thresholds, MOCK mode). Re-running
the same page with the same settings costs nothing; changing a reading setting never serves a stale result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import TypeVar

from PIL import Image
from pydantic import BaseModel

from src.config import Settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def image_hash(image: Image.Image) -> str:
    """SHA-256 of an image's mode, size and pixels (independent of file name and format)."""
    h = hashlib.sha256()
    h.update(f"{image.mode}|{image.size[0]}x{image.size[1]}|".encode())
    h.update(image.tobytes())
    return h.hexdigest()


def file_hash(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reading_fingerprint(settings: Settings) -> str:
    """Short hash of every setting that affects a page reading."""
    parts = {
        "mock": settings.mock_models,
        "pdf": settings.pdf.model_dump(),
        "preprocess": settings.preprocess.model_dump(),
        "ocr": settings.ocr.model_dump(),
        "trocr": settings.trocr.model_dump(),
        "vlm": settings.vlm.model_dump() if settings.vlm.enabled else {"enabled": False},
        "version": 2,  # bump when the reading code changes in a way that alters results
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


class JsonCache:
    """Pydantic models stored as JSON files under <cache_dir>/<namespace>/<key>.json (atomic writes)."""

    def __init__(self, root: Path, namespace: str) -> None:
        self.dir = root / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str, model_cls: type[T]) -> T | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            return model_cls.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a corrupt entry is just a miss
            log.warning("Ignoring unreadable cache entry %s: %s", p, exc)
            return None

    def put(self, key: str, value: BaseModel) -> Path:
        p = self.path(key)
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value.model_dump_json())
        os.replace(tmp, p)
        return p


def page_cache(settings: Settings) -> JsonCache:
    return JsonCache(settings.resolve(settings.paths.cache_dir), f"pages/{reading_fingerprint(settings)}")
