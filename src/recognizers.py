"""Second and third readers for single text lines (Stage 1).

- TrOCR (`microsoft/trocr-base-handwritten`, MIT, 0.3B) re-reads lines PaddleOCR was unsure about. Its
  confidence is the geometric-mean token probability of the greedy decode, comparable in scale to
  PaddleOCR's `rec_score`; the reading with the higher confidence is kept.
- The optional VLM (Qwen3.5 GGUF via llama-server, off by default) reads lines that are still unreadable.

Both have MOCK counterparts that return the line's own OCR text with a higher confidence.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol

from PIL import Image
from pydantic import BaseModel

from src.config import Settings, TrocrConfig
from src.geometry import crop_line  # noqa: F401 - re-exported
from src.llm import LLM, generate_json, physical_cores, register_mock
from src.schemas import BBox, Line

log = logging.getLogger(__name__)


def fit_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    """Downscale so width*height <= max_pixels (keeps the aspect ratio)."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    s = (max_pixels / (w * h)) ** 0.5
    return image.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)


class LineRecognizer(Protocol):
    name: str

    def read(self, crops: list[Image.Image], lines: list[Line]) -> list[tuple[str, float]]: ...


# ------------------------------------------------------------------- TrOCR
class TrocrRecognizer:
    """TrOCR on CPU (transformers + torch), batched greedy decoding."""

    def __init__(self, cfg: TrocrConfig) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        torch.set_num_threads(physical_cores())
        self.cfg = cfg
        self.torch = torch
        self.processor = TrOCRProcessor.from_pretrained(cfg.model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(cfg.model_id).eval()
        self.pad_id = self.processor.tokenizer.pad_token_id
        self.name = f"trocr:{cfg.model_id}"
        log.info("Loaded %s on CPU (%d threads)", cfg.model_id, torch.get_num_threads())

    def read(self, crops: list[Image.Image], lines: list[Line]) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for i in range(0, len(crops), self.cfg.batch_size):
            batch = crops[i : i + self.cfg.batch_size]
            pixels = self.processor(images=batch, return_tensors="pt").pixel_values
            with self.torch.inference_mode():
                gen = self.model.generate(pixels, num_beams=self.cfg.num_beams, max_new_tokens=self.cfg.max_new_tokens,
                                          output_scores=True, return_dict_in_generate=True)
                logp = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            mask = gen.sequences[:, 1:] != self.pad_id
            for text, lp, m in zip(texts, logp, mask):
                vals = lp[m[: lp.shape[0]]]
                conf = math.exp(float(vals.mean())) if vals.numel() else 0.0
                out.append((text.strip(), min(max(conf, 0.0), 1.0)))
        return out


class MockTrocr:
    """MOCK: 're-reads' a line as its OCR text with +0.15 confidence (so it wins over the OCR reading)."""

    name = "mock-trocr"

    def read(self, crops: list[Image.Image], lines: list[Line]) -> list[tuple[str, float]]:
        return [(ln.ocr_text, round(min(1.0, ln.ocr_confidence + 0.15), 3)) for ln in lines]


def get_trocr(settings: Settings) -> LineRecognizer | None:
    if not settings.trocr.enabled:
        return None
    return MockTrocr() if settings.mock_models else TrocrRecognizer(settings.trocr)


# --------------------------------------------------------------------- VLM
class LineReading(BaseModel):
    """JSON the VLM returns for one line crop."""

    text: str = ""
    legible: bool = True


VLM_PROMPT_FILE = "read_line.txt"
VLM_CONFIDENCE = {True: 0.7, False: 0.3}  # the VLM gives no calibrated score; fixed values, flagged as estimates


@register_mock("read_line")
def _mock_read_line(meta: dict[str, Any]) -> dict[str, Any]:
    return {"text": meta.get("ocr_text", ""), "legible": True}


class VlmRecognizer:
    """Optional: a small VLM reads each still-unreadable line crop (one call per line, timed separately)."""

    def __init__(self, llm: LLM, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings
        self.name = f"vlm:{settings.vlm.repo_id}"
        path = settings.resolve(settings.paths.prompts_dir) / VLM_PROMPT_FILE
        self.prompt = path.read_text(encoding="utf-8") if path.exists() else "Transcribe the handwritten text."

    def read(self, crops: list[Image.Image], lines: list[Line]) -> list[tuple[str, float]]:
        out = []
        for crop, ln in zip(crops, lines):
            try:
                res = generate_json(self.llm, [{"role": "user", "content": self.prompt}], LineReading,
                                    images=[fit_pixels(crop, self.settings.vlm.max_crop_pixels)],
                                    max_tokens=self.settings.vlm.max_new_tokens, retries=0,
                                    meta={"task": "read_line", "ocr_text": ln.ocr_text})
                out.append((res.text.strip(), VLM_CONFIDENCE[res.legible] if res.text.strip() else 0.0))
            except Exception as exc:  # noqa: BLE001 - one unreadable line must not stop the page
                log.warning("VLM could not read a line: %s", exc)
                out.append(("", 0.0))
        return out


def get_vlm_recognizer(settings: Settings) -> VlmRecognizer | None:
    from src.llm import get_vlm

    llm = get_vlm(settings)
    return VlmRecognizer(llm, settings) if llm else None
