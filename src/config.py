"""Configuration loading and logging setup.

`config.yaml` is the single source of truth. A few environment variables override it so the
same code runs on a laptop (MOCK_MODELS=1) and on a CPU server / Kaggle without edits:
MOCK_MODELS, GRADER_PROFILE, DATA_PDF_DIR, CACHE_DIR, MODELS_DIR, LLM_BACKEND, LLAMA_SERVER_URL, LLAMA_SERVER_BIN, LOG_LEVEL.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    pdf_dir: Path = Path("data")
    samples_dir: Path = Path("data/samples")
    labels_dir: Path = Path("data/labels")
    chapter_dir: Path = Path("data/chapter")
    cache_dir: Path = Path("cache")
    models_dir: Path = Path("models")
    results_dir: Path = Path("results")
    prompts_dir: Path = Path("prompts")


class DatasetConfig(BaseModel):
    questions_file: str = "Question.txt"
    answer_key_file: str = "answerkey.txt"
    rubric_file: str = "rubric_notes.yaml"
    key_json: str = "answer_key.json"
    teacher_marks_file: str = "teacher_marks.csv"
    mcq_count: int = 20
    mcq_marks: float = 1.0
    short_marks: float = 2.0


class PdfConfig(BaseModel):
    max_side: int = 2339


class PreprocessConfig(BaseModel):
    deskew: bool = True
    denoise: bool = True
    contrast: bool = True
    blank_page_ink_ratio: float = 0.0015
    perspective: bool = True
    shadow_removal: bool = True
    shadow_threshold: float = 0.25
    rotation: bool = True


# ------------------------------------------------------------------ integrity
class ExifCheck(BaseModel):
    enabled: bool = True
    weight: float = 0.1             # photo editor / missing camera EXIF (informational)
    generator_weight: float = 0.6   # metadata names an AI image generator


class DuplicateCheck(BaseModel):
    enabled: bool = True
    hash: Literal["phash", "dhash", "whash"] = "phash"   # pre-filter only (cheap, store-wide)
    hash_size: int = 8
    prefilter_distance: int = 24
    orb_features: int = 1000
    orb_side: int = 1000
    min_features: int = 200
    min_inliers: int = 60
    weight: float = 0.6


class AiDetectorCheck(BaseModel):
    backend: Literal["tamarillo", "umm-maybe", "none"] = "tamarillo"
    models: dict[str, str] = Field(default_factory=lambda: {
        "tamarillo": "Tamarillo/ai-image-forensics-guard-tiny",
        "umm-maybe": "umm-maybe/AI-image-detector",
    })
    # Pinned Hugging Face revision per backend: a new upstream revision changed the scores (Student_2: 0.48 -> 0.92).
    revisions: dict[str, str] = Field(default_factory=lambda: {
        "tamarillo": "9f10e7139ec3d3a1a408ca1fd66b9a24e9600f9c",
    })
    threshold: float = 0.8
    max_side: int = 512
    weight: float = 0.6


class OcrConsistencyCheck(BaseModel):
    enabled: bool = True
    min_mean_confidence: float = 0.55
    min_answered_ratio: float = 0.2
    weight: float = 0.3


class IntegrityConfig(BaseModel):
    enabled: bool = True
    auto_reject: Literal[False] = False  # integrity only ever flags; rejecting is a human decision
    review_score: float = 0.5
    exif: ExifCheck = Field(default_factory=ExifCheck)
    duplicates: DuplicateCheck = Field(default_factory=DuplicateCheck)
    ai_detector: AiDetectorCheck = Field(default_factory=AiDetectorCheck)
    ocr_consistency: OcrConsistencyCheck = Field(default_factory=OcrConsistencyCheck)


# ------------------------------------------------------------ transcription
class OcrConfig(BaseModel):
    backend: Literal["paddle", "none"] = "paddle"
    lang: str = "en"
    det_model: str | None = "PP-OCRv5_mobile_det"
    rec_model: str | None = None
    orientation_classifier: bool = True
    whiten_above: int | None = 215
    max_side: int = 2000
    low_confidence: float = 0.80
    enable_mkldnn: bool | None = None
    row_reading: bool = True          # also read short rows (MCQ answers) as one crop each
    row_max_width: float = 0.45       # a "short row" is at most this share of the page width


class TrocrConfig(BaseModel):
    enabled: bool = True
    model_id: str = "microsoft/trocr-base-handwritten"
    num_beams: int = 1
    max_new_tokens: int = 64
    batch_size: int = 8
    accept_margin: float = 0.0
    still_unreadable: float = 0.50
    max_lines_per_page: int | None = 12   # lowest-confidence lines first; null = no cap


class VlmConfig(BaseModel):
    enabled: bool = False
    repo_id: str = "unsloth/Qwen3.5-2B-GGUF"
    filename: str = "*Q4_K_M.gguf"
    mmproj: str = "mmproj-F16.gguf"
    max_crop_pixels: int = 400_000
    n_threads: int | None = None
    max_new_tokens: int = 96


# ------------------------------------------------------------ model runtime
class ServerConfig(BaseModel):
    release: str = "b12952"
    binary: str | None = None
    url: str | None = None
    host: str = "127.0.0.1"
    port: int = 0
    parallel: int = 1
    cache_prompt: bool = True
    startup_timeout: float = 300
    request_timeout: float = 900
    extra_args: list[str] = Field(default_factory=list)


class LlmConfig(BaseModel):
    backend: Literal["server", "llama_cpp"] = "server"
    auto_download: bool = True
    server: ServerConfig = Field(default_factory=ServerConfig)


# ------------------------------------------------------------------ context
class ContextConfig(BaseModel):
    bm25_top_k: int = 3
    chunk_words: int = 120
    chunk_overlap: int = 30
    min_bm25_score: float = 0.5
    min_relative_score: float = 0.5
    summarise: bool = False
    summary_max_words: int = 80


# ------------------------------------------------------------------ grading
class GraderProfile(BaseModel):
    backend: Literal["llama_cpp", "mock"] = "llama_cpp"
    repo_id: str = ""
    filename: str = "*Q4_K_M.gguf"
    card: str = ""
    license: str = ""
    disable_thinking: bool = False


class GraderConfig(BaseModel):
    profile: str = "qwen3-4b-instruct"
    escalate_profile: str | None = None
    escalate_below: float = 0.6
    temperature: float = 0.0
    seed: int = 42
    n_ctx: int = 8192
    n_threads: int | None = None
    batch_size: int = 16
    tokens_per_item: int = 90
    max_retries: int = 1
    mistake_max_words: int = 12
    teacher_comment_max_words: int = 25
    profiles: dict[str, GraderProfile] = Field(default_factory=dict)

    def get_profile(self, name: str, mock: bool = False) -> GraderProfile:
        """Profile by name; MOCK mode always returns the mock backend (keeping the name's metadata)."""
        if name not in self.profiles:
            raise ValueError(f"Grader profile '{name}' not in config.yaml. Available: {sorted(self.profiles)}")
        profile = self.profiles[name]
        return profile.model_copy(update={"backend": "mock"}) if mock else profile


class McqConfig(BaseModel):
    enabled: bool = True
    sources: list[str] = Field(default_factory=lambda: ["lines", "rows"])  # first source wins (priority)
    strategy: Literal["vote", "priority"] = "priority"


class CostConfig(BaseModel):
    sheets_per_month: int = 5000
    working_days_per_month: int = 30


class AppConfig(BaseModel):
    share: bool = False
    server_port: int = 7860
    default_max_marks: float = 5.0


class Settings(BaseModel):
    """Root settings object (validated contents of config.yaml + env overrides)."""

    mock_models: bool = False
    paths: PathsConfig = Field(default_factory=PathsConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    pdf: PdfConfig = Field(default_factory=PdfConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    integrity: IntegrityConfig = Field(default_factory=IntegrityConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    trocr: TrocrConfig = Field(default_factory=TrocrConfig)
    vlm: VlmConfig = Field(default_factory=VlmConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    grader: GraderConfig = Field(default_factory=GraderConfig)
    mcq: McqConfig = Field(default_factory=McqConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    app: AppConfig = Field(default_factory=AppConfig)

    def grader_profile(self, name: str | None = None) -> GraderProfile:
        """The active (or named) grader profile; mock backend in MOCK mode."""
        return self.grader.get_profile(name or self.grader.profile, mock=self.mock_models)

    def resolve(self, path: Path | str) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(path)
        return p if p.is_absolute() else ROOT_DIR / p


def _env_flag(name: str) -> bool | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load config.yaml, apply environment overrides and validate.

    Raises:
        FileNotFoundError: if the config file does not exist.
        ValueError: if the selected grader profile is unknown.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT_DIR / ".env", override=False)
    except ImportError:  # python-dotenv is optional
        pass

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(raw)

    if (mock := _env_flag("MOCK_MODELS")) is not None:
        settings.mock_models = mock
    if profile := os.getenv("GRADER_PROFILE", "").strip():
        settings.grader.profile = profile
    if pdf_dir := os.getenv("DATA_PDF_DIR", "").strip():
        settings.paths.pdf_dir = Path(pdf_dir)
    if cache_dir := os.getenv("CACHE_DIR", "").strip():
        settings.paths.cache_dir = Path(cache_dir)
    if models_dir := os.getenv("MODELS_DIR", "").strip():  # Kaggle: outside the repo, survives a re-clone
        settings.paths.models_dir = Path(models_dir)
    if backend := os.getenv("LLM_BACKEND", "").strip():
        settings.llm.backend = backend  # type: ignore[assignment] - validated below
        LlmConfig.model_validate(settings.llm.model_dump())
    if url := os.getenv("LLAMA_SERVER_URL", "").strip():
        settings.llm.server.url = url

    for name in filter(None, (settings.grader.profile, settings.grader.escalate_profile)):
        settings.grader.get_profile(name)  # fail fast on a typo
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings."""
    return load_settings()


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once (level from arg, LOG_LEVEL env, or INFO)."""
    lvl = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(level=lvl, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S", force=True)
    for noisy in ("httpx", "urllib3", "PIL", "matplotlib", "huggingface_hub", "ppocr", "paddlex"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
