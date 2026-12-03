"""Download everything real (CPU) mode needs, before the first run.

- the prebuilt llama.cpp `llama-server` binary for this platform, from the GitHub release pinned in
  config.yaml (llm.server.release) -> models/llama.cpp/<tag>/
- GGUF files for grader profiles (Hugging Face) -> models/<repo>/
- optional: the VLM (GGUF + mmproj), TrOCR and PaddleOCR weights (warm their caches)

Usage:
    python scripts/download_models.py                       # server binary + default grader
    python scripts/download_models.py --server              # only the binary
    python scripts/download_models.py --profiles qwen3-1.7b qwen3-4b-instruct qwen3.5-2b qwen3.5-4b
    python scripts/download_models.py --all-graders --vlm --trocr --paddle
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import Settings, get_settings, setup_logging  # noqa: E402

log = logging.getLogger("download_models")
RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset}"


def server_asset(tag: str, system: str | None = None, machine: str | None = None) -> str:
    """Release asset name of the CPU build for this platform (naming checked on build b12952).

    Raises:
        SystemExit: for a platform without a prebuilt CPU binary.
    """
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    arch = "arm64" if machine in {"arm64", "aarch64"} else "x64" if machine in {"x86_64", "amd64"} else machine
    if system == "linux":
        return f"llama-{tag}-bin-ubuntu-{arch}.tar.gz"
    if system == "windows":
        return f"llama-{tag}-bin-win-cpu-{arch}.zip"
    if system == "darwin":
        return f"llama-{tag}-bin-macos-{arch}.tar.gz"
    raise SystemExit(f"No prebuilt llama.cpp CPU binary for {system}/{machine}; build llama-server from source "
                     "and set LLAMA_SERVER_BIN.")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
        log.info("  %.1f MB%s", done / 1e6, f" of {total / 1e6:.1f} MB" if total else "")
    tmp.replace(dest)
    return dest


def download_server(settings: Settings) -> Path:
    """Fetch + extract the pinned llama-server build; returns the binary path."""
    from src.llm import ModelUnavailable, find_server_binary

    try:
        found = find_server_binary(settings)
        log.info("llama-server already present: %s", found)
        return found
    except ModelUnavailable:
        pass
    tag = settings.llm.server.release
    asset = server_asset(tag)
    root = settings.resolve(settings.paths.models_dir) / "llama.cpp" / tag
    archive = _download(RELEASE_URL.format(tag=tag, asset=asset), root / asset)
    log.info("Extracting %s", archive.name)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():  # refuse paths that would escape the target folder
                if not (root / member).resolve().is_relative_to(root.resolve()):
                    raise SystemExit(f"Unsafe path in archive: {member}")
            z.extractall(root)
    else:
        with tarfile.open(archive) as t:
            t.extractall(root, filter="data")
    archive.unlink()
    binary = find_server_binary(settings)
    if os.name != "nt":
        for f in binary.parent.iterdir():
            if f.is_file() and (f.name.startswith("llama-") or f.suffix == ""):
                f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "LD_LIBRARY_PATH": f"{binary.parent}:{os.getenv('LD_LIBRARY_PATH', '')}"})
    log.info("llama-server ready: %s | %s", binary, (out.stdout or out.stderr).strip().splitlines()[-1:])
    return binary


def download_profile(settings: Settings, name: str) -> Path:
    from src.llm import resolve_model_file

    p = settings.grader.get_profile(name)
    path = resolve_model_file(settings, p.repo_id, p.filename, download=True)
    log.info("Grader %s: %s (%.2f GB) | %s | %s", name, path.name, path.stat().st_size / 1e9, p.license, p.card)
    return path


def download_vlm(settings: Settings) -> None:
    from src.llm import resolve_model_file

    for pattern in (settings.vlm.filename, settings.vlm.mmproj):
        path = resolve_model_file(settings, settings.vlm.repo_id, pattern, download=True)
        log.info("VLM: %s (%.2f GB)", path.name, path.stat().st_size / 1e9)


def warm_trocr(settings: Settings) -> None:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    TrOCRProcessor.from_pretrained(settings.trocr.model_id)
    VisionEncoderDecoderModel.from_pretrained(settings.trocr.model_id)
    log.info("TrOCR cached: %s", settings.trocr.model_id)


def warm_paddle(settings: Settings) -> None:
    from src.ocr import PaddleReader, get_orientation_fn

    PaddleReader(settings.ocr.lang, settings.ocr.det_model, settings.ocr.rec_model)
    get_orientation_fn(settings)
    log.info("PaddleOCR models cached")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", action="store_true", help="llama-server binary (pinned release)")
    parser.add_argument("--profiles", nargs="*", default=None, help="grader profiles from config.yaml")
    parser.add_argument("--all-graders", action="store_true")
    parser.add_argument("--vlm", action="store_true", help="optional VLM GGUF + mmproj")
    parser.add_argument("--trocr", action="store_true")
    parser.add_argument("--paddle", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    s = get_settings()
    s.mock_models = False

    nothing_chosen = not (args.server or args.profiles or args.all_graders or args.vlm or args.trocr or args.paddle)
    if args.server or nothing_chosen or (s.llm.backend == "server" and (args.profiles or args.all_graders)):
        download_server(s)
    profiles = list(s.grader.profiles) if args.all_graders else (args.profiles or [])
    if nothing_chosen:
        profiles = [s.grader.profile]
    for name in profiles:
        download_profile(s, name)
    if args.vlm:
        download_vlm(s)
    if args.trocr:
        warm_trocr(s)
    if args.paddle:
        warm_paddle(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
