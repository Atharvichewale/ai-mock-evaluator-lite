"""Model layer for GGUF models on CPU: grader LLMs (Stage 2) and the optional VLM line reader (Stage 1).

Backends (config.yaml -> llm.backend):
- `server` (default, Kaggle + production): the prebuilt llama.cpp `llama-server` binary from the GitHub
  releases (pinned build tag, see scripts/download_models.py), started once per model and called over its
  OpenAI-compatible HTTP API with JSON-schema constrained output. Works on any Python version (Kaggle is
  3.13) and supports vision models through `--mmproj`.
- `llama_cpp`: llama-cpp-python, in-process, when a wheel is available for the platform.
- `mock`: MOCK mode; deterministic answers from handlers registered per task (`register_mock`).

All backends: temperature 0, fixed seed, JSON schema from the Pydantic model; the reply is parsed leniently
(think blocks, code fences, truncation) and validated, with one retry on invalid output.
"""

from __future__ import annotations

import ast
import atexit
import base64
import fnmatch
import io
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from PIL import Image
from pydantic import BaseModel, ValidationError

from src.config import GraderProfile, Settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class InvalidModelOutput(RuntimeError):
    """The model's reply could not be parsed/validated after all retries."""


class ModelUnavailable(RuntimeError):
    """A model file or the llama-server binary is missing (message says how to get it)."""


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], *, schema: dict[str, Any] | None = None, max_tokens: int = 512,
             images: list[Image.Image] | None = None, meta: dict[str, Any] | None = None) -> str: ...


# ------------------------------------------------------------------ helpers
def physical_cores() -> int:
    try:
        import psutil

        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except ImportError:
        return os.cpu_count() or 1


def image_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def with_images(messages: list[dict[str, Any]], images: list[Image.Image] | None) -> list[dict[str, Any]]:
    """Attach images to the last user message as OpenAI-style content parts."""
    if not images:
        return messages
    out = [dict(m) for m in messages]
    last = out[-1]
    text = last["content"] if isinstance(last["content"], str) else ""
    last["content"] = [*({"type": "image_url", "image_url": {"url": image_data_url(im)}} for im in images),
                       {"type": "text", "text": text}]
    return out


def model_dir(settings: Settings, repo_id: str) -> Path:
    return settings.resolve(settings.paths.models_dir) / repo_id.replace("/", "__")


def resolve_model_file(settings: Settings, repo_id: str, pattern: str, *, download: bool | None = None) -> Path:
    """Local path of the GGUF file in `repo_id` matching `pattern` (e.g. "*Q4_K_M.gguf").

    Downloads it from Hugging Face when missing and `llm.auto_download` (or `download`) is true.

    Raises:
        ModelUnavailable: not found locally and not downloadable.
    """
    folder = model_dir(settings, repo_id)
    local = sorted(p for p in folder.glob("**/*") if p.is_file() and fnmatch.fnmatch(p.name, pattern)) \
        if folder.exists() else []
    if local:
        return min(local, key=lambda p: len(p.name))  # "Model-Q4_K_M.gguf" over "Model-UD-Q4_K_M.gguf"
    if not (settings.llm.auto_download if download is None else download):
        raise ModelUnavailable(f"No file matching '{pattern}' in {folder}. Run: python scripts/download_models.py")
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ModelUnavailable("huggingface_hub is needed to download models (pip install -r requirements.txt)") \
            from exc
    names = [f for f in HfApi().list_repo_files(repo_id) if fnmatch.fnmatch(Path(f).name, pattern)]
    if not names:
        raise ModelUnavailable(f"No file matching '{pattern}' in https://huggingface.co/{repo_id}")
    name = min(names, key=len)
    log.info("Downloading %s/%s ...", repo_id, name)
    return Path(hf_hub_download(repo_id, name, local_dir=folder))


def find_server_binary(settings: Settings) -> Path:
    """The llama-server executable: LLAMA_SERVER_BIN, llm.server.binary, or the pinned release in models/.

    Raises:
        ModelUnavailable: with the download command.
    """
    explicit = os.getenv("LLAMA_SERVER_BIN") or settings.llm.server.binary
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise ModelUnavailable(f"llama-server binary not found at {p}")
    root = settings.resolve(settings.paths.models_dir) / "llama.cpp" / settings.llm.server.release
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    for name in names:
        hits = sorted(root.rglob(name)) if root.exists() else []
        if hits:
            return hits[0]
    if found := shutil.which("llama-server"):
        return Path(found)
    raise ModelUnavailable(f"llama-server ({settings.llm.server.release}) not found under {root}. "
                           "Run: python scripts/download_models.py --server")


def _free_port(host: str) -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


# ------------------------------------------------------------ JSON parsing
_SMART = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def _balanced_candidate(text: str) -> str:
    """The first {...} block; if truncated, close open strings/brackets (raw newlines in strings escaped)."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")
    out: list[str] = []
    stack: list[str] = []
    in_str = esc = False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            elif ch == "\n":
                out.append("\\n")
                continue
            out.append(ch)
            continue
        out.append(ch)
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                return "".join(out)
    if in_str:
        out.append('"')
    candidate = re.sub(r",\s*$", "", "".join(out).rstrip())
    candidate = re.sub(r'"[^"]*"\s*:\s*$', "", candidate).rstrip().rstrip(",")
    return candidate + "".join(reversed(stack))


def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model reply, repairing common problems (ported from the old repo).

    Raises:
        ValueError: if no object can be recovered.
    """
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    if m := re.search(r"```(?:json)?\s*(.*?)(```|$)", text, flags=re.DOTALL):
        text = m.group(1)
    candidate = re.sub(r",\s*([}\]])", r"\1", _balanced_candidate(text.translate(_SMART)))
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        pyish = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", candidate)))
        try:
            value = ast.literal_eval(pyish)
        except (ValueError, SyntaxError):
            raise ValueError(f"unparseable JSON ({exc.msg} at char {exc.pos})") from exc
        if not isinstance(value, dict):
            raise ValueError("model output is not a JSON object") from exc
        return value


def generate_json(llm: LLM, messages: list[dict[str, Any]], model_cls: type[T], *, max_tokens: int = 512,
                  retries: int = 1, images: list[Image.Image] | None = None, meta: dict[str, Any] | None = None,
                  validate: Callable[[T], T] | None = None, trace: list[dict[str, Any]] | None = None) -> T:
    """Constrained generation -> lenient parse -> Pydantic validation, retrying with the error as feedback.

    Raises:
        InvalidModelOutput: if every attempt fails (message contains the last raw output).
    """
    schema = model_cls.model_json_schema()
    task = (meta or {}).get("task", "?")
    current, last_err, raw = messages, "", ""
    for attempt in range(retries + 1):
        raw = llm.chat(current, schema=schema, max_tokens=max_tokens, images=images,
                       meta={**(meta or {}), "attempt": attempt})
        try:
            obj = model_cls.model_validate(extract_json(raw))
            obj = validate(obj) if validate else obj
            if trace is not None:
                trace.append({"task": task, "attempt": attempt, "ok": True, "raw": raw[:4000]})
            return obj
        except (ValueError, ValidationError) as exc:
            last_err = str(exc).splitlines()[0][:300]
            log.warning("Invalid %s output (attempt %d/%d): %s | raw: %r", task, attempt + 1, retries + 1,
                        last_err, raw[:400])
            if trace is not None:
                trace.append({"task": task, "attempt": attempt, "ok": False, "error": last_err, "raw": raw[:4000]})
            current = [*messages, {"role": "assistant", "content": raw[:2000]},
                       {"role": "user", "content": f"That reply was invalid: {last_err}. Return ONLY one valid JSON "
                                                   "object in the required format."}]
    raise InvalidModelOutput(f"{task}: invalid after {retries + 1} attempts: {last_err}. Last output: {raw[:300]!r}")


# ------------------------------------------------------------ llama-server
class ServerLLM:
    """One `llama-server` process per model (or an already-running server given by `llm.server.url`)."""

    def __init__(self, settings: Settings, model_path: Path | None, *, name: str, disable_thinking: bool = False,
                 mmproj_path: Path | None = None, n_ctx: int = 8192, n_threads: int | None = None,
                 url: str | None = None) -> None:
        self.name = name
        self.disable_thinking = disable_thinking
        self.cfg = settings.llm.server
        self.seed = settings.grader.seed
        self.temperature = settings.grader.temperature
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        if url:
            self.base_url = url.rstrip("/")
        else:
            if model_path is None:
                raise ValueError("model_path is required when no server URL is given")
            self.base_url = self._start(settings, model_path, mmproj_path, n_ctx, n_threads)

    def _start(self, settings: Settings, model_path: Path, mmproj_path: Path | None, n_ctx: int,
               n_threads: int | None) -> str:
        try:
            binary = find_server_binary(settings)
        except ModelUnavailable:
            if os.getenv("LLAMA_SERVER_BIN") or settings.llm.server.binary:
                raise  # an explicit path that is wrong: say so, do not download
            # same as the GGUFs: fetch the pinned official build on first use (e.g. after the repo was re-cloned)
            from scripts.download_models import download_server
            log.warning("llama-server %s missing - downloading the pinned release", settings.llm.server.release)
            binary = download_server(settings)
        port = self.cfg.port or _free_port(self.cfg.host)
        cmd = [str(binary), "-m", str(model_path), "--host", self.cfg.host, "--port", str(port),
               "-c", str(n_ctx), "-t", str(n_threads or physical_cores()), "--seed", str(self.seed),
               "--parallel", str(self.cfg.parallel), "--jinja", *self.cfg.extra_args]
        if mmproj_path:
            cmd += ["--mmproj", str(mmproj_path)]
        log_dir = settings.resolve(settings.paths.cache_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"llama-server-{self.name.replace('/', '_')}.log"
        env = dict(os.environ)
        if os.name != "nt":  # shared libraries ship next to the binary in the release archives
            env["LD_LIBRARY_PATH"] = f"{binary.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        log.info("Starting llama-server for %s on port %d (log: %s)", self.name, port, log_file)
        self._log = log_file.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        atexit.register(self.close)
        base = f"http://{self.cfg.host}:{port}"
        deadline = time.monotonic() + self.cfg.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise ModelUnavailable(f"llama-server exited with code {self.proc.returncode}:\n{tail}")
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                    if r.status == 200:
                        log.info("llama-server ready for %s", self.name)
                        return base
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        self.close()
        raise ModelUnavailable(f"llama-server did not become ready within {self.cfg.startup_timeout}s ({log_file})")

    def chat(self, messages: list[dict[str, Any]], *, schema: dict[str, Any] | None = None, max_tokens: int = 512,
             images: list[Image.Image] | None = None, meta: dict[str, Any] | None = None) -> str:
        body: dict[str, Any] = {"messages": with_images(messages, images), "temperature": self.temperature,
                                "seed": self.seed, "max_tokens": max_tokens,
                                "cache_prompt": self.cfg.cache_prompt}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": schema, "strict": True}}
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(f"{self.base_url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout) as r:
                reply = json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"llama-server HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}") from exc
        return reply["choices"][0]["message"].get("content") or ""

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# ---------------------------------------------------------- llama-cpp-python
class LlamaCppLLM:
    """llama-cpp-python in-process (optional backend; needs a wheel for this Python/platform)."""

    def __init__(self, settings: Settings, model_path: Path, *, name: str, disable_thinking: bool = False,
                 mmproj_path: Path | None = None, n_ctx: int = 8192, n_threads: int | None = None) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ModelUnavailable("llama-cpp-python is not installed; use llm.backend: server") from exc
        handler = None
        if mmproj_path:
            from llama_cpp.llama_chat_format import MTMDChatHandler  # generic mtmd projector handler

            handler = MTMDChatHandler(clip_model_path=str(mmproj_path))
        self.name = name
        self.disable_thinking = disable_thinking
        self.temperature = settings.grader.temperature
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads or physical_cores(),
                         seed=settings.grader.seed, chat_handler=handler, verbose=False)
        self._lock = threading.Lock()

    def chat(self, messages: list[dict[str, Any]], *, schema: dict[str, Any] | None = None, max_tokens: int = 512,
             images: list[Image.Image] | None = None, meta: dict[str, Any] | None = None) -> str:
        msgs = with_images(messages, images)
        if self.disable_thinking and isinstance(msgs[-1]["content"], str):
            # No chat_template_kwargs here: use the Qwen3 soft switch (the JSON grammar also rules out <think>).
            msgs = [*msgs[:-1], {**msgs[-1], "content": msgs[-1]["content"] + " /no_think"}]
        fmt = {"type": "json_object", "schema": schema} if schema is not None else None
        with self._lock:
            out = self.llm.create_chat_completion(messages=msgs, temperature=self.temperature, max_tokens=max_tokens,
                                                  response_format=fmt)
        return out["choices"][0]["message"].get("content") or ""


# --------------------------------------------------------------------- mock
MOCK_TASKS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def register_mock(task: str) -> Callable[[Callable[[dict[str, Any]], dict[str, Any]]],
                                         Callable[[dict[str, Any]], dict[str, Any]]]:
    """Register a deterministic MOCK reply for a task (the handler gets the call's `meta`)."""
    def deco(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[dict[str, Any]], dict[str, Any]]:
        MOCK_TASKS[task] = fn
        return fn
    return deco


class MockLLM:
    """MOCK mode: returns JSON from the handler registered for `meta["task"]`."""

    def __init__(self, name: str = "mock") -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], *, schema: dict[str, Any] | None = None, max_tokens: int = 512,
             images: list[Image.Image] | None = None, meta: dict[str, Any] | None = None) -> str:
        meta = meta or {}
        self.calls.append({"task": meta.get("task"), "images": len(images or []), "messages": messages})
        handler = MOCK_TASKS.get(meta.get("task", ""))
        if handler is None:
            raise RuntimeError(f"No mock handler for task {meta.get('task')!r}")
        return json.dumps(handler({**meta, "model": self.name}))


# ------------------------------------------------------------------ factory
_INSTANCES: dict[str, LLM] = {}
_FACTORY_LOCK = threading.Lock()


def _build(settings: Settings, key: str, name: str, repo_id: str, pattern: str, *, disable_thinking: bool,
           mmproj: str | None, n_ctx: int, n_threads: int | None) -> LLM:
    if settings.mock_models:
        return MockLLM(name)
    if settings.llm.backend == "server" and settings.llm.server.url:
        return ServerLLM(settings, None, name=name, disable_thinking=disable_thinking, url=settings.llm.server.url)
    model_path = resolve_model_file(settings, repo_id, pattern)
    mmproj_path = resolve_model_file(settings, repo_id, mmproj) if mmproj else None
    cls = ServerLLM if settings.llm.backend == "server" else LlamaCppLLM
    return cls(settings, model_path, name=name, disable_thinking=disable_thinking, mmproj_path=mmproj_path,
               n_ctx=n_ctx, n_threads=n_threads)


def get_llm(settings: Settings, profile_name: str | None = None) -> LLM:
    """The grader LLM for a profile (one process-wide instance per profile and backend)."""
    name = profile_name or settings.grader.profile
    profile: GraderProfile = settings.grader_profile(name)
    key = f"{'mock' if settings.mock_models else settings.llm.backend}:{name}"
    with _FACTORY_LOCK:
        if key not in _INSTANCES:
            _INSTANCES[key] = _build(settings, key, name, profile.repo_id, profile.filename,
                                     disable_thinking=profile.disable_thinking, mmproj=None,
                                     n_ctx=settings.grader.n_ctx, n_threads=settings.grader.n_threads)
        return _INSTANCES[key]


def get_vlm(settings: Settings) -> LLM | None:
    """The optional VLM line reader (None unless `vlm.enabled`)."""
    if not settings.vlm.enabled:
        return None
    key = f"{'mock' if settings.mock_models else settings.llm.backend}:vlm:{settings.vlm.repo_id}"
    with _FACTORY_LOCK:
        if key not in _INSTANCES:
            _INSTANCES[key] = _build(settings, key, f"vlm:{settings.vlm.repo_id}", settings.vlm.repo_id,
                                     settings.vlm.filename, disable_thinking=True, mmproj=settings.vlm.mmproj,
                                     n_ctx=4096, n_threads=settings.vlm.n_threads)
        return _INSTANCES[key]


def close_all() -> None:
    """Stop every llama-server process started by this process."""
    with _FACTORY_LOCK:
        for inst in _INSTANCES.values():
            if isinstance(inst, ServerLLM):
                inst.close()
        _INSTANCES.clear()
