"""Step 2: model layer - JSON repair, retries, llama-server client (against a fake HTTP server), downloads."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from scripts.download_models import server_asset
from src.config import load_settings
from src.llm import (InvalidModelOutput, MockLLM, ModelUnavailable, ServerLLM, extract_json, find_server_binary,
                     generate_json, get_llm, register_mock)


class Out(BaseModel):
    text: str
    n: int


@pytest.mark.parametrize("raw,expected", [
    ('{"text": "a", "n": 1}', {"text": "a", "n": 1}),
    ('<think>hmm</think>```json\n{"text": "a", "n": 1,}\n```', {"text": "a", "n": 1}),
    ('Sure! {"text": "line\nbreak", "n": 2} done', {"text": "line\nbreak", "n": 2}),
    ('{"text": "trunc', {"text": "trunc"}),
    ("{'text': 'py', 'n': 3}", {"text": "py", "n": 3}),
])
def test_extract_json(raw, expected):
    assert extract_json(raw) == expected


class Scripted:
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, *, schema=None, max_tokens=512, images=None, meta=None):
        self.calls.append({"messages": messages, "schema": schema})
        return self.replies.pop(0)


def test_generate_json_retries_with_feedback():
    llm = Scripted(['{"text": "x"}', '{"text": "x", "n": 4}'])
    assert generate_json(llm, [{"role": "user", "content": "go"}], Out, retries=1).n == 4
    assert llm.calls[0]["schema"]["required"] == ["text", "n"]  # schema from the Pydantic model
    assert "invalid" in llm.calls[1]["messages"][-1]["content"]


def test_generate_json_gives_up():
    with pytest.raises(InvalidModelOutput):
        generate_json(Scripted(["nope", "still nope"]), [{"role": "user", "content": "go"}], Out, retries=1)


def test_mock_llm_dispatches_by_task():
    register_mock("unit_test_task")(lambda meta: {"text": meta["word"], "n": 7})
    out = generate_json(MockLLM(), [{"role": "user", "content": "x"}], Out, meta={"task": "unit_test_task",
                                                                                   "word": "hi"})
    assert (out.text, out.n) == ("hi", 7)


def test_get_llm_is_mock_in_mock_mode():
    assert isinstance(get_llm(load_settings(), "qwen3-1.7b"), MockLLM)


# ------------------------------------------------------- llama-server client
class _Handler(BaseHTTPRequestHandler):
    bodies: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.bodies.append(body)
        reply = {"choices": [{"message": {"content": '{"text": "ok", "n": 1}'}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.bodies = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_server_llm_sends_schema_temperature_and_thinking_switch(fake_server):
    from PIL import Image

    s = load_settings()
    llm = ServerLLM(s, None, name="t", disable_thinking=True, url=fake_server)
    out = generate_json(llm, [{"role": "user", "content": "grade"}], Out, images=[Image.new("RGB", (8, 8))])
    assert out.text == "ok"
    body = _Handler.bodies[0]
    assert body["temperature"] == 0.0 and body["seed"] == s.grader.seed
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["properties"]["n"]["type"] == "integer"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    parts = body["messages"][-1]["content"]
    assert parts[0]["type"] == "image_url" and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[-1] == {"type": "text", "text": "grade"}


def test_missing_server_binary_explains_download(monkeypatch, tmp_path):
    s = load_settings()
    s.paths.models_dir = tmp_path
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ModelUnavailable, match="download_models.py --server"):
        find_server_binary(s)
    monkeypatch.setenv("LLAMA_SERVER_BIN", str(tmp_path / "nope"))
    with pytest.raises(ModelUnavailable, match="not found"):
        find_server_binary(s)


@pytest.mark.parametrize("system,machine,asset", [
    ("Linux", "x86_64", "llama-b1-bin-ubuntu-x64.tar.gz"), ("Linux", "aarch64", "llama-b1-bin-ubuntu-arm64.tar.gz"),
    ("Windows", "AMD64", "llama-b1-bin-win-cpu-x64.zip"), ("Darwin", "arm64", "llama-b1-bin-macos-arm64.tar.gz"),
])
def test_server_asset_names(system, machine, asset):
    assert server_asset("b1", system, machine) == asset


def test_env_selects_backend(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "llama_cpp")
    assert load_settings().llm.backend == "llama_cpp"
    monkeypatch.setenv("LLM_BACKEND", "vllm")
    with pytest.raises(ValueError):
        load_settings()


def test_models_dir_env_override(monkeypatch):
    from pathlib import Path

    from src.config import load_settings

    monkeypatch.setenv("MODELS_DIR", "/kaggle/working/models")
    assert load_settings().paths.models_dir == Path("/kaggle/working/models")


def test_missing_server_binary_is_downloaded(monkeypatch, tmp_path):
    import scripts.download_models as dm
    from src import llm
    from src.config import load_settings

    s = load_settings()
    s.paths.models_dir = tmp_path
    called = {}

    def fake_download(settings):
        called["yes"] = True
        raise llm.ModelUnavailable("stop here")  # do not actually start a server in tests

    monkeypatch.setattr(dm, "download_server", fake_download)
    monkeypatch.delenv("LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    srv = object.__new__(llm.ServerLLM)
    srv.cfg = s.llm.server
    try:
        srv._start(s, tmp_path / "m.gguf", None, 2048, 2)
    except llm.ModelUnavailable:
        pass
    assert called == {"yes": True}
