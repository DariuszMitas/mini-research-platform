"""Ollama backend against recorded and constructed replies (`httpx.MockTransport`)."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from mrp.backends.base import GenerationRequest, InferenceError, StopRequested
from mrp.backends.ollama import OllamaBackend, build_request_body
from mrp.clock import WallClock

FIXTURES = Path(__file__).parent.parent / "fixtures" / "ollama"
URL = "http://ollama.test:11434"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def request(model: str = "mistral-small3.2", **params: object) -> GenerationRequest:
    return GenerationRequest(
        model=model,
        prompt_id="arithmetic",
        prompt="What is 17 * 23? Answer with the number only.",
        system="You are a precise assistant. Follow the requested answer format exactly.",
        params={"temperature": 0, "seed": 42, "max_tokens": 32, "num_ctx": 4096, **params},
        attempt=1,
    )


Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        return self.handler(req)


def backend(handler: Handler) -> tuple[OllamaBackend, Recorder]:
    rec = Recorder(handler)
    return OllamaBackend(URL, transport=httpx.MockTransport(rec)), rec


def generate(
    b: OllamaBackend,
    req: GenerationRequest | None = None,
    stop: Callable[[], str | None] = lambda: None,
) -> tuple[object, int]:
    tokens = [0]

    def on_token() -> None:
        tokens[0] += 1

    result = b.generate(req or request(), clock=WallClock(), on_token=on_token, should_stop=stop)
    return result, tokens[0]


def test_recorded_stream_gives_answer_and_metrics() -> None:
    b, rec = backend(lambda r: httpx.Response(200, content=fixture("generate_stream.ndjson")))
    result, tokens = generate(b, request(think=False, keep_alive="1m"))
    assert result.answer == "391"
    assert result.reasoning is None
    assert tokens == 3
    assert result.gen_tokens == 4 and result.prompt_tokens == 34
    assert result.load_ms == pytest.approx(19940.699)
    assert result.eval_ms == pytest.approx(1376.171)
    assert result.prompt_eval_ms == pytest.approx(5738.491)
    assert result.total_ms == pytest.approx(27068.802)
    # Parameters travel in the request only; nothing else is called on the server.
    assert [(r.method, r.url.path) for r in rec.requests] == [("POST", "/api/generate")]
    body = json.loads(rec.requests[0].content)
    assert body["options"] == {"temperature": 0, "seed": 42, "num_predict": 32, "num_ctx": 4096}
    assert body["think"] is False and body["keep_alive"] == "1m" and body["stream"] is True


def test_recorded_request_body_matches_the_builder() -> None:
    recorded = json.loads(fixture("generate_request.json"))
    built = build_request_body(request(think=False, keep_alive="30s"))
    assert built == recorded


def test_reasoning_is_kept_apart() -> None:
    b, _ = backend(
        lambda r: httpx.Response(200, content=fixture("generate_stream_thinking.ndjson"))
    )
    result, tokens = generate(b, request("gpt-oss:20b", think="low"))
    assert result.answer == "391"
    assert result.reasoning == "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391."
    assert tokens == 3


def test_missing_model() -> None:
    recorded = json.loads(fixture("generate_not_found.json"))
    b, _ = backend(lambda r: httpx.Response(recorded["status"], json=recorded["body"]))
    with pytest.raises(InferenceError) as info:
        generate(b, request("llama3.3:70b"))
    assert info.value.error_type == "model_not_found"
    assert "llama3.3:70b" in info.value.message


def test_out_of_memory() -> None:
    constructed = json.loads(fixture("generate_oom.json"))
    b, _ = backend(lambda r: httpx.Response(constructed["status"], json=constructed["body"]))
    with pytest.raises(InferenceError) as info:
        generate(b, request("qwen4:35b-a3b-q4_K_M"))
    assert info.value.error_type == "out_of_memory"


def test_connection_refused() -> None:
    def refuse(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno 111] Connection refused", request=r)

    b, _ = backend(refuse)
    with pytest.raises(InferenceError) as info:
        generate(b)
    assert info.value.error_type == "backend_unavailable"
    with pytest.raises(InferenceError) as info:
        b.server_info()
    assert info.value.error_type == "backend_unavailable"


def test_error_in_the_middle_of_the_stream() -> None:
    b, _ = backend(lambda r: httpx.Response(200, content=fixture("generate_stream_error.ndjson")))
    with pytest.raises(InferenceError) as info:
        generate(b)
    assert info.value.error_type == "backend_unavailable"
    assert "runner process has terminated" in info.value.message


def test_stream_closed_before_the_final_chunk() -> None:
    first = fixture("generate_stream.ndjson").splitlines()[0] + "\n"
    b, _ = backend(lambda r: httpx.Response(200, content=first))
    with pytest.raises(InferenceError) as info:
        generate(b)
    assert info.value.error_type == "backend_unavailable"


def stalled_stream(release: threading.Event) -> Handler:
    first = fixture("generate_stream.ndjson").splitlines()[0] + "\n"

    def body() -> Iterator[bytes]:
        yield first.encode()
        release.wait(30)  # the server stops sending

    return lambda r: httpx.Response(200, content=body())


@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
def test_stalled_stream_is_stopped(reason: str) -> None:
    release = threading.Event()
    b, _ = backend(stalled_stream(release))
    calls = [0]

    def stop() -> str | None:
        calls[0] += 1
        return reason if calls[0] >= 2 else None

    t0 = time.monotonic()
    try:
        with pytest.raises(StopRequested) as info:
            generate(b, stop=stop)
    finally:
        release.set()
    assert info.value.reason == reason
    assert time.monotonic() - t0 < 3.5  # checked at least once per second


def test_stop_is_checked_while_waiting_for_the_model_to_load() -> None:
    """No headers yet (model loading): the worker still gets control every second."""
    release = threading.Event()

    def loading(r: httpx.Request) -> httpx.Response:
        release.wait(30)
        return httpx.Response(200, content=b"")

    b, _ = backend(loading)
    t0 = time.monotonic()
    try:
        with pytest.raises(StopRequested):
            generate(b, stop=lambda: "cancelled")
    finally:
        release.set()
    assert time.monotonic() - t0 < 2


def test_metadata_from_recorded_tags_and_ps() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        name = {"/api/tags": "tags.json", "/api/ps": "ps.json", "/api/version": "version.json"}
        return httpx.Response(200, content=fixture(name[r.url.path]))

    b, _ = backend(handler)
    assert b.server_info() == {"server": "ollama", "version": "0.40.22"}
    info = b.model_info(["mistral-small3.2", "hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M", "x:1b"])
    assert set(info) == {"mistral-small3.2", "hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M"}
    assert info["mistral-small3.2"].digest.startswith("5a408ab5")  # type: ignore[union-attr]
    qwen = info["hf.co/KarLexAI/Qwen4-35B-A3B-GGUF:IQ1_M"]
    assert qwen.quantization == "IQ2_M" and qwen.runner == "ggml"
    (loaded,) = b.loaded_models()
    assert loaded.name == "mistral-small3.2:latest" and loaded.vram_mb == loaded.size_mb
    assert "qwen4:35b-a3b-q4_K_M" in b.available_models()
