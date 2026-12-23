"""Ollama backend: one streaming `/api/generate` request per run.

Ollama sends the response headers only after the model is loaded, which can take
more than a minute. The request therefore runs in a reader thread without a read
timeout, and the worker side waits on a queue with a 1 s timeout, so it can check
the run timeout and the cancel flag while the model loads or the stream stalls.
To stop a request the backend shuts the TCP socket down; Ollama then stops the
generation. Model settings are sent with each request only (design decision 5).
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import socket
import threading
import time
from typing import Any

import httpx

from mrp import failures
from mrp.backends.base import (
    GenerationRequest,
    GenerationResult,
    InferenceError,
    LoadedModel,
    ModelInfo,
    OnToken,
    ShouldStop,
    StopRequested,
    normalize_model_name,
)
from mrp.clock import Clock

log = logging.getLogger("mrp.ollama")

MIB = 1024 * 1024
_OPTION_NAMES = {
    "temperature": "temperature",
    "top_p": "top_p",
    "seed": "seed",
    "max_tokens": "num_predict",
    "num_ctx": "num_ctx",
}
_CHECK_EVERY_S = 0.25


def build_request_body(request: GenerationRequest) -> dict[str, Any]:
    params = request.params
    body: dict[str, Any] = {"model": request.model, "prompt": request.prompt, "stream": True}
    if request.system:
        body["system"] = request.system
    options = {target: params[name] for name, target in _OPTION_NAMES.items() if name in params}
    if options:
        body["options"] = options
    for name in ("think", "keep_alive"):
        if name in params:
            body[name] = params[name]
    return body


def _ms(ns: Any) -> float | None:
    return round(ns / 1e6, 3) if isinstance(ns, int | float) else None


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    if isinstance(data, dict) and "error" in data:
        return str(data["error"])
    return response.text.strip()


class _Connection:
    """Captures the socket of a request so another thread can shut it down."""

    def __init__(self) -> None:
        self.sock: socket.socket | None = None
        self.closed = threading.Event()

    def trace(self, event: str, info: dict[str, Any]) -> None:
        if event == "connection.connect_tcp.complete":
            stream = info.get("return_value")
            if stream is not None:
                self.sock = stream.get_extra_info("socket")

    def shutdown(self) -> None:
        self.closed.set()
        if self.sock is not None:
            with contextlib.suppress(OSError):  # already closed by the server
                self.sock.shutdown(socket.SHUT_RDWR)


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        connect_timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._connect_timeout = connect_timeout

    def _client(self, read_timeout: float | None) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            transport=self._transport,
            timeout=httpx.Timeout(
                connect=self._connect_timeout, read=read_timeout, write=10.0, pool=5.0
            ),
        )

    # ---- metadata --------------------------------------------------------

    def _get(self, path: str) -> Any:
        try:
            with self._client(read_timeout=10.0) as client:
                response = client.get(path)
        except httpx.TransportError as e:
            raise InferenceError(
                failures.BACKEND_UNAVAILABLE, f"cannot reach Ollama at {self.base_url}: {e}"
            ) from e
        if response.status_code >= 400:
            message = _error_text(response)
            raise InferenceError(
                failures.classify_server_error(response.status_code, message), message
            )
        return response.json()

    def server_info(self) -> dict[str, Any]:
        return {"server": "ollama", "version": self._get("/api/version").get("version")}

    def available_models(self) -> list[str]:
        return [m["name"] for m in self._get("/api/tags").get("models", [])]

    def model_info(self, names: list[str]) -> dict[str, ModelInfo]:
        installed = {
            normalize_model_name(m["name"]): m for m in self._get("/api/tags").get("models", [])
        }
        info = {}
        for name in names:
            m = installed.get(normalize_model_name(name))
            if m is None:
                continue
            details = m.get("details") or {}
            info[name] = ModelInfo(
                name=name,
                digest=m.get("digest"),
                size_mb=round(m["size"] / MIB, 1) if m.get("size") else None,
                parameter_size=details.get("parameter_size"),
                quantization=details.get("quantization_level"),
                family=details.get("family"),
                runner=details.get("runner"),
                extra={"format": details.get("format"), "installed_as": m["name"]},
            )
        return info

    def loaded_models(self) -> list[LoadedModel]:
        return [
            LoadedModel(
                name=m["name"],
                size_mb=round(m.get("size", 0) / MIB, 1),
                vram_mb=round(m.get("size_vram", 0) / MIB, 1),
            )
            for m in self._get("/api/ps").get("models", [])
        ]

    # ---- generation ------------------------------------------------------

    def generate(
        self,
        request: GenerationRequest,
        *,
        clock: Clock,
        on_token: OnToken,
        should_stop: ShouldStop,
    ) -> GenerationResult:
        body = build_request_body(request)
        items: queue.Queue[tuple[str, Any]] = queue.Queue()
        conn = _Connection()
        reader = threading.Thread(
            target=self._read, args=(body, items, conn), name="mrp-ollama-reader", daemon=True
        )
        reader.start()
        answer: list[str] = []
        reasoning: list[str] = []
        last_check = time.monotonic()
        try:
            while True:
                try:
                    kind, value = items.get(timeout=1.0)
                except queue.Empty:
                    reason = should_stop()
                    last_check = time.monotonic()
                    if reason:
                        raise StopRequested(reason) from None
                    continue
                if kind == "line":
                    chunk = value
                    if "error" in chunk:
                        message = str(chunk["error"])
                        raise InferenceError(failures.classify_server_error(None, message), message)
                    if text := chunk.get("thinking"):
                        reasoning.append(text)
                        on_token()
                    if text := chunk.get("response"):
                        answer.append(text)
                        on_token()
                    if chunk.get("done"):
                        return self._result(chunk, answer, reasoning)
                    if time.monotonic() - last_check >= _CHECK_EVERY_S:
                        last_check = time.monotonic()
                        if reason := should_stop():
                            raise StopRequested(reason)
                elif kind == "http_error":
                    status, message = value
                    raise InferenceError(failures.classify_server_error(status, message), message)
                elif kind == "transport":
                    raise InferenceError(failures.BACKEND_UNAVAILABLE, value)
                elif kind == "eof":
                    raise InferenceError(
                        failures.BACKEND_UNAVAILABLE,
                        "Ollama closed the stream before the final chunk",
                    )
                else:  # "exception"
                    raise value
        finally:
            conn.shutdown()

    def _read(
        self, body: dict[str, Any], items: queue.Queue[tuple[str, Any]], conn: _Connection
    ) -> None:
        """Reader thread: puts ("line", dict), ("http_error", (status, text)),
        ("transport", message), ("eof", None) or ("exception", exc) on the queue."""
        try:
            with (
                self._client(read_timeout=None) as client,
                client.stream(
                    "POST", "/api/generate", json=body, extensions={"trace": conn.trace}
                ) as response,
            ):
                if response.status_code >= 400:
                    response.read()
                    items.put(("http_error", (response.status_code, _error_text(response))))
                    return
                for line in response.iter_lines():
                    if conn.closed.is_set():
                        return
                    if line.strip():
                        items.put(("line", json.loads(line)))
            items.put(("eof", None))
        except httpx.TransportError as e:
            if not conn.closed.is_set():
                items.put(("transport", f"connection to Ollama at {self.base_url} failed: {e!r}"))
        except Exception as e:
            if not conn.closed.is_set():
                items.put(("exception", e))

    @staticmethod
    def _result(final: dict[str, Any], answer: list[str], reasoning: list[str]) -> GenerationResult:
        return GenerationResult(
            answer="".join(answer),
            reasoning="".join(reasoning) or None,
            prompt_tokens=final.get("prompt_eval_count"),
            gen_tokens=final.get("eval_count"),
            load_ms=_ms(final.get("load_duration")),
            prompt_eval_ms=_ms(final.get("prompt_eval_duration")),
            eval_ms=_ms(final.get("eval_duration")),
            total_ms=_ms(final.get("total_duration")),
        )
