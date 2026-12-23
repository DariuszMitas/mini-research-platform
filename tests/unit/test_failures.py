"""Error types, classification and hints (`failure-investigation`)."""

import pytest

from mrp import failures as f


def test_transient_and_permanent_sets() -> None:
    assert {"backend_unavailable", "timeout", "worker_lost"} == f.TRANSIENT
    assert {"model_not_found", "invalid_request", "out_of_memory", "internal_error"} == f.PERMANENT
    assert all(f.is_retryable(t) for t in f.TRANSIENT)
    assert not any(f.is_retryable(t) for t in f.PERMANENT)


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (404, "model 'llama3.3:70b' not found", "model_not_found"),
        (
            500,
            "model requires more system memory (36.4 GiB) than is available (22.1 GiB)",
            "out_of_memory",
        ),
        (500, "llama runner process has terminated: CUDA error: out of memory", "out_of_memory"),
        (400, "invalid options: num_ctx", "invalid_request"),
        (400, "registry.ollama.ai/library/x does not support thinking", "invalid_request"),
        (500, "llama runner process has terminated: exit status 2", "backend_unavailable"),
        (None, "unexpected end of stream", "backend_unavailable"),
    ],
)
def test_classify_server_error(status: int | None, message: str, expected: str) -> None:
    assert f.classify_server_error(status, message) == expected


def test_hint_missing_model_real() -> None:
    hint = f.hint("model_not_found", model="llama3.3:70b", mode="real")
    assert hint == "Model llama3.3:70b is not available. Install it with: ollama pull llama3.3:70b"


def test_hint_missing_model_demo() -> None:
    hint = f.hint(
        "model_not_found", model="sim/missing", mode="demo", available_models=["sim/small-8b"]
    )
    assert "sim/missing" in hint and "sim/small-8b" in hint and "ollama pull" not in hint


@pytest.mark.parametrize(
    ("error_type", "fragments"),
    [
        ("backend_unavailable", ["mrp doctor"]),
        ("out_of_memory", ["smaller quantization", "num_ctx", "free GPU and host memory"]),
        ("timeout", ["timeout_s", "max_tokens"]),
        ("worker_lost", ["mrp worker"]),
        ("invalid_request", ["parameters"]),
        ("internal_error", ["stack trace"]),
    ],
)
def test_every_error_type_has_a_hint(error_type: str, fragments: list[str]) -> None:
    hint = f.hint(error_type, model="m", mode="real", timeout_s=120)
    for fragment in fragments:
        assert fragment in hint
