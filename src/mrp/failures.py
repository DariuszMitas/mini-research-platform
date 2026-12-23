"""Error types, which of them are retried, classification and hints."""

from __future__ import annotations

BACKEND_UNAVAILABLE = "backend_unavailable"
TIMEOUT = "timeout"
WORKER_LOST = "worker_lost"
MODEL_NOT_FOUND = "model_not_found"
INVALID_REQUEST = "invalid_request"
OUT_OF_MEMORY = "out_of_memory"
INTERNAL_ERROR = "internal_error"

TRANSIENT = frozenset({BACKEND_UNAVAILABLE, TIMEOUT, WORKER_LOST})
PERMANENT = frozenset({MODEL_NOT_FOUND, INVALID_REQUEST, OUT_OF_MEMORY, INTERNAL_ERROR})
ERROR_TYPES = TRANSIENT | PERMANENT

# Lower-case fragments of server messages that mean the model does not fit in memory.
OOM_PATTERNS = (
    "out of memory",
    "requires more system memory",
    "insufficient memory",
    "cuda error",
    "cudamalloc failed",
    "unable to allocate",
)
NOT_FOUND_PATTERNS = ("not found", "no such model", "file does not exist")


def is_retryable(error_type: str) -> bool:
    return error_type in TRANSIENT


def classify_server_error(status: int | None, message: str) -> str:
    """Classify an error reply of the inference server (HTTP status and message)."""
    low = message.lower()
    if any(p in low for p in OOM_PATTERNS):
        return OUT_OF_MEMORY
    if status == 404 or ("model" in low and any(p in low for p in NOT_FOUND_PATTERNS)):
        return MODEL_NOT_FOUND
    if status is not None and 400 <= status < 500:
        return INVALID_REQUEST
    # 5xx without a memory message, or an error in the middle of a stream: the server
    # or its runner process failed; worth another attempt.
    return BACKEND_UNAVAILABLE


def hint(
    error_type: str,
    *,
    model: str,
    mode: str,
    timeout_s: int | None = None,
    server: str | None = None,
    available_models: list[str] | None = None,
) -> str:
    """A next step for the user, shown with every failed run."""
    if error_type == MODEL_NOT_FOUND:
        if mode == "demo":
            names = ", ".join(available_models or [])
            return f"Model {model} is not in the simulated catalogue. Available models: {names}."
        return f"Model {model} is not available. Install it with: ollama pull {model}"
    if error_type == BACKEND_UNAVAILABLE:
        where = f" at {server}" if server else ""
        return (
            f"The inference server{where} did not answer or dropped the connection. "
            "Check it with `mrp doctor`; transient errors are retried up to max_attempts."
        )
    if error_type == OUT_OF_MEMORY:
        return (
            "The model does not fit in GPU and host memory. Use a smaller quantization, "
            "a lower num_ctx, or free GPU and host memory (other loaded models count)."
        )
    if error_type == TIMEOUT:
        limit = f" ({timeout_s} s)" if timeout_s else ""
        return (
            f"The run took longer than timeout_s{limit}. Raise timeout_s or lower max_tokens; "
            "the first load of a large model can take more than a minute."
        )
    if error_type == INVALID_REQUEST:
        return (
            "The server rejected the request. Check the parameters against the model, "
            "for example `think` on a model without reasoning."
        )
    if error_type == WORKER_LOST:
        return (
            "The worker stopped sending heartbeats (killed or crashed). "
            "Start a worker with `mrp worker`; the run is retried if attempts remain."
        )
    return "Unexpected error in the platform. The stack trace is stored with the run."
