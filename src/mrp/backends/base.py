"""Interface between the worker and an inference server (real or simulated)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from mrp.clock import Clock


def normalize_model_name(name: str) -> str:
    """Ollama reports `mistral-small3.2` as `mistral-small3.2:latest`; compare with the tag."""
    last = name.rsplit("/", 1)[-1]
    return name if ":" in last else f"{name}:latest"


@dataclass(frozen=True)
class GenerationRequest:
    model: str
    prompt_id: str
    prompt: str
    system: str | None
    params: dict[str, Any]
    attempt: int


@dataclass
class GenerationResult:
    answer: str
    reasoning: str | None = None
    prompt_tokens: int | None = None
    gen_tokens: int | None = None
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    total_ms: float | None = None


@dataclass(frozen=True)
class LoadedModel:
    """A model held in memory by the inference server."""

    name: str
    size_mb: float
    vram_mb: float


@dataclass(frozen=True)
class ModelInfo:
    """Model metadata as reported by the inference server."""

    name: str
    digest: str | None = None
    size_mb: float | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    family: str | None = None
    runner: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class InferenceError(Exception):
    """A failed generation, already classified as one of `mrp.failures.ERROR_TYPES`."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


class StopRequested(Exception):
    """The worker asked the backend to stop: `reason` is `timeout` or `cancelled`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


OnToken = Callable[[], None]
ShouldStop = Callable[[], str | None]


class InferenceBackend(Protocol):
    name: str

    def generate(
        self,
        request: GenerationRequest,
        *,
        clock: Clock,
        on_token: OnToken,
        should_stop: ShouldStop,
    ) -> GenerationResult:
        """Run one generation.

        Calls `on_token()` for every generated token (answer or reasoning) and
        `should_stop()` at least once per second; raises `StopRequested` when it
        returns a reason, and `InferenceError` for failures.
        """
        ...

    def server_info(self) -> dict[str, Any]: ...

    def model_info(self, names: list[str]) -> dict[str, ModelInfo]: ...

    def loaded_models(self) -> list[LoadedModel]: ...

    def available_models(self) -> list[str]: ...
