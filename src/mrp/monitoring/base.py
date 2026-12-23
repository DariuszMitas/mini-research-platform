"""Interface of a resource monitor and per-run summaries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Sample:
    gpu_util: float | None
    gpu_mem_mb: float | None
    cpu_util: float | None
    ram_mb: float | None


class ResourceMonitor(Protocol):
    @property
    def gpu_available(self) -> bool: ...

    def sample(self) -> Sample: ...

    def info(self) -> dict[str, Any]:
        """GPU name, driver version, GPU memory and host RAM, for the fingerprint."""
        ...


@dataclass(frozen=True)
class ResourceSummary:
    gpu_mem_peak_mb: float | None
    gpu_util_mean: float | None
    ram_peak_mb: float | None
    cpu_mean: float | None


def summarize(samples: Sequence[Sample]) -> ResourceSummary:
    def values(attr: str) -> list[float]:
        return [v for s in samples if (v := getattr(s, attr)) is not None]

    def peak(attr: str) -> float | None:
        v = values(attr)
        return max(v) if v else None

    def mean(attr: str) -> float | None:
        v = values(attr)
        return round(sum(v) / len(v), 2) if v else None

    return ResourceSummary(
        gpu_mem_peak_mb=peak("gpu_mem_mb"),
        gpu_util_mean=mean("gpu_util"),
        ram_peak_mb=peak("ram_mb"),
        cpu_mean=mean("cpu_util"),
    )
