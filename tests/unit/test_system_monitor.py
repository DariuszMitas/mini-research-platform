"""Real resource monitor with a fake NVML (`resource-monitoring`)."""

from types import SimpleNamespace

import pytest

from mrp.monitoring.base import Sample, summarize
from mrp.monitoring.system import SystemMonitor


class FakeNvml:
    """The subset of `pynvml` the monitor uses."""

    def __init__(self, util: int = 42, used_mib: int = 15_000, fail_init: bool = False) -> None:
        self.util, self.used, self.fail_init = util, used_mib, fail_init

    def nvmlInit(self) -> None:
        if self.fail_init:
            raise RuntimeError("NVML Shared Library Not Found")

    def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
        return ("gpu", index)

    def nvmlDeviceGetUtilizationRates(self, handle: object) -> SimpleNamespace:
        return SimpleNamespace(gpu=self.util, memory=10)

    def nvmlDeviceGetMemoryInfo(self, handle: object) -> SimpleNamespace:
        return SimpleNamespace(used=self.used * 1024**2, total=24_564 * 1024**2)

    def nvmlDeviceGetName(self, handle: object) -> bytes:
        return b"NVIDIA GeForce RTX 4090"

    def nvmlSystemGetDriverVersion(self) -> str:
        return "595.112.07"


def test_sample_with_gpu() -> None:
    monitor = SystemMonitor(nvml=FakeNvml())  # type: ignore[arg-type]
    s = monitor.sample()
    assert monitor.gpu_available
    assert s.gpu_util == 42.0 and s.gpu_mem_mb == 15_000.0
    assert s.cpu_util is not None and s.ram_mb is not None and s.ram_mb > 0
    info = monitor.info()
    assert info["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert info["gpu_driver"] == "595.112.07" and info["gpu_mem_total_mb"] == 24_564


def test_no_nvml_still_samples_cpu_and_ram() -> None:
    monitor = SystemMonitor(nvml=FakeNvml(fail_init=True))  # type: ignore[arg-type]
    s = monitor.sample()
    assert not monitor.gpu_available
    assert s.gpu_util is None and s.gpu_mem_mb is None
    assert s.cpu_util is not None and s.ram_mb is not None
    assert "NVML" in monitor.info()["gpu_error"]


@pytest.mark.ollama
def test_real_gpu_sample() -> None:
    """Run on the RTX 4090 machine: `uv run pytest -m ollama`."""
    monitor = SystemMonitor()
    assert monitor.gpu_available, monitor.gpu_error
    s = monitor.sample()
    assert s.gpu_mem_mb and s.gpu_mem_mb > 0
    assert "RTX" in monitor.info()["gpu_name"]


def test_summary_values() -> None:
    samples = [
        Sample(gpu_util=10.0, gpu_mem_mb=9000.0, cpu_util=4.0, ram_mb=6000.0),
        Sample(gpu_util=90.0, gpu_mem_mb=15800.0, cpu_util=8.0, ram_mb=6500.0),
        Sample(gpu_util=80.0, gpu_mem_mb=15600.0, cpu_util=None, ram_mb=6400.0),
    ]
    summary = summarize(samples)
    assert summary.gpu_mem_peak_mb == 15800.0 and summary.ram_peak_mb == 6500.0
    assert summary.gpu_util_mean == 60.0 and summary.cpu_mean == 6.0  # missing values left out
    empty = summarize([Sample(gpu_util=None, gpu_mem_mb=None, cpu_util=None, ram_mb=None)])
    assert empty.gpu_mem_peak_mb is None and empty.gpu_util_mean is None
