"""Real resource monitor: NVIDIA GPU through NVML, host CPU and RAM through psutil.

GPU values describe the whole device, all processes included: per-process GPU
attribution is not reliable with a shared Ollama server. Without NVML the monitor
still samples CPU and RAM and reports `gpu_available = False`.
"""

from __future__ import annotations

import logging
import threading
from types import ModuleType
from typing import Any

import psutil

from mrp.monitoring.base import Sample

log = logging.getLogger("mrp.monitor")
MIB = 1024 * 1024


def _load_nvml() -> Any:
    import pynvml

    return pynvml


class SystemMonitor:
    def __init__(self, gpu_index: int = 0, nvml: ModuleType | None = None) -> None:
        self.gpu_index = gpu_index
        self.gpu_error: str | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._lock = threading.Lock()
        try:
            module: Any = nvml or _load_nvml()
            module.nvmlInit()
            self._handle = module.nvmlDeviceGetHandleByIndex(gpu_index)
            self._nvml = module
        except Exception as e:  # no driver, no GPU, wrong index
            self.gpu_error = f"{type(e).__name__}: {e}"
            log.warning("GPU metrics unavailable: %s", self.gpu_error)
        psutil.cpu_percent(interval=None)  # the first reading is meaningless

    @property
    def gpu_available(self) -> bool:
        return self._handle is not None

    def sample(self) -> Sample:
        gpu_util = gpu_mem = None
        if self._handle is not None:
            with self._lock:
                try:
                    gpu_util = float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                    used = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used
                    gpu_mem = round(used / MIB, 1)
                except Exception:
                    log.warning("NVML sample failed", exc_info=True)
        vm = psutil.virtual_memory()
        return Sample(
            gpu_util=gpu_util,
            gpu_mem_mb=gpu_mem,
            cpu_util=float(psutil.cpu_percent(interval=None)),
            ram_mb=round((vm.total - vm.available) / MIB, 1),
        )

    def info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "ram_total_mb": round(psutil.virtual_memory().total / MIB),
            "cpu_count": psutil.cpu_count(),
        }
        if self._handle is None:
            info["gpu_error"] = self.gpu_error
            return info
        nvml = self._nvml
        name = nvml.nvmlDeviceGetName(self._handle)
        driver = nvml.nvmlSystemGetDriverVersion()
        info |= {
            "gpu_index": self.gpu_index,
            "gpu_name": name.decode() if isinstance(name, bytes) else name,
            "gpu_driver": driver.decode() if isinstance(driver, bytes) else driver,
            "gpu_mem_total_mb": round(nvml.nvmlDeviceGetMemoryInfo(self._handle).total / MIB),
        }
        return info
