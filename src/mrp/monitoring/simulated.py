"""Resource samples derived from the state of the simulated machine."""

from __future__ import annotations

from typing import Any

from mrp.backends.simulated import (
    GPU_BASELINE_MB,
    GPU_TOTAL_MB,
    KV_CACHE_MB,
    RAM_BASELINE_MB,
    RAM_TOTAL_MB,
    SIMULATOR_VERSION,
    SimulatedMachine,
)
from mrp.monitoring.base import Sample

# (GPU utilisation %, CPU utilisation %) per phase for a model fully in VRAM.
_PHASE_LOAD = {
    "idle": (0.0, 2.0),
    "loading": (12.0, 30.0),
    "prompt": (96.0, 12.0),
    "generating": (88.0, 9.0),
    "stalled": (0.0, 2.0),
}


class SimulatedMonitor:
    def __init__(self, machine: SimulatedMachine) -> None:
        self.machine = machine

    @property
    def gpu_available(self) -> bool:
        return True

    def info(self) -> dict[str, Any]:
        return {
            "gpu_name": "Simulated GPU (24 GB)",
            "gpu_driver": f"simulator {SIMULATOR_VERSION}",
            "gpu_mem_total_mb": GPU_TOTAL_MB,
            "ram_total_mb": RAM_TOTAL_MB,
        }

    def sample(self) -> Sample:
        m = self.machine
        place = m.placement
        fill = m.progress if m.phase == "loading" else 1.0
        vram = place.vram_mb * fill if place else 0.0
        ram = place.ram_mb * fill if place else 0.0
        active = m.phase in ("prompt", "generating")
        gpu_util, cpu_util = _PHASE_LOAD[m.phase]
        share = m.offload_share
        if active and share:
            # Offloaded layers run on the CPU: the GPU waits, the CPU works.
            gpu_util *= 1 - 0.6 * share
            cpu_util += 75 * share
        return Sample(
            gpu_util=round(gpu_util, 1),
            gpu_mem_mb=round(GPU_BASELINE_MB + vram + (KV_CACHE_MB if active else 0.0), 1),
            cpu_util=round(cpu_util, 1),
            ram_mb=round(RAM_BASELINE_MB + ram, 1),
        )
