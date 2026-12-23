"""Builds the mode-specific adapters (backend, monitor, clock) and workers."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from mrp.backends.base import InferenceBackend
from mrp.backends.ollama import OllamaBackend
from mrp.backends.simulated import SimulatedBackend, SimulatedMachine
from mrp.clock import Clock, VirtualClock, WallClock
from mrp.config import Settings
from mrp.db import connect
from mrp.monitoring.base import ResourceMonitor
from mrp.monitoring.simulated import SimulatedMonitor
from mrp.monitoring.system import SystemMonitor
from mrp.repository import Repository
from mrp.worker import Worker, WorkerConfig, new_worker_id

log = logging.getLogger("mrp.runtime")


@dataclass
class Adapters:
    backend: InferenceBackend
    monitor: ResourceMonitor
    clock: Clock


def adapters(settings: Settings) -> Adapters:
    """New adapters for one worker loop. Demo loops each get their own simulated machine."""
    if settings.mode == "demo":
        machine = SimulatedMachine()
        return Adapters(
            SimulatedBackend(machine), SimulatedMonitor(machine), VirtualClock(settings.demo_speed)
        )
    return Adapters(
        OllamaBackend(settings.ollama_url), SystemMonitor(settings.gpu_index), WallClock()
    )


def probe_backend(settings: Settings) -> dict[str, Any]:
    """Server info of the mode's backend; raises when it does not answer."""
    if settings.mode == "demo":
        return SimulatedBackend().server_info()
    return OllamaBackend(settings.ollama_url, connect_timeout=2.0).server_info()


def worker_config(settings: Settings, worker_id: str | None = None) -> WorkerConfig:
    return WorkerConfig(
        mode=settings.mode,
        worker_id=worker_id or new_worker_id(),
        sample_interval=settings.sample_interval,
        retry_backoff_s=0.0 if settings.mode == "demo" else 5.0,
        baseline_settle_s=0.0 if settings.mode == "demo" else 1.0,
        server=settings.ollama_url if settings.mode == "real" else "simulator",
    )


def build_worker(settings: Settings, worker_id: str | None = None) -> Worker:
    a = adapters(settings)
    repo = Repository(connect(settings.db_path))
    return Worker(repo, a.backend, a.monitor, a.clock, worker_config(settings, worker_id))


def run_workers(
    settings: Settings,
    concurrency: int = 1,
    stop: threading.Event | None = None,
    *,
    exit_when_idle: bool = False,
) -> int:
    """Run `concurrency` worker loops in threads (one SQLite connection each)."""
    stop = stop or threading.Event()
    base = new_worker_id()
    counts: list[int] = [0] * concurrency
    errors: list[BaseException] = []

    def loop(i: int) -> None:
        try:
            worker = build_worker(settings, base if concurrency == 1 else f"{base}-{i + 1}")
            counts[i] = worker.run(stop, exit_when_idle=exit_when_idle)
        except BaseException as e:
            errors.append(e)
            log.exception("worker loop %d crashed", i + 1)
            stop.set()

    threads = [
        threading.Thread(target=loop, args=(i,), name=f"mrp-worker-{i + 1}", daemon=True)
        for i in range(concurrency)
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.2)
    except KeyboardInterrupt:
        stop.set()
        for t in threads:
            t.join(timeout=10)
    if errors:
        raise errors[0]
    return sum(counts)
