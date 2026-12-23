"""Worker: claims runs from the queue and executes them one at a time.

Times stored in the database for leases (`heartbeat_at`, `not_before`) are wall-clock
epoch seconds, shared by all processes. Run durations, the run timeout and sample
offsets use the injected `Clock`, which is virtual in demo mode.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mrp import failures, fingerprint, lifecycle, scoring
from mrp.backends.base import (
    GenerationRequest,
    GenerationResult,
    InferenceBackend,
    InferenceError,
    LoadedModel,
    StopRequested,
    normalize_model_name,
)
from mrp.clock import Clock, Ticker
from mrp.db import utc_now
from mrp.monitoring.base import ResourceMonitor, Sample, summarize
from mrp.repository import ConflictError, Repository, Row

log = logging.getLogger("mrp.worker")

BUSY_GPU_UTIL = 10.0


@dataclass(frozen=True)
class WorkerConfig:
    mode: str
    worker_id: str
    sample_interval: float = 0.5
    heartbeat_s: float = 5.0
    lease_s: float = 30.0
    recover_every_s: float = 15.0
    retry_backoff_s: float = 5.0  # per attempt; 0 in demo mode (design decision 4)
    idle_poll_s: float = 0.5
    flush_s: float = 2.0  # samples of a running run are stored at least this often
    # Pause between the end of the previous run and the next baseline sample. NVML
    # averages GPU utilisation over up to 1 s, so without it the baseline sees the
    # worker's own previous run. Real mode uses 1.0; the simulated monitor needs none.
    baseline_settle_s: float = 0.0
    server: str | None = None


def new_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


class _Sampler:
    """Collects (offset ms, Sample) on the run's clock."""

    def __init__(self, monitor: ResourceMonitor, clock: Clock, start: float) -> None:
        self.samples: list[tuple[float, Sample]] = []
        self._monitor = monitor
        self._start = start
        self._lock = threading.Lock()
        self._ticker: Ticker | None = None
        self._clock = clock

    def start(self, interval: float) -> None:
        self._ticker = self._clock.start_ticker(interval, self._tick)

    def _tick(self, now: float) -> None:
        try:
            sample = self._monitor.sample()
        except Exception:  # a failing monitor must not fail the run
            log.exception("resource sample failed")
            return
        with self._lock:
            self.samples.append(((now - self._start) * 1000, sample))

    def since(self, index: int) -> list[tuple[float, Sample]]:
        with self._lock:
            return list(self.samples[index:])

    def stop(self) -> list[tuple[float, Sample]]:
        """Stop sampling and take a last sample, so a short run still has a summary."""
        if self._ticker is not None:
            self._ticker.stop()
        end = self._clock.now()
        with self._lock:
            last = self.samples[-1][0] if self.samples else -1.0
        if (end - self._start) * 1000 > last:
            self._tick(end)
        with self._lock:
            return list(self.samples)


class Worker:
    def __init__(
        self,
        repo: Repository,
        backend: InferenceBackend,
        monitor: ResourceMonitor,
        clock: Clock,
        config: WorkerConfig,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.repo = repo
        self.backend = backend
        self.monitor = monitor
        self.clock = clock
        self.cfg = config
        self.wall = wall
        self._last_heartbeat = 0.0
        self._last_recovery = float("-inf")
        self._models_cache: dict[int, list[str]] = {}
        self._last_run_end: float | None = None  # clock time

    @property
    def id(self) -> str:
        return self.cfg.worker_id

    # ---- loop --------------------------------------------------------------

    def run(self, stop: threading.Event | None = None, *, exit_when_idle: bool = False) -> int:
        """Process runs until `stop` is set, or until the queue is empty if `exit_when_idle`.

        Returns the number of runs this worker executed.
        """
        stop = stop or threading.Event()
        self.repo.register_worker(self.id, socket.gethostname(), os.getpid(), self.wall())
        log.info("worker %s started (%s mode)", self.id, self.cfg.mode)
        done = 0
        try:
            while not stop.is_set():
                self.maybe_recover()
                if self.run_once():
                    done += 1
                    continue
                if exit_when_idle and self._queue_drained():
                    break
                self.repo.heartbeat(self.id, None, self.wall())
                stop.wait(self.cfg.idle_poll_s)
        finally:
            self.repo.unregister_worker(self.id)
            log.info("worker %s stopped after %d runs", self.id, done)
        return done

    def _queue_drained(self) -> bool:
        return self.repo.count_runs(lifecycle.QUEUED) == 0 and (
            self.repo.count_runs(lifecycle.RUNNING) == 0
        )

    def maybe_recover(self, force: bool = False) -> list[int]:
        now = self.wall()
        if not force and now - self._last_recovery < self.cfg.recover_every_s:
            return []
        self._last_recovery = now
        retry_at = now + self.cfg.retry_backoff_s
        recovered = self.repo.recover_stale_runs(
            now,
            self.cfg.lease_s,
            failures.hint(failures.WORKER_LOST, model="", mode=self.cfg.mode),
            retry_at=retry_at if self.cfg.retry_backoff_s else 0.0,
        )
        for run_id in recovered:
            log.warning("run %d recovered from a lost worker", run_id)
        return recovered

    def run_once(self) -> bool:
        run = self.repo.claim_run(self.id, self.wall(), self.cfg.mode)
        if run is None:
            return False
        self._last_heartbeat = self.wall()
        try:
            self._ensure_fingerprint(run["experiment_id"])
            self.execute(run)
        finally:
            self.repo.set_worker_idle(self.id)
        return True

    # ---- one run -----------------------------------------------------------

    def _experiment_models(self, exp_id: int) -> list[str]:
        if exp_id not in self._models_cache:
            exp = self.repo.get_experiment(exp_id)
            self._models_cache[exp_id] = list(json.loads(exp["config_json"])["models"])
        return self._models_cache[exp_id]

    def _ensure_fingerprint(self, exp_id: int) -> None:
        if self.repo.get_experiment(exp_id)["fingerprint_json"]:
            return
        fp = fingerprint.capture(
            mode=self.cfg.mode,
            models=self._experiment_models(exp_id),
            backend=self.backend,
            monitor=self.monitor,
            server_url=self.cfg.server,
        )
        self.repo.set_fingerprint(exp_id, fp)

    def _loaded_models(self) -> list[LoadedModel] | None:
        try:
            return self.backend.loaded_models()
        except Exception:
            log.warning("could not list loaded models", exc_info=True)
            return None

    def execute(self, run: Row) -> None:
        run_id, attempt, exp_id = run["id"], run["attempt"], run["experiment_id"]
        clock = self.clock

        # Baseline sample and foreign models before the run.
        if self._last_run_end is not None and self.cfg.baseline_settle_s > 0:
            wait = self.cfg.baseline_settle_s - (clock.now() - self._last_run_end)
            if wait > 0:
                clock.sleep(wait)
        start = clock.now()
        try:
            baseline: Sample | None = self.monitor.sample()
        except Exception:
            log.exception("baseline sample failed")
            baseline = None
        warning = self._busy_warning(baseline, self._loaded_models(), exp_id)
        if baseline is not None:
            self.repo.insert_samples(run_id, attempt, [(0.0, True, baseline)])

        sampler = _Sampler(self.monitor, clock, start)
        sampler.start(self.cfg.sample_interval)
        first_token: list[float] = []
        flushed = [0]  # samples already stored
        last_flush = [self.wall()]

        def on_token() -> None:
            if not first_token:
                first_token.append(clock.now())

        def should_stop() -> str | None:
            now_wall = self.wall()
            # Renew at half the interval: checks come at least once per second, so the
            # gap between heartbeats stays below `heartbeat_s`.
            if now_wall - self._last_heartbeat >= self.cfg.heartbeat_s / 2:
                self.repo.heartbeat(self.id, run_id, now_wall)
                self._last_heartbeat = now_wall
            if now_wall - last_flush[0] >= self.cfg.flush_s:
                # Samples so far, for the live view of a running experiment.
                new = sampler.since(flushed[0])
                if new:
                    self.repo.insert_samples(run_id, attempt, [(t, False, s) for t, s in new])
                    flushed[0] += len(new)
                last_flush[0] = now_wall
            if self.repo.is_cancel_requested(exp_id):
                return "cancelled"
            if clock.now() - start >= run["timeout_s"]:
                return "timeout"
            return None

        request = GenerationRequest(
            model=run["model"],
            prompt_id=run["prompt_id"],
            prompt=run["prompt_text"],
            system=run["system_prompt"],
            params=json.loads(run["params_json"]),
            attempt=attempt,
        )
        result: GenerationResult | None = None
        error: tuple[str, str, str | None] | None = None  # type, message, trace
        cancelled = False
        try:
            result = self.backend.generate(
                request, clock=clock, on_token=on_token, should_stop=should_stop
            )
        except StopRequested as stop:
            if stop.reason == "cancelled":
                cancelled = True
            else:
                limit = run["timeout_s"]
                error = (failures.TIMEOUT, f"no complete answer within timeout_s ({limit} s)", None)
        except InferenceError as e:
            error = (e.error_type, e.message, None)
        except Exception as e:
            error = (failures.INTERNAL_ERROR, f"{type(e).__name__}: {e}", traceback.format_exc())
        finally:
            samples = sampler.stop()
        end = clock.now()
        self._last_run_end = end

        summary = summarize([s for _, s in samples])
        fields: dict[str, Any] = {
            "finished_at": utc_now(),
            "duration_ms": round((end - start) * 1000, 3),
            "gpu_metrics": int(self.monitor.gpu_available),
            "gpu_mem_peak_mb": summary.gpu_mem_peak_mb,
            "gpu_util_mean": summary.gpu_util_mean,
            "ram_peak_mb": summary.ram_peak_mb,
            "cpu_mean": summary.cpu_mean,
            "warning": warning,
            "ttft_ms": round((first_token[0] - start) * 1000, 3) if first_token else None,
        }
        stored = [(t, False, s) for t, s in samples[flushed[0] :]]

        try:
            with self.repo.tx():
                self.repo.insert_samples(run_id, attempt, stored)
                if result is not None:
                    self._finish_succeeded(run, result, fields)
                elif cancelled:
                    self.repo.transition_run(
                        run_id,
                        lifecycle.CANCELLED,
                        kind="run.cancelled",
                        message=f"cancelled during attempt {attempt}",
                        fields=fields,
                        expected_status=lifecycle.RUNNING,
                        expected_worker=self.id,
                    )
                else:
                    assert error is not None
                    self._finish_failed(run, error, fields)
        except ConflictError as e:
            # Our lease was taken over (we were presumed lost); the result is discarded.
            log.warning("result of run %d discarded: %s", run_id, e)

    def _available_models(self) -> list[str] | None:
        try:
            return self.backend.available_models()
        except Exception:
            log.warning("could not list available models", exc_info=True)
            return None

    def _busy_warning(
        self, baseline: Sample | None, loaded: list[LoadedModel] | None, exp_id: int
    ) -> str | None:
        reasons = []
        if baseline is not None and (baseline.gpu_util or 0) >= BUSY_GPU_UTIL:
            reasons.append(f"GPU utilisation was {baseline.gpu_util:.0f}% before the run")
        if loaded:
            ours = {normalize_model_name(m) for m in self._experiment_models(exp_id)}
            foreign = sorted(m.name for m in loaded if normalize_model_name(m.name) not in ours)
            if foreign:
                reasons.append(f"other models were loaded: {', '.join(foreign)}")
        if not reasons:
            return None
        return "Measurements may include other workloads: " + "; ".join(reasons) + "."

    def _placement(self, model: str) -> dict[str, Any]:
        for m in self._loaded_models() or []:
            if normalize_model_name(m.name) == normalize_model_name(model) and m.size_mb:
                share = max(0.0, (m.size_mb - m.vram_mb) / m.size_mb)
                return {
                    "model_size_mb": round(m.size_mb, 1),
                    "model_vram_mb": round(m.vram_mb, 1),
                    "offload_share": round(share, 4),
                }
        return {}

    def _finish_succeeded(self, run: Row, result: GenerationResult, fields: dict[str, Any]) -> None:
        def per_second(tokens: int | None, ms: float | None) -> float | None:
            if not tokens or not ms:
                return None
            return round(tokens / (ms / 1000), 2)

        fields |= {
            "answer": result.answer,
            "reasoning": result.reasoning,
            "check_result": scoring.check(run["expect_json"], result.answer),
            "load_ms": result.load_ms,
            "prompt_tokens": result.prompt_tokens,
            "gen_tokens": result.gen_tokens,
            "gen_tps": per_second(result.gen_tokens, result.eval_ms),
            "prompt_tps": per_second(result.prompt_tokens, result.prompt_eval_ms),
            "cold_start": None
            if (cold := scoring.is_cold_start(result.load_ms)) is None
            else int(cold),
            "error_type": None,
            "error_message": None,
            "error_hint": None,
            "error_trace": None,
            **self._placement(run["model"]),
        }
        self.repo.transition_run(
            run["id"],
            lifecycle.SUCCEEDED,
            kind="run.succeeded",
            message=f"succeeded on attempt {run['attempt']}",
            fields=fields,
            expected_status=lifecycle.RUNNING,
            expected_worker=self.id,
        )

    def _finish_failed(
        self, run: Row, error: tuple[str, str, str | None], fields: dict[str, Any]
    ) -> None:
        error_type, message, trace = error
        attempt = run["attempt"]
        if failures.is_retryable(error_type) and attempt < run["max_attempts"]:
            backoff = self.cfg.retry_backoff_s * attempt
            self.repo.retry_run(
                run["id"],
                error_type=error_type,
                reason=message,
                not_before=self.wall() + backoff if backoff else 0.0,
                finish_fields=fields,
                data={"error_message": message},
                expected_worker=self.id,
            )
            return
        available = self._available_models() if error_type == failures.MODEL_NOT_FOUND else None
        fields |= {
            "error_type": error_type,
            "error_message": message,
            "error_hint": failures.hint(
                error_type,
                model=run["model"],
                mode=self.cfg.mode,
                timeout_s=run["timeout_s"],
                server=self.cfg.server,
                available_models=available,
            ),
            "error_trace": trace,
            **self._placement(run["model"]),
        }
        self.repo.transition_run(
            run["id"],
            lifecycle.FAILED,
            kind="run.failed",
            message=f"failed: {error_type} on attempt {attempt} ({message})",
            fields=fields,
            data={"error_type": error_type, "attempt": attempt},
            expected_status=lifecycle.RUNNING,
            expected_worker=self.id,
        )
