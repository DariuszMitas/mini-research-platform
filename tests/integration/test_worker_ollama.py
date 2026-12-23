"""Worker with the Ollama backend over a mock transport (real-mode code path)."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx

from mrp.backends.ollama import OllamaBackend
from mrp.clock import WallClock
from mrp.db import connect
from mrp.monitoring.base import ResourceMonitor, Sample
from mrp.repository import Repository
from mrp.service import submit_text
from mrp.worker import Worker, WorkerConfig

FIXTURES = Path(__file__).parent.parent / "fixtures" / "ollama"

SPEC = """
name: real-one
models: [mistral-small3.2]
prompts:
  - {id: arithmetic, text: "What is 17 * 23? Answer with the number only.",
     expect: {contains: "391"}}
parameters: {temperature: 0, seed: 42, max_tokens: 256, num_ctx: 4096, think: false}
"""


class StaticMonitor:
    gpu_available = True

    def __init__(self, gpu_util: float = 0.0) -> None:
        self.gpu_util = gpu_util

    def sample(self) -> Sample:
        return Sample(gpu_util=self.gpu_util, gpu_mem_mb=15000.0, cpu_util=5.0, ram_mb=8000.0)

    def info(self) -> dict[str, object]:
        return {}


def chunk(**fields: object) -> str:
    return json.dumps({"model": "mistral-small3.2", "created_at": "2026-12-21T00:00:00Z", **fields})


def make(db_path: Path, stream: str, ps: str | None = None, gpu_util: float = 0.0) -> Worker:
    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/generate":
            return httpx.Response(200, content=stream)
        if r.url.path == "/api/ps":
            return httpx.Response(200, content=ps or (FIXTURES / "ps.json").read_text())
        return httpx.Response(404, json={"error": "not found"})

    return Worker(
        Repository(connect(db_path)),
        OllamaBackend("http://ollama.test", transport=httpx.MockTransport(handler)),
        StaticMonitor(gpu_util),
        WallClock(),
        WorkerConfig(mode="real", worker_id="w", sample_interval=0.05),
    )


def test_metrics_from_a_real_run(db_path: Path, repo: Repository) -> None:
    stream = "\n".join(
        [
            chunk(response="391", done=False),
            chunk(response="", done=True, eval_count=128, eval_duration=2_000_000_000,
                  prompt_eval_count=34, prompt_eval_duration=100_000_000,
                  load_duration=48_000_000_000, total_duration=50_200_000_000),
        ]
    )  # fmt: skip
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    make(db_path, stream).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["status"] == "succeeded"
    assert run["gen_tps"] == 64.0 and run["prompt_tps"] == 340.0
    assert run["cold_start"] == 1 and run["load_ms"] == 48000.0
    assert run["check_result"] == "pass"
    # Placement from the recorded /api/ps: whole model in GPU memory.
    assert run["offload_share"] == 0 and run["model_vram_mb"] == run["model_size_mb"]
    assert run["warning"] is None


def test_check_uses_the_answer_not_the_reasoning(db_path: Path, repo: Repository) -> None:
    stream = "\n".join(
        [
            chunk(thinking="17 * 23 = 391", response="", done=False),
            chunk(response="I am not sure.", done=False),
            chunk(response="", done=True, eval_count=10, eval_duration=100_000_000),
        ]
    )
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    make(db_path, stream).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["reasoning"] == "17 * 23 = 391" and run["answer"] == "I am not sure."
    assert run["check_result"] == "fail"


def test_busy_gpu_and_foreign_model_warning(db_path: Path, repo: Repository) -> None:
    ps = json.dumps({"models": [{"name": "gemma3:27b", "size": 10, "size_vram": 10}]})
    stream = chunk(response="391", done=True, eval_count=1, eval_duration=1_000_000)
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    make(db_path, stream, ps=ps, gpu_util=35.0).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert "GPU utilisation was 35%" in run["warning"]
    assert "gemma3:27b" in run["warning"]


def test_foreign_model_warning_text(db_path: Path, repo: Repository) -> None:
    ps = json.dumps({"models": [{"name": "qwen3.5:27b", "size": 10, "size_vram": 10}]})
    stream = chunk(response="391", done=True, eval_count=1, eval_duration=1_000_000)
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    make(db_path, stream, ps=ps).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["warning"] == (
        "Measurements may include other workloads: other models were loaded: qwen3.5:27b."
    )


def test_offloaded_model_placement(db_path: Path, repo: Repository) -> None:
    gib = 1024**3
    ps = json.dumps(
        {"models": [{"name": "mistral-small3.2:latest", "size": 37 * gib, "size_vram": 22 * gib}]}
    )
    stream = chunk(response="391", done=True, eval_count=1, eval_duration=1_000_000)
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    make(db_path, stream, ps=ps).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["offload_share"] == round(15 / 37, 4)
    assert run["warning"] is None  # the experiment's own model is not foreign


class AveragingMonitor(StaticMonitor):
    """Like NVML: utilisation averaged over the last second, so it lingers after work."""

    def __init__(self) -> None:
        super().__init__()
        self.busy_at: float | None = None

    def sample(self) -> Sample:
        recent = self.busy_at is not None and time.monotonic() - self.busy_at < 1.0
        self.gpu_util = 90.0 if recent else 0.0
        return super().sample()


def back_to_back(db_path: Path, repo: Repository, settle_s: float) -> list[str | None]:
    monitor = AveragingMonitor()
    stream = chunk(response="391", done=True, eval_count=1, eval_duration=1_000_000)

    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/generate":
            monitor.busy_at = time.monotonic()  # the GPU works on this request
            return httpx.Response(200, content=stream)
        if r.url.path == "/api/ps":
            return httpx.Response(200, content=(FIXTURES / "ps.json").read_text())
        return httpx.Response(404, json={"error": "not found"})

    exp_id = submit_text(repo, SPEC + "repetitions: 2\n", mode="real").experiment_id
    Worker(
        Repository(connect(db_path)),
        OllamaBackend("http://ollama.test", transport=httpx.MockTransport(handler)),
        monitor,
        WallClock(),
        WorkerConfig(mode="real", worker_id="w", sample_interval=0.05, baseline_settle_s=settle_s),
    ).run(exit_when_idle=True)
    return [r["warning"] for r in repo.runs(exp_id)]


def test_back_to_back_runs_do_not_warn_about_their_own_load(
    db_path: Path, repo: Repository
) -> None:
    """R1 on the RTX 4090 flagged 68 of 72 runs on an idle GPU before the settle pause."""
    assert back_to_back(db_path, repo, settle_s=1.0) == [None, None]


def test_without_the_pause_the_previous_run_looks_like_another_workload(
    db_path: Path, repo: Repository
) -> None:
    first, second = back_to_back(db_path, repo, settle_s=0.0)
    assert first is None
    assert second is not None and "GPU utilisation was 90%" in second


def test_real_mode_worker_uses_the_settle_pause() -> None:
    from mrp.config import Settings
    from mrp.runtime import worker_config

    assert worker_config(Settings.from_env({"MRP_MODE": "real"})).baseline_settle_s == 1.0
    assert worker_config(Settings.from_env({"MRP_MODE": "demo"})).baseline_settle_s == 0.0


# ---- real-mode failures through the whole worker ----------------------------------------


def worker_for(
    db_path: Path,
    generate: Callable[[httpx.Request], httpx.Response],
    monitor: ResourceMonitor | None = None,
) -> tuple[Worker, list[tuple[str, str]]]:
    """A real-mode worker whose Ollama answers `/api/generate` with `generate`; records requests."""
    requests: list[tuple[str, str]] = []

    def handler(r: httpx.Request) -> httpx.Response:
        requests.append((r.method, r.url.path))
        if r.url.path == "/api/generate":
            return generate(r)
        name = {"/api/ps": "ps.json", "/api/tags": "tags.json", "/api/version": "version.json"}
        if r.url.path in name:
            return httpx.Response(200, content=(FIXTURES / name[r.url.path]).read_text())
        return httpx.Response(404, json={"error": "not found"})

    worker = Worker(
        Repository(connect(db_path)),
        OllamaBackend("http://ollama.test", transport=httpx.MockTransport(handler)),
        monitor or StaticMonitor(),
        WallClock(),
        WorkerConfig(mode="real", worker_id="w", sample_interval=0.05, retry_backoff_s=0.0),
    )
    return worker, requests


def recorded_error(name: str) -> Callable[[httpx.Request], httpx.Response]:
    recorded = json.loads((FIXTURES / name).read_text())
    return lambda r: httpx.Response(recorded["status"], json=recorded["body"])


def test_real_run_is_stopped_at_its_timeout(db_path: Path, repo: Repository) -> None:
    release = threading.Event()
    first = (FIXTURES / "generate_stream.ndjson").read_text().splitlines()[0] + "\n"

    def stalled(r: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            yield first.encode()
            release.wait(30)  # still generating, nothing more arrives

        return httpx.Response(200, content=body())

    exp_id = submit_text(repo, SPEC + "timeout_s: 1\nmax_attempts: 1\n", mode="real").experiment_id
    worker, _ = worker_for(db_path, stalled)
    t0 = time.monotonic()
    try:
        worker.run(exit_when_idle=True)
    finally:
        release.set()
    elapsed = time.monotonic() - t0
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["error_type"], run["attempt"]) == ("failed", "timeout", 1)
    assert 1000 <= run["duration_ms"] < 3500 and elapsed < 5  # stopped soon after timeout_s
    assert run["error_hint"].startswith("The run took longer than timeout_s (1 s).")


def test_missing_model_in_real_mode_is_not_downloaded(db_path: Path, repo: Repository) -> None:
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    worker, requests = worker_for(db_path, recorded_error("generate_not_found.json"))
    worker.run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["error_type"], run["attempt"]) == ("failed", "model_not_found", 1)
    assert "ollama pull mistral-small3.2" in run["error_hint"]
    assert [p for m, p in requests if m != "GET"] == ["/api/generate"]
    assert not any(word in p for _, p in requests for word in ("pull", "create", "delete", "copy"))


def test_out_of_memory_in_real_mode_is_not_retried(db_path: Path, repo: Repository) -> None:
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id  # max_attempts 2
    worker, requests = worker_for(db_path, recorded_error("generate_oom.json"))
    worker.run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["error_type"], run["attempt"]) == ("failed", "out_of_memory", 1)
    assert "smaller quantization" in run["error_hint"]
    assert requests.count(("POST", "/api/generate")) == 1
    assert "run.retry" not in [e["kind"] for e in repo.events(exp_id, run["id"])]


class NoNvml:
    gpu_available = False

    def sample(self) -> Sample:
        return Sample(gpu_util=None, gpu_mem_mb=None, cpu_util=5.0, ram_mb=8000.0)

    def info(self) -> dict[str, object]:
        return {}


def test_real_run_without_nvml_completes(db_path: Path, repo: Repository) -> None:
    stream = chunk(response="391", done=True, eval_count=1, eval_duration=1_000_000)
    exp_id = submit_text(repo, SPEC, mode="real").experiment_id
    worker, _ = worker_for(db_path, lambda r: httpx.Response(200, content=stream), NoNvml())
    worker.run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["status"] == "succeeded" and run["gpu_metrics"] == 0
    samples = repo.samples(run["id"])
    assert samples and all(s["gpu_util"] is None and s["gpu_mem_mb"] is None for s in samples)
    assert all(s["ram_mb"] == 8000.0 for s in samples)
    assert run["gpu_mem_peak_mb"] is None and run["ram_peak_mb"] == 8000.0
