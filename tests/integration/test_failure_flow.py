"""Retry, timeout, permanent errors and cancellation through the worker (demo mode)."""

import threading
import time
from pathlib import Path

import pytest

from mrp import lifecycle
from mrp.backends.base import GenerationRequest, InferenceError
from mrp.repository import ConflictError, Repository
from tests.conftest import demo_worker, submit


def one(model: str, timeout_s: int = 60, max_attempts: int = 2, reps: int = 1) -> str:
    return f"""
name: one-{model.replace("/", "-")}
models: [{model}]
prompts:
  - {{id: arithmetic, text: "What is 17 * 23?", expect: {{contains: "391"}}}}
parameters: {{temperature: 0, seed: 42}}
repetitions: {reps}
timeout_s: {timeout_s}
max_attempts: {max_attempts}
"""


def run_events(repo: Repository, run_id: int) -> list[str]:
    return [e["message"] for e in repo.events(0, run_id)]


def test_flaky_model_retries_and_succeeds(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/flaky-8b"))
    demo_worker(db_path).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["status"] == lifecycle.SUCCEEDED and run["attempt"] == 2
    assert run["error_type"] is None
    events = repo.events(exp_id, run["id"])
    assert [e["kind"] for e in events] == [
        "run.queued", "run.running", "run.retry", "run.running", "run.succeeded",
    ]  # fmt: skip
    assert events[1]["message"] == "running (attempt 1)"
    assert "backend_unavailable" in events[2]["message"]
    assert events[3]["message"] == "running (attempt 2)"
    assert repo.get_experiment(exp_id)["status"] == lifecycle.SUCCEEDED
    # Samples of both attempts are kept.
    assert repo.samples(run["id"], attempt=1) and repo.samples(run["id"], attempt=2)


def test_missing_model_fails_without_retry(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/missing"))
    demo_worker(db_path).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert run["status"] == lifecycle.FAILED and run["attempt"] == 1
    assert run["error_type"] == "model_not_found"
    assert "sim/missing" in run["error_hint"] and "sim/small-8b" in run["error_hint"]
    assert repo.get_experiment(exp_id)["status"] == lifecycle.FAILED


def test_too_large_model_is_out_of_memory_without_retry(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/huge-120b"))
    demo_worker(db_path).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["attempt"], run["error_type"]) == ("failed", 1, "out_of_memory")
    assert "smaller quantization" in run["error_hint"]
    assert repo.samples(run["id"])  # memory chart up to the failure


def test_stalled_model_times_out_twice(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/stalled-8b", timeout_s=10))
    worker = demo_worker(db_path)
    worker.run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["attempt"], run["error_type"]) == ("failed", 2, "timeout")
    assert 10_000 <= run["duration_ms"] < 10_300
    assert "timeout_s" in run["error_hint"]
    kinds = [e["kind"] for e in repo.events(exp_id, run["id"])]
    assert kinds == ["run.queued", "run.running", "run.retry", "run.running", "run.failed"]
    retry = repo.events(exp_id, run["id"])[2]["message"]
    assert "timeout" in retry and "attempt 1" in retry


def test_unexpected_exception_is_internal_error(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/small-8b"))
    worker = demo_worker(db_path)

    def boom(request: GenerationRequest, **kw):  # type: ignore[no-untyped-def]
        raise KeyError("eval_count")

    worker.backend.generate = boom  # type: ignore[method-assign]
    worker.run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    assert (run["status"], run["attempt"], run["error_type"]) == ("failed", 1, "internal_error")
    assert "KeyError" in run["error_trace"]


def test_retry_waits_for_backoff_in_real_mode(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/flaky-8b"))
    now = [1000.0]
    worker = demo_worker(db_path, retry_backoff_s=5.0)
    worker.wall = lambda: now[0]
    assert worker.run_once()
    (run,) = repo.runs(exp_id)
    assert run["status"] == lifecycle.QUEUED and run["not_before"] == 1005.0
    assert not worker.run_once()  # not claimable yet
    now[0] = 1005.0
    assert worker.run_once()
    assert repo.runs(exp_id)[0]["status"] == lifecycle.SUCCEEDED


def test_failure_investigation_example(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, Path("examples/demo/failure-investigation.yaml").read_text())
    demo_worker(db_path).run(exit_when_idle=True)
    assert repo.get_experiment(exp_id)["status"] == lifecycle.PARTIALLY_FAILED
    outcome = {(r["model"], r["status"], r["error_type"], r["attempt"]) for r in repo.runs(exp_id)}
    assert outcome == {
        ("sim/flaky-8b", "succeeded", None, 2),
        ("sim/stalled-8b", "failed", "timeout", 2),
        ("sim/huge-120b", "failed", "out_of_memory", 1),
        ("sim/missing", "failed", "model_not_found", 1),
    }


def test_cancel_running_experiment(db_path: Path, repo: Repository) -> None:
    # 11 runs on a stalled model: one running, ten queued; each would take 30 s of wall time.
    exp_id = submit(repo, one("sim/stalled-8b", timeout_s=600, reps=11))
    worker = demo_worker(db_path, speed=0.05)
    thread = threading.Thread(target=worker.run, kwargs={"exit_when_idle": True})
    thread.start()
    deadline = time.monotonic() + 5
    while repo.count_runs(lifecycle.RUNNING) == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert repo.run_counts(exp_id) == {"running": 1, "queued": 10}

    t0 = time.monotonic()
    assert repo.request_cancel(exp_id) == 10
    assert repo.run_counts(exp_id) == {"running": 1, "cancelled": 10}
    while repo.count_runs(lifecycle.RUNNING) and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    assert time.monotonic() - t0 < 5
    thread.join(timeout=5)
    assert repo.run_counts(exp_id) == {"cancelled": 11}
    assert repo.get_experiment(exp_id)["status"] == lifecycle.CANCELLED


def test_attempt_failing_after_the_cancellation_is_not_retried(
    db_path: Path, repo: Repository
) -> None:
    exp_id = submit(repo, one("sim/small-8b", reps=3))
    worker = demo_worker(db_path)

    def fails_after_cancel(request: GenerationRequest, **kw):  # type: ignore[no-untyped-def]
        # The user cancels while the backend is answering; then the backend drops out.
        repo.request_cancel(exp_id)
        raise InferenceError("backend_unavailable", "connection reset")

    worker.backend.generate = fails_after_cancel  # type: ignore[method-assign]
    worker.run(exit_when_idle=True)
    first, *rest = repo.runs(exp_id)
    assert (first["status"], first["attempt"]) == ("cancelled", 1)
    assert first["finished_at"] is not None
    assert [r["status"] for r in rest] == ["cancelled", "cancelled"]
    assert repo.get_experiment(exp_id)["status"] == "cancelled"
    kinds = [e["kind"] for e in repo.events(exp_id, first["id"])]
    assert kinds == ["run.queued", "run.running", "run.cancelled"]
    assert "backend_unavailable" in repo.events(exp_id, first["id"])[-1]["message"]


def test_cancel_finished_experiment_is_refused(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, one("sim/small-8b"))
    demo_worker(db_path).run(exit_when_idle=True)
    with pytest.raises(ConflictError):
        repo.request_cancel(exp_id)


def test_cancel_queued_experiment(repo: Repository) -> None:
    exp_id = submit(repo, one("sim/small-8b", reps=3))
    assert repo.request_cancel(exp_id) == 3
    assert repo.get_experiment(exp_id)["status"] == lifecycle.CANCELLED
