"""Heartbeats, the workers table and recovery of runs from a lost worker."""

from pathlib import Path

from mrp import lifecycle
from mrp.repository import Repository
from tests.conftest import demo_worker, submit

ONE = """
name: lease
models: [sim/small-8b]
prompts: [{id: arithmetic, text: "What is 17 * 23?", expect: {contains: "391"}}]
parameters: {temperature: 0, seed: 42}
max_attempts: 2
"""


def kill_worker_during_run(repo: Repository, exp_id: int, at: float) -> int:
    """A worker claims the run at wall time `at` and then dies without a trace."""
    repo.register_worker("dead", "host", 1, at)
    run = repo.claim_run("dead", at)
    assert run is not None and run["experiment_id"] == exp_id
    return int(run["id"])


def test_lost_run_is_requeued_and_finished_by_a_new_worker(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, ONE)
    run_id = kill_worker_during_run(repo, exp_id, at=1000.0)

    worker = demo_worker(db_path, "new")
    worker.wall = lambda: 1031.0
    worker.run(exit_when_idle=True)

    run = repo.get_run(run_id)
    assert (run["status"], run["attempt"], run["worker_id"]) == ("succeeded", 2, "new")
    events = repo.events(exp_id, run_id)
    assert [e["kind"] for e in events] == [
        "run.queued", "run.running", "run.retry", "run.running", "run.succeeded",
    ]  # fmt: skip
    assert "worker_lost" in events[2]["message"] and "attempt 1" in events[2]["message"]
    assert "dead" in events[2]["message"]
    assert [w["id"] for w in repo.workers()] == []  # dead worker removed, new one unregistered


def test_lost_run_of_a_cancelled_experiment_is_cancelled(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, ONE)
    run_id = kill_worker_during_run(repo, exp_id, at=1000.0)
    repo.request_cancel(exp_id)

    worker = demo_worker(db_path, "new")
    worker.wall = lambda: 1031.0
    worker.run(exit_when_idle=True)

    run = repo.get_run(run_id)
    assert (run["status"], run["attempt"]) == ("cancelled", 1)
    assert repo.get_experiment(exp_id)["status"] == "cancelled"
    last = repo.events(exp_id, run_id)[-1]
    assert last["kind"] == "run.cancelled" and "worker_lost" in last["message"]


def test_recent_heartbeat_is_not_recovered(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, ONE)
    run_id = kill_worker_during_run(repo, exp_id, at=1000.0)
    worker = demo_worker(db_path, "new")
    worker.wall = lambda: 1029.0
    assert worker.maybe_recover(force=True) == []
    assert repo.get_run(run_id)["status"] == lifecycle.RUNNING


def test_lost_run_without_attempts_left_fails(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, ONE.replace("max_attempts: 2", "max_attempts: 1"))
    run_id = kill_worker_during_run(repo, exp_id, at=1000.0)
    worker = demo_worker(db_path, "new")
    worker.wall = lambda: 1031.0
    assert worker.maybe_recover(force=True) == [run_id]
    run = repo.get_run(run_id)
    assert (run["status"], run["error_type"]) == ("failed", "worker_lost")
    assert "mrp worker" in run["error_hint"]


def test_result_of_a_presumed_lost_worker_is_discarded(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, ONE)
    slow = demo_worker(db_path, "slow")
    slow.wall = lambda: 1000.0
    run = slow.repo.claim_run("slow", 1000.0)
    assert run is not None
    # Meanwhile another worker presumes it lost and takes the run over.
    other = demo_worker(db_path, "other")
    other.wall = lambda: 1031.0
    other.run(exit_when_idle=True)
    assert repo.get_run(run["id"])["worker_id"] == "other"
    # The slow worker finishes late; its result must not overwrite the new one.
    slow.execute(run)
    after = repo.get_run(run["id"])
    assert (after["status"], after["attempt"], after["worker_id"]) == ("succeeded", 2, "other")
    assert [e["kind"] for e in repo.events(exp_id, run["id"])].count("run.succeeded") == 1


def test_heartbeat_every_five_seconds_during_a_run(db_path: Path, repo: Repository) -> None:
    submit(repo, ONE.replace("sim/small-8b", "sim/stalled-8b") + "timeout_s: 40\n")
    worker = demo_worker(db_path)
    worker.wall = lambda: 1000.0 + worker.clock.now()  # wall time follows the simulation
    beats: list[float] = []
    original = worker.repo.heartbeat

    def spy(worker_id: str, run_id: int | None, now: float) -> None:
        if run_id is not None:
            beats.append(now)
        original(worker_id, run_id, now)

    worker.repo.heartbeat = spy  # type: ignore[method-assign]
    assert worker.run_once()
    gaps = [b - a for a, b in zip([1000.0, *beats], beats, strict=False)]
    assert len(beats) >= 7 and max(gaps) < 5.0  # the spec: at least every 5 seconds


def test_worker_heartbeat_stays_fresh_through_many_short_runs(
    db_path: Path, repo: Repository
) -> None:
    """Runs shorter than the renewal interval must still keep the worker's own row fresh."""
    exp_id = submit(repo, ONE.replace("max_attempts: 2", "max_attempts: 2\nrepetitions: 20"))
    worker = demo_worker(db_path)
    clock = [1000.0]

    def wall() -> float:
        clock[0] += 0.4  # every look at the clock is 0.4 s later; each run takes about 1 s
        return clock[0]

    worker.wall = wall  # type: ignore[method-assign]
    worker.repo.register_worker(worker.id, "host", 1, 1000.0)
    ages: list[float] = []
    original = worker.repo.claim_run

    def spy(worker_id: str, now: float, mode: str | None = None):  # type: ignore[no-untyped-def]
        (row,) = [w for w in repo.workers() if w["id"] == worker_id]
        ages.append(now - row["heartbeat_at"])
        return original(worker_id, now, mode)

    worker.repo.claim_run = spy  # type: ignore[method-assign]
    while worker.run_once():
        pass
    assert len(repo.runs(exp_id)) == 20 and len(ages) == 21
    assert max(ages) < 5.0  # the spec: renewed at least every 5 seconds
