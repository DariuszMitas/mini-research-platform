"""Run lifecycle and experiment status (`experiment-execution`)."""

import pytest

from mrp import lifecycle as lc
from mrp.repository import Repository
from mrp.spec import load_experiment

SPEC = """
name: lc
models: [sim/small-8b]
prompts:
  - {id: a, text: t}
  - {id: b, text: t}
"""


@pytest.mark.parametrize(
    ("old", "new"),
    sorted(lc.ALLOWED_TRANSITIONS),
)
def test_allowed_transitions(old: str, new: str) -> None:
    lc.check_transition(old, new)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (lc.SUCCEEDED, lc.RUNNING),
        (lc.FAILED, lc.QUEUED),
        (lc.CANCELLED, lc.RUNNING),
        (lc.QUEUED, lc.SUCCEEDED),
        (lc.QUEUED, lc.FAILED),
    ],
)
def test_refused_transitions(old: str, new: str) -> None:
    with pytest.raises(lc.TransitionError):
        lc.check_transition(old, new)


@pytest.mark.parametrize(
    ("counts", "cancel", "expected"),
    [
        ({"queued": 18}, False, lc.QUEUED),
        ({"queued": 17, "running": 1}, False, lc.RUNNING),
        ({"queued": 10, "succeeded": 8}, False, lc.RUNNING),
        ({"succeeded": 18}, False, lc.SUCCEEDED),
        ({"succeeded": 17, "failed": 1}, False, lc.PARTIALLY_FAILED),
        ({"failed": 18}, False, lc.FAILED),
        ({"cancelled": 10, "succeeded": 8}, True, lc.CANCELLED),
        ({"running": 1, "cancelled": 10}, True, lc.RUNNING),
        ({"cancelled": 18}, True, lc.CANCELLED),
    ],
)
def test_experiment_status(counts: dict[str, int], cancel: bool, expected: str) -> None:
    assert lc.experiment_status(counts, cancel) == expected


def test_finished_run_cannot_restart(repo: Repository) -> None:
    exp_id = repo.create_experiment(load_experiment(SPEC), mode="demo")
    run = repo.runs(exp_id)[0]
    repo.transition_run(run["id"], lc.RUNNING, kind="run.running", message="running (attempt 1)")
    repo.transition_run(run["id"], lc.SUCCEEDED, kind="run.succeeded", message="succeeded")
    with pytest.raises(lc.TransitionError):
        repo.transition_run(run["id"], lc.RUNNING, kind="run.running", message="again")
    assert repo.get_run(run["id"])["status"] == lc.SUCCEEDED


def test_every_change_is_an_event_and_updates_the_experiment(repo: Repository) -> None:
    exp_id = repo.create_experiment(load_experiment(SPEC), mode="demo")
    first, second = (r["id"] for r in repo.runs(exp_id))
    repo.transition_run(first, lc.RUNNING, kind="run.running", message="running (attempt 1)")
    assert repo.get_experiment(exp_id)["status"] == lc.RUNNING
    assert repo.get_experiment(exp_id)["started_at"] is not None
    repo.transition_run(first, lc.SUCCEEDED, kind="run.succeeded", message="succeeded")
    repo.transition_run(second, lc.RUNNING, kind="run.running", message="running (attempt 1)")
    repo.transition_run(second, lc.FAILED, kind="run.failed", message="failed: timeout")
    exp = repo.get_experiment(exp_id)
    assert exp["status"] == lc.PARTIALLY_FAILED
    assert exp["finished_at"] is not None
    kinds = [e["kind"] for e in repo.events(exp_id) if e["run_id"] is None]
    assert kinds == ["experiment.submitted", "experiment.status", "experiment.status"]
    assert [e["message"] for e in repo.events(exp_id, first)] == [
        "queued",
        "running (attempt 1)",
        "succeeded",
    ]
    timestamps = [e["ts"] for e in repo.events(exp_id)]
    assert timestamps == sorted(timestamps)
    assert all(t.endswith("Z") for t in timestamps)
