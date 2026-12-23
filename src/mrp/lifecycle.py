"""Run status transitions and derivation of the experiment status."""

from __future__ import annotations

from collections.abc import Mapping

QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
PARTIALLY_FAILED = "partially_failed"

RUN_STATUSES = (QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED)
RUN_FINISHED = (SUCCEEDED, FAILED, CANCELLED)
EXPERIMENT_STATUSES = (QUEUED, RUNNING, SUCCEEDED, PARTIALLY_FAILED, FAILED, CANCELLED)
EXPERIMENT_FINISHED = (SUCCEEDED, PARTIALLY_FAILED, FAILED, CANCELLED)

ALLOWED_TRANSITIONS = frozenset(
    {
        (QUEUED, RUNNING),
        (QUEUED, CANCELLED),
        (RUNNING, SUCCEEDED),
        (RUNNING, FAILED),
        (RUNNING, CANCELLED),
        (RUNNING, QUEUED),  # retry
    }
)


class TransitionError(RuntimeError):
    """A run status change that the lifecycle does not allow."""


def check_transition(old: str, new: str) -> None:
    if (old, new) not in ALLOWED_TRANSITIONS:
        raise TransitionError(f"a run cannot go from {old!r} to {new!r}")


def experiment_status(counts: Mapping[str, int], cancel_requested: bool) -> str:
    """Status of an experiment from the number of its runs in each status."""
    queued = counts.get(QUEUED, 0)
    running = counts.get(RUNNING, 0)
    succeeded = counts.get(SUCCEEDED, 0)
    failed = counts.get(FAILED, 0)
    total = queued + running + succeeded + failed + counts.get(CANCELLED, 0)

    if running or (queued and queued < total):
        return RUNNING
    if queued:
        return QUEUED
    if cancel_requested:
        return CANCELLED
    if succeeded == total:
        return SUCCEEDED
    if succeeded and failed:
        return PARTIALLY_FAILED
    if failed and not succeeded:
        return FAILED
    return CANCELLED
