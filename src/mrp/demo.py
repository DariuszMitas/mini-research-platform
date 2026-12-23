"""The demonstration scenario: D1-D3 from `examples/demo/` and D4, a rerun of D1.

`mrp demo` deletes and recreates only the demo database, submits the four experiments
and either serves the dashboard with a worker or (`--no-serve`) executes them, prints a
summary and checks the expected outcome.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from mrp import lifecycle, service
from mrp.config import Settings
from mrp.repository import Repository

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
DEMO_FILES = ("model-comparison", "temperature-sweep", "failure-investigation")


class DemoError(RuntimeError):
    """The demo cannot run here."""


def demo_dir() -> Path:
    folder = EXAMPLES_DIR / "demo"
    if not folder.is_dir():
        raise DemoError(f"demo experiments not found in {folder}; run from a clone of the repo")
    return folder


def _foreign_experiments(path: Path) -> int:
    """Experiments of another mode in an existing database file (0 if none or no schema)."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT count(*) FROM experiments WHERE mode != 'demo'").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return 0
    return int(row[0])


def reset(settings: Settings) -> None:
    """Delete the demo database. Refuses in real mode and for a file with real data."""
    if settings.mode != "demo":
        raise DemoError("the demo runs only in demo mode (MRP_MODE=demo)")
    path = settings.db_path
    if path.exists():
        foreign = _foreign_experiments(path)
        if foreign:
            raise DemoError(
                f"{path} holds {foreign} experiments of another mode; the demo will not delete it"
            )
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def submit_all(repo: Repository) -> list[int]:
    """Submit D1-D3 unchanged and D4 as a rerun of D1; return their ids in order."""
    folder = demo_dir()
    ids = [
        service.submit_text(
            repo, (folder / f"{name}.yaml").read_text(encoding="utf-8"), mode="demo"
        ).experiment_id
        for name in DEMO_FILES
    ]
    ids.append(service.rerun(repo, ids[0], mode="demo").experiment_id)
    return ids


@dataclass(frozen=True)
class Expected:
    name: str
    runs: int
    status: str


EXPECTED = (
    Expected("model-comparison", 72, lifecycle.SUCCEEDED),
    Expected("temperature-sweep", 54, lifecycle.SUCCEEDED),
    Expected("failure-investigation", 8, lifecycle.PARTIALLY_FAILED),
    Expected("model-comparison", 72, lifecycle.SUCCEEDED),
)

# D3: model -> (status, attempt, error type of the run, error type of a retried attempt)
EXPECTED_D3 = {
    "sim/flaky-8b": (lifecycle.SUCCEEDED, 2, None, "backend_unavailable"),
    "sim/stalled-8b": (lifecycle.FAILED, 2, "timeout", "timeout"),
    "sim/huge-120b": (lifecycle.FAILED, 1, "out_of_memory", None),
    "sim/missing": (lifecycle.FAILED, 1, "model_not_found", None),
}


def check(repo: Repository, ids: list[int]) -> list[str]:
    """Differences from the expected demo outcome; empty when everything matches."""
    problems = []
    if len(ids) != len(EXPECTED):
        return [f"expected {len(EXPECTED)} experiments, found {len(ids)}"]
    for label, exp_id, want in zip(("D1", "D2", "D3", "D4"), ids, EXPECTED, strict=True):
        exp = repo.get_experiment(exp_id)
        if exp["name"] != want.name or exp["run_total"] != want.runs:
            problems.append(f"{label}: {exp['name']} with {exp['run_total']} runs")
        if exp["status"] != want.status:
            problems.append(f"{label}: status {exp['status']}, expected {want.status}")
    if repo.get_experiment(ids[3])["parent_id"] != ids[0]:
        problems.append("D4 is not a rerun of D1")
    for run in repo.runs(ids[2]):
        status, attempt, error_type, retried = EXPECTED_D3.get(run["model"], (None,) * 4)
        got = (run["status"], run["attempt"], run["error_type"])
        if got != (status, attempt, error_type):
            problems.append(
                f"D3 run {run['id']} ({run['model']}, {run['prompt_id']}): "
                f"{got[0]} on attempt {got[1]} with {got[2]}, "
                f"expected {status} on attempt {attempt} with {error_type}"
            )
        retries = [e for e in repo.events(ids[2], run["id"]) if e["kind"] == "run.retry"]
        got_retry = json.loads(retries[0]["data_json"])["error_type"] if retries else None
        if got_retry != retried or len(retries) > 1:
            problems.append(
                f"D3 run {run['id']} ({run['model']}): retried after {got_retry} "
                f"{len(retries)} times, expected {retried or 'no retry'}"
            )
    return problems
