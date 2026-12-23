from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mrp.api import create_app
from mrp.backends.simulated import SimulatedBackend, SimulatedMachine
from mrp.clock import VirtualClock
from mrp.config import Settings
from mrp.db import connect
from mrp.monitoring.simulated import SimulatedMonitor
from mrp.repository import Repository
from mrp.service import submit_text
from mrp.worker import Worker, WorkerConfig


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test.db"


@pytest.fixture
def repo(db_path: Path) -> Iterator[Repository]:
    conn = connect(db_path)
    yield Repository(conn)
    conn.close()


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the CLI at a temporary data directory in demo mode."""
    monkeypatch.setenv("MRP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MRP_MODE", "demo")
    monkeypatch.setenv("MRP_DEMO_SPEED", "0")
    monkeypatch.delenv("MRP_DB", raising=False)
    return tmp_path / "data"


def demo_worker(
    db_path: Path, worker_id: str = "w1", speed: float = 0.0, **config: object
) -> "Worker":
    """A demo-mode worker with its own connection, simulated machine and virtual clock."""
    machine = SimulatedMachine()
    return Worker(
        Repository(connect(db_path)),
        SimulatedBackend(machine),
        SimulatedMonitor(machine),
        VirtualClock(speed),
        WorkerConfig(**{"mode": "demo", "worker_id": worker_id, "retry_backoff_s": 0.0, **config}),  # type: ignore[arg-type]
    )


def submit(repo: Repository, text: str) -> int:
    return submit_text(repo, text, mode="demo").experiment_id


@pytest.fixture
def demo_settings(tmp_path: Path) -> "Settings":
    return Settings.from_env(
        {"MRP_MODE": "demo", "MRP_DATA_DIR": str(tmp_path / "data"), "MRP_DEMO_SPEED": "0"}
    )


@pytest.fixture
def client(demo_settings: "Settings") -> Iterator["TestClient"]:
    """API and dashboard client in demo mode, without a background worker."""
    with TestClient(create_app(demo_settings)) as c:
        yield c


def drain(settings: "Settings") -> None:
    """Execute every queued run of the settings' database in demo mode."""
    demo_worker(settings.db_path).run(exit_when_idle=True)
