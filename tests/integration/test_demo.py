"""`mrp demo`: reset of the demo database only, the four experiments and the self-check."""

import hashlib
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from mrp import cli, demo, service
from mrp.config import Settings
from mrp.db import connect
from mrp.repository import Repository

runner = CliRunner()


def mrp(*args: str) -> Result:
    return runner.invoke(cli.app, list(args))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demo_repo(data_dir: Path) -> Repository:
    return Repository(connect(data_dir / "demo.db"))


def test_demo_no_serve_runs_and_checks_the_scenario(cli_env: Path) -> None:
    result = mrp("demo", "--no-serve")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[-1].startswith("Demo self-check passed")
    table = "\n".join(lines[1:-1])
    for row in (
        "D1  1   model-comparison       succeeded         72 succeeded",
        "D2  2   temperature-sweep      succeeded         54 succeeded",
        "D3  3   failure-investigation  partially_failed  2 succeeded, 6 failed",
        "D4  4   model-comparison       succeeded         72 succeeded",
    ):
        assert row in table
    repo = demo_repo(cli_env)
    assert repo.get_experiment(4)["parent_id"] == 1
    # D1-D3 are the example files, unchanged.
    for exp_id, name in enumerate(demo.DEMO_FILES, start=1):
        text = Path(f"examples/demo/{name}.yaml").read_text(encoding="utf-8")
        assert repo.get_experiment(exp_id)["config_yaml"] == text


def test_demo_starts_from_an_empty_database(cli_env: Path) -> None:
    assert mrp("submit", "examples/demo/temperature-sweep.yaml").exit_code == 0
    assert mrp("demo", "--no-serve").exit_code == 0
    repo = demo_repo(cli_env)
    assert [e["id"] for e in repo.list_experiments("demo")] == [4, 3, 2, 1]


def test_demo_leaves_real_data_untouched(cli_env: Path) -> None:
    real = Settings.from_env({"MRP_MODE": "real", "MRP_DATA_DIR": str(cli_env)})
    repo = service.open_repository(real)
    text = Path("examples/real/temperature-sweep.yaml").read_text(encoding="utf-8")
    service.submit_text(repo, text, mode="real")
    repo.conn.close()
    before = sha256(real.db_path)
    assert mrp("demo", "--no-serve").exit_code == 0
    assert sha256(real.db_path) == before


def test_demo_refuses_real_mode(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MRP_MODE", "real")
    result = mrp("demo", "--no-serve")
    assert result.exit_code == 1
    assert "the demo runs only in demo mode" in result.output
    assert not (cli_env / "demo.db").exists() and not (cli_env / "real.db").exists()


def test_demo_refuses_to_delete_a_database_with_real_experiments(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MRP_DB pointing at a real-mode database in demo mode must not lose its data."""
    real = Settings.from_env({"MRP_MODE": "real", "MRP_DATA_DIR": str(cli_env)})
    repo = service.open_repository(real)
    text = Path("examples/real/temperature-sweep.yaml").read_text(encoding="utf-8")
    service.submit_text(repo, text, mode="real")
    repo.conn.close()
    before = sha256(real.db_path)
    monkeypatch.setenv("MRP_DB", str(real.db_path))
    result = mrp("demo", "--no-serve")
    assert result.exit_code == 1 and "the demo will not delete it" in result.output
    assert sha256(real.db_path) == before


def test_demo_serves_the_dashboard_with_a_worker(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Settings, bool]] = []
    monkeypatch.setattr(cli, "run_server", lambda s, *, worker: calls.append((s, worker)))
    result = mrp("demo")
    assert result.exit_code == 0, result.output
    assert "Open http://127.0.0.1:8000/ to watch the runs." in result.output
    ((settings, worker),) = calls
    assert worker and settings.mode == "demo"
    assert demo_repo(cli_env).count_runs("queued", "demo") == 72 + 54 + 8 + 72


def test_dashboard_url_for_a_wildcard_bind() -> None:
    s = Settings.from_env({"MRP_BIND": "0.0.0.0", "MRP_PORT": "8001"})
    assert cli.dashboard_url(s) == "http://127.0.0.1:8001/"


def test_self_check_reports_a_different_outcome(cli_env: Path) -> None:
    assert mrp("demo", "--no-serve").exit_code == 0
    repo = demo_repo(cli_env)
    assert demo.check(repo, [1, 2, 3, 4]) == []
    stalled = next(r for r in repo.runs(3) if r["model"] == "sim/stalled-8b")
    repo.conn.execute(
        "UPDATE runs SET status = 'succeeded', error_type = NULL WHERE id = ?", (stalled["id"],)
    )
    flaky = next(r for r in repo.runs(3) if r["model"] == "sim/flaky-8b")
    repo.conn.execute("DELETE FROM events WHERE run_id = ? AND kind = 'run.retry'", (flaky["id"],))
    problems = demo.check(repo, [1, 2, 3, 4])
    assert any("sim/stalled-8b" in p and "expected failed on attempt 2" in p for p in problems)
    assert any("sim/flaky-8b" in p and "expected backend_unavailable" in p for p in problems)
    assert demo.check(repo, [1, 2, 3]) == ["expected 4 experiments, found 3"]


def stable_export(data_dir: Path, speed: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MRP_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MRP_DEMO_SPEED", speed)
    assert mrp("demo", "--no-serve").exit_code == 0
    parts = []
    for exp_id in (1, 2, 3, 4):
        result = mrp("export", str(exp_id), "--format", "csv", "--stable")
        assert result.exit_code == 0
        parts.append(result.output)
    return "".join(parts)


def test_two_demo_executions_export_identical_runs(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second execution waits on the wall clock; the results must not depend on it."""
    first = stable_export(cli_env / "first", "0", monkeypatch)
    second = stable_export(cli_env / "second", "0.01", monkeypatch)
    assert first == second
    header = first.splitlines()[0].split(",")
    assert not set(header) & {"experiment_id", "run_id", "started_at", "finished_at"}
    assert {"config_hash", "answer", "gen_tps", "gpu_mem_peak_mb"} <= set(header)


def test_demo_finishes_within_three_minutes_at_the_default_speed(db_path: Path) -> None:
    """One worker, as `mrp demo` runs it; the wall-clock wait is simulated time x speed."""
    from mrp.backends.simulated import SimulatedBackend, SimulatedMachine
    from mrp.clock import VirtualClock
    from mrp.monitoring.simulated import SimulatedMonitor
    from mrp.worker import Worker, WorkerConfig

    repo = Repository(connect(db_path))
    ids = demo.submit_all(repo)
    machine, clock = SimulatedMachine(), VirtualClock(0.0)
    worker = Worker(
        Repository(connect(db_path)),
        SimulatedBackend(machine),
        SimulatedMonitor(machine),
        clock,
        WorkerConfig(mode="demo", worker_id="demo", retry_backoff_s=0.0),
    )
    worker.run(exit_when_idle=True)
    assert demo.check(repo, ids) == []
    default_speed = Settings.from_env({}).demo_speed
    assert default_speed == 0.5
    assert 60 < clock.now() * default_speed < 180  # long enough to watch, short enough to wait
