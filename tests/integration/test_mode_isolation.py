"""Separate data per mode and mode labels in exports (`execution-modes`, `results-and-history`)."""

import csv
import io
import json
from pathlib import Path

from mrp import export, service
from mrp.config import Settings
from mrp.repository import Repository
from tests.conftest import demo_worker, submit

DEMO = Path("examples/demo/temperature-sweep.yaml").read_text()


def test_real_mode_does_not_list_demo_experiments(tmp_path: Path) -> None:
    demo = Settings.from_env({"MRP_MODE": "demo", "MRP_DATA_DIR": str(tmp_path)})
    real = Settings.from_env({"MRP_MODE": "real", "MRP_DATA_DIR": str(tmp_path)})
    assert demo.db_path != real.db_path
    service.submit_text(service.open_repository(demo), DEMO, mode="demo")
    assert len(service.open_repository(demo).list_experiments("demo")) == 1
    assert service.open_repository(real).list_experiments("real") == []


def test_shared_database_still_separates_modes(db_path: Path, repo: Repository) -> None:
    demo_id = submit(repo, DEMO)
    real_id = service.submit_text(repo, DEMO, mode="real").experiment_id
    assert [e["id"] for e in repo.list_experiments("real")] == [real_id]
    assert [e["id"] for e in repo.list_experiments("demo")] == [demo_id]
    # A demo worker never executes the runs of a real experiment.
    worker = demo_worker(db_path)
    while worker.run_once():
        pass
    assert set(repo.run_counts(real_id)) == {"queued"}
    assert set(repo.run_counts(demo_id)) == {"succeeded"}


def test_csv_rows_carry_the_mode(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, DEMO)
    demo_worker(db_path).run(exit_when_idle=True)
    text = export.to_csv(export.run_records(repo, exp_id))
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 54
    assert {r["mode"] for r in rows} == {"demo"}
    assert set(rows[0]) == set(export.COLUMNS)
    assert json.loads(rows[0]["params"])["temperature"] == 0
    assert rows[0]["config_hash"] == repo.get_experiment(exp_id)["config_hash"]


def test_json_export(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, DEMO)
    demo_worker(db_path).run(exit_when_idle=True)
    records = json.loads(export.to_json(export.run_records(repo, exp_id)))
    assert len(records) == 54 and all(r["mode"] == "demo" for r in records)
    assert records[0]["cold_start"] is True and records[1]["cold_start"] is False
    assert isinstance(records[0]["params"], dict)
