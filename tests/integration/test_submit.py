"""Submission through the service layer and the CLI."""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mrp import service
from mrp.cli import app
from mrp.config import Settings
from mrp.repository import Repository
from mrp.spec import SpecError, load_experiment

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/demo/model-comparison.yaml"


def test_submit_from_the_cli(cli_env: Path) -> None:
    result = CliRunner().invoke(app, ["submit", str(EXAMPLE)])
    assert result.exit_code == 0, result.output
    assert re.search(
        r"Submitted experiment 1 \(demo mode\): 72 runs, config [0-9a-f]{12}", result.output
    )

    repo = service.open_repository(Settings.from_env())
    exp = repo.get_experiment(1)
    assert exp["status"] == "queued"
    assert exp["config_yaml"] == EXAMPLE.read_text()
    assert {r["status"] for r in repo.runs(1)} == {"queued"}
    assert len(repo.runs(1)) == 72
    events = repo.events(1)
    assert events[0]["kind"] == "experiment.submitted"
    assert sum(e["kind"] == "run.queued" for e in events) == 72


def test_one_run_is_counted_in_the_singular(cli_env: Path, tmp_path: Path) -> None:
    one = tmp_path / "one.yaml"
    one.write_text("name: one\nmodels: [sim/small-8b]\nprompts: [{id: a, text: t}]\n")
    result = CliRunner().invoke(app, ["submit", str(one)])
    assert "(demo mode): 1 run, config" in result.output
    shown = CliRunner().invoke(app, ["show", "1"]).output
    assert "1 run: 1 queued" in shown
    events = service.open_repository(Settings.from_env()).events(1)
    assert events[0]["message"].startswith("submitted with 1 run")


def test_invalid_file_is_rejected_by_the_cli(cli_env: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nmodels: []\nprompts: [{id: a, text: t}]\nrepetitions: 0\n")
    result = CliRunner().invoke(app, ["submit", str(bad)])
    assert result.exit_code == 2
    assert "models" in result.output and "repetitions" in result.output


def test_rejected_submission_stores_nothing(repo: Repository) -> None:
    with pytest.raises(SpecError):
        service.submit_text(repo, "name: x\nmodels: [m]\nprompts: []\n", mode="demo")
    assert repo.count_experiments() == 0
    assert repo.conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_runs_store_the_planned_values(repo: Repository) -> None:
    result = service.submit_text(repo, EXAMPLE.read_text(), mode="demo")
    runs = repo.runs(result.experiment_id)
    first = runs[0]
    assert first["model"] == "sim/small-8b"
    assert first["prompt_id"] == "arithmetic"
    assert first["seed"] == 42
    assert first["max_attempts"] == 2
    assert first["timeout_s"] == 300
    assert first["expect_json"] == '{"contains":"391"}'
    assert [r["seed"] for r in runs[:3]] == [42, 43, 44]


def readme_example() -> str:
    text = (ROOT / "README.md").read_text()
    section = text.split("## Experiment files", 1)[1]
    match = re.search(r"```yaml\n(.*?)```", section, re.S)
    assert match, "README has no YAML example under 'Experiment files'"
    return match.group(1)


def test_readme_example_is_valid() -> None:
    spec = load_experiment(readme_example())
    assert spec.run_count() > 0
