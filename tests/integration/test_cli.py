"""CLI commands through `CliRunner` (demo mode, temporary data directory)."""

import csv
import io
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from mrp.cli import app

runner = CliRunner()


def mrp(*args: str) -> Result:
    return runner.invoke(app, list(args))


@pytest.fixture
def demo_data(cli_env: Path) -> Path:
    """Experiments 1 model-comparison, 2 failure-investigation, 3 rerun of 1; all finished."""
    assert mrp("submit", "examples/demo/model-comparison.yaml").exit_code == 0
    assert mrp("submit", "examples/demo/failure-investigation.yaml").exit_code == 0
    assert mrp("rerun", "1").exit_code == 0
    assert mrp("worker", "--exit-when-idle").exit_code == 0
    return cli_env


def test_ls(demo_data: Path) -> None:
    result = mrp("ls")
    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert lines[0] == "demo mode (SIMULATED results), 3 experiments"
    assert [line.split()[0] for line in lines[2:]] == ["3", "2", "1"]  # newest first


def test_ls_filters(demo_data: Path) -> None:
    result = mrp("ls", "--status", "partially_failed")
    assert result.exit_code == 0
    assert "failure-investigation" in result.output and "model-comparison" not in result.output
    assert "2 succeeded, 6 failed" in result.output
    assert "1 experiments" not in mrp("ls", "--name", "comparison").output
    assert "2 experiments" in mrp("ls", "--name", "comparison").output
    assert mrp("ls", "--status", "failed").output.startswith("demo mode (SIMULATED results), 0")
    assert (
        mrp("ls", "--status", "partially_failed").output.splitlines()[0].endswith(", 1 experiment")
    )
    assert mrp("ls", "--status", "nope").exit_code == 2


def test_ls_lists_failed_experiments(cli_env: Path, tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    missing.write_text("name: only-missing\nmodels: [sim/missing]\nprompts: [{id: a, text: t}]\n")
    assert mrp("submit", str(missing)).exit_code == 0
    assert mrp("submit", "examples/demo/temperature-sweep.yaml").exit_code == 0
    assert mrp("worker", "--exit-when-idle").exit_code == 0
    lines = mrp("ls", "--status", "failed").output.splitlines()
    assert lines[0].endswith(", 1 experiment")
    assert lines[2].split()[:3] == ["1", "only-missing", "failed"]  # id, name, status
    assert "1 failed" in lines[2]  # run counts
    assert len(lines) == 3


def test_show_lists_failed_runs_with_hints(demo_data: Path) -> None:
    result = mrp("show", "2")
    assert result.exit_code == 0
    out = result.output
    assert "Status partially_failed" in out and "Failed runs (6):" in out
    for error, hint in [
        ("timeout (attempt 2)", "Raise timeout_s"),
        ("out_of_memory (attempt 1)", "smaller quantization"),
        ("model_not_found (attempt 1)", "Available models: sim/small-8b"),
    ]:
        assert error in out and hint in out
    assert "sim/flaky-8b" in out.split("Failed runs")[0]  # in the summary, not in failures


def test_show_rerun_reproducibility(demo_data: Path) -> None:
    out = mrp("show", "3").output
    assert "Rerun of experiment 1" in out
    assert "identical answers: 72/72 (100.0%)" in out
    assert "Reruns: 3" in mrp("show", "1").output


def test_show_unknown_experiment(demo_data: Path) -> None:
    result = mrp("show", "99")
    assert result.exit_code == 1 and "does not exist" in result.output


def test_compare(demo_data: Path) -> None:
    result = mrp("compare", "1", "3")
    assert result.exit_code == 0
    assert "Same configuration hash." in result.output
    assert "Identical answers 1 vs 3: 72/72 (100.0%)" in result.output
    diff = mrp("compare", "1", "2").output
    assert "Configuration differences:" in diff and "models:" in diff


def test_compare_refuses_wrong_counts(demo_data: Path) -> None:
    assert mrp("compare", "1").exit_code == 2
    assert mrp("compare", "1", "2", "3", "1", "2").exit_code == 2


def test_rerun_prints_lineage(demo_data: Path) -> None:
    result = mrp("rerun", "2")
    assert result.exit_code == 0
    assert result.output.startswith("Submitted experiment 4 (rerun of 2, demo mode): 8 runs")


def test_cancel(cli_env: Path) -> None:
    assert mrp("submit", "examples/demo/temperature-sweep.yaml").exit_code == 0
    result = mrp("cancel", "1")
    assert result.exit_code == 0
    assert result.output.strip() == "Cancelled 54 queued runs of experiment 1."
    assert "cancelled" in mrp("ls").output
    refused = mrp("cancel", "1")
    assert refused.exit_code == 1 and "already finished" in refused.output


def test_export_csv_and_json(demo_data: Path, tmp_path: Path) -> None:
    result = mrp("export", "1", "--format", "csv")
    assert result.exit_code == 0
    rows = list(csv.DictReader(io.StringIO(result.output)))
    assert len(rows) == 72 and {r["mode"] for r in rows} == {"demo"}
    out = tmp_path / "runs.json"
    assert mrp("export", "2", "-f", "json", "-o", str(out)).exit_code == 0
    records = json.loads(out.read_text())
    assert len(records) == 8
    assert {r["error_type"] for r in records} == {
        None,
        "timeout",
        "out_of_memory",
        "model_not_found",
    }
    assert mrp("export", "1", "--format", "xml").exit_code == 2


def test_doctor_demo(cli_env: Path) -> None:
    result = mrp("doctor", "examples/demo/failure-investigation.yaml")
    assert result.exit_code == 0
    assert "warn  model      sim/missing" in result.output
