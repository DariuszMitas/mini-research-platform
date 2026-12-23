"""Rerun from the stored snapshot with lineage (`reproducibility`)."""

from pathlib import Path

import pytest

from mrp import service
from mrp.repository import ConflictError, Repository


def plan(repo: Repository, exp_id: int) -> list[tuple[object, ...]]:
    return [
        (r["run_index"], r["model"], r["prompt_id"], r["params_json"], r["seed"], r["repetition"])
        for r in repo.runs(exp_id)
    ]


def test_rerun_after_the_file_changed(tmp_path: Path, repo: Repository) -> None:
    file = tmp_path / "model-comparison.yaml"
    file.write_text(Path("examples/demo/model-comparison.yaml").read_text())
    d1 = service.submit_text(repo, file.read_text(), mode="demo")
    file.write_text(file.read_text().replace("temperature: 0", "temperature: 0.9"))

    d4 = service.rerun(repo, d1.experiment_id, mode="demo")
    assert d4.config_hash == d1.config_hash
    assert plan(repo, d4.experiment_id) == plan(repo, d1.experiment_id)
    assert (
        repo.get_experiment(d4.experiment_id)["config_yaml"]
        == (repo.get_experiment(d1.experiment_id)["config_yaml"])
    )


def test_seeds_of_a_rerun(repo: Repository) -> None:
    r1 = service.submit_text(
        repo, Path("examples/real/model-comparison.yaml").read_text(), mode="real"
    )
    r2 = service.rerun(repo, r1.experiment_id, mode="real")
    original = [r for r in repo.runs(r1.experiment_id) if r["model"] == "gpt-oss:20b"]
    again = [r for r in repo.runs(r2.experiment_id) if r["model"] == "gpt-oss:20b"]
    seeds = [(r["run_index"], r["prompt_id"], r["seed"]) for r in original]
    assert seeds == [(r["run_index"], r["prompt_id"], r["seed"]) for r in again]
    assert (original[1]["prompt_id"], original[1]["seed"]) == ("arithmetic", 43)


def test_lineage(repo: Repository) -> None:
    d1 = service.submit_text(
        repo, Path("examples/demo/model-comparison.yaml").read_text(), mode="demo"
    )
    d4 = service.rerun(repo, d1.experiment_id, mode="demo")
    assert repo.get_experiment(d4.experiment_id)["parent_id"] == d1.experiment_id
    assert [e["id"] for e in repo.reruns(d1.experiment_id)] == [d4.experiment_id]
    (event,) = [e for e in repo.events(d4.experiment_id) if e["kind"] == "experiment.submitted"]
    assert f"rerun of experiment {d1.experiment_id}" in event["message"]


def test_rerun_across_modes_is_refused(repo: Repository) -> None:
    d1 = service.submit_text(
        repo, Path("examples/demo/model-comparison.yaml").read_text(), mode="demo"
    )
    with pytest.raises(ConflictError):
        service.rerun(repo, d1.experiment_id, mode="real")
