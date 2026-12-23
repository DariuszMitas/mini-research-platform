"""Use cases shared by the CLI, the REST API and the dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass

from mrp.config import Settings
from mrp.db import connect
from mrp.repository import ConflictError, Repository
from mrp.spec import ExperimentSpec, load_experiment


def open_repository(settings: Settings) -> Repository:
    return Repository(connect(settings.db_path))


@dataclass(frozen=True)
class SubmitResult:
    experiment_id: int
    run_count: int
    config_hash: str


def submit_text(repo: Repository, text: str, *, mode: str) -> SubmitResult:
    """Validate experiment YAML and queue it. Raises `SpecError` without storing anything."""
    spec = load_experiment(text)
    return submit_spec(repo, spec, mode=mode, config_yaml=text)


def submit_spec(
    repo: Repository,
    spec: ExperimentSpec,
    *,
    mode: str,
    config_yaml: str | None = None,
    parent_id: int | None = None,
) -> SubmitResult:
    exp_id = repo.create_experiment(spec, mode=mode, config_yaml=config_yaml, parent_id=parent_id)
    return SubmitResult(exp_id, spec.run_count(), spec.config_hash())


def rerun(repo: Repository, exp_id: int, *, mode: str) -> SubmitResult:
    """Queue a new experiment from the stored snapshot of `exp_id` (not from any file)."""
    exp = repo.get_experiment(exp_id)
    if exp["mode"] != mode:
        raise ConflictError(f"experiment {exp_id} ran in {exp['mode']} mode, not {mode} mode")
    spec = ExperimentSpec.from_snapshot(json.loads(exp["config_json"]))
    if spec.config_hash() != exp["config_hash"]:
        raise RuntimeError(f"snapshot of experiment {exp_id} does not match its hash")
    return submit_spec(repo, spec, mode=mode, config_yaml=exp["config_yaml"], parent_id=exp_id)
