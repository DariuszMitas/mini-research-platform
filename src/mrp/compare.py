"""Summaries within an experiment and comparisons between experiments.

Pure functions over run rows (anything with `row["column"]` access), so they are
tested with plain dicts; `compare_experiments` and `reproducibility` load rows from
the repository.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from mrp import fingerprint as fp
from mrp import lifecycle
from mrp.repository import Repository


class RunRow(Protocol):
    """A run as `sqlite3.Row` or a plain dict."""

    def __getitem__(self, key: str, /) -> Any: ...


MIN_COMPARE, MAX_COMPARE = 2, 4


class CompareError(ValueError):
    """Invalid comparison request (HTTP 422)."""


def _params(run: RunRow) -> dict[str, Any]:
    params = json.loads(run["params_json"])
    return {k: v for k, v in params.items() if k != "seed"}


def _median(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 2) if vals else None


def _max(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return max(vals) if vals else None


def _fmt(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))  # the snapshot stores 0 as 0.0
    return json.dumps(value, ensure_ascii=False)


def format_value(value: Any) -> str:
    """A configuration value as shown in a diff: absent as "-", whole floats as ints."""
    return _fmt(value)


def _label(value: Any) -> str:
    return value if isinstance(value, str) else _fmt(value)


# ---- one experiment -----------------------------------------------------------


def sweep_labels(runs: Sequence[RunRow]) -> dict[int, str]:
    """Label per run id with the parameters that vary between runs of the same model."""
    by_model: dict[str, list[RunRow]] = {}
    for run in runs:
        by_model.setdefault(run["model"], []).append(run)
    labels: dict[int, str] = {}
    for model_runs in by_model.values():
        params = [_params(r) for r in model_runs]
        keys = sorted({k for p in params for k in p})
        varying = [k for k in keys if len({_fmt(p.get(k)) for p in params}) > 1]
        for run, p in zip(model_runs, params, strict=True):
            labels[run["id"]] = ", ".join(f"{k}={_label(p.get(k))}" for k in varying)
    return labels


@dataclass
class SummaryRow:
    model: str
    label: str
    runs: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0
    checked: int = 0
    passed: int = 0
    pass_rate: float | None = None
    ttft_median_ms: float | None = None
    duration_median_ms: float | None = None
    gen_tps_median: float | None = None
    cold_load_median_ms: float | None = None
    cold_starts: int = 0
    gpu_mem_peak_mb: float | None = None
    ram_peak_mb: float | None = None
    cpu_mean: float | None = None
    offload_share: float | None = None
    quantization: str | None = None
    runner: str | None = None
    run_ids: list[int] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str]:
        return (self.model, self.label)

    @property
    def title(self) -> str:
        return f"{self.model} ({self.label})" if self.label else self.model


def summarize(
    runs: Sequence[RunRow], models_meta: Mapping[str, Mapping[str, Any]] | None = None
) -> list[SummaryRow]:
    """One row per model, or per model and swept parameter values, in run order."""
    labels = sweep_labels(runs)
    groups: dict[tuple[str, str], list[RunRow]] = {}
    for run in runs:
        groups.setdefault((run["model"], labels[run["id"]]), []).append(run)
    rows = []
    for (model, label), group in groups.items():
        ok = [r for r in group if r["status"] == lifecycle.SUCCEEDED]
        warm = [r for r in ok if not r["cold_start"]]
        cold = [r for r in ok if r["cold_start"]]
        checked = [r for r in ok if r["check_result"] is not None]
        passed = sum(1 for r in checked if r["check_result"] == "pass")
        meta = (models_meta or {}).get(model, {})
        rows.append(
            SummaryRow(
                model=model,
                label=label,
                runs=len(group),
                succeeded=len(ok),
                failed=sum(1 for r in group if r["status"] == lifecycle.FAILED),
                cancelled=sum(1 for r in group if r["status"] == lifecycle.CANCELLED),
                checked=len(checked),
                passed=passed,
                pass_rate=round(passed / len(checked), 4) if checked else None,
                ttft_median_ms=_median(r["ttft_ms"] for r in warm),
                duration_median_ms=_median(r["duration_ms"] for r in warm),
                gen_tps_median=_median(r["gen_tps"] for r in ok),
                cold_load_median_ms=_median(r["load_ms"] for r in cold),
                cold_starts=len(cold),
                gpu_mem_peak_mb=_max(r["gpu_mem_peak_mb"] for r in group),
                ram_peak_mb=_max(r["ram_peak_mb"] for r in group),
                cpu_mean=_mean(r["cpu_mean"] for r in group),
                offload_share=_median(r["offload_share"] for r in group),
                quantization=meta.get("quantization"),
                runner=meta.get("runner"),
                run_ids=[r["id"] for r in group],
            )
        )
    return rows


@dataclass
class MatrixCell:
    passed: int
    checked: int
    runs: int
    failed: int
    answer_start: str | None
    run_ids: list[int]

    @property
    def text(self) -> str:
        return f"{self.passed}/{self.checked}" if self.checked else "-"


@dataclass
class Matrix:
    prompts: list[str]
    columns: list[SummaryRow]
    cells: dict[tuple[str, tuple[str, str]], MatrixCell]

    def cell(self, prompt_id: str, column: SummaryRow) -> MatrixCell | None:
        return self.cells.get((prompt_id, column.key))


def matrix(runs: Sequence[RunRow], rows: Sequence[SummaryRow], answer_chars: int = 40) -> Matrix:
    labels = sweep_labels(runs)
    prompts: list[str] = []
    grouped: dict[tuple[str, tuple[str, str]], list[RunRow]] = {}
    for run in runs:
        if run["prompt_id"] not in prompts:
            prompts.append(run["prompt_id"])
        key = (run["prompt_id"], (run["model"], labels[run["id"]]))
        grouped.setdefault(key, []).append(run)
    cells = {}
    for key, group in grouped.items():
        ok = [r for r in group if r["status"] == lifecycle.SUCCEEDED]
        checked = [r for r in ok if r["check_result"] is not None]
        first = next((r["answer"] for r in ok if r["answer"]), None)
        if first is not None:
            first = " ".join(first.split())
            if len(first) > answer_chars:
                first = first[: answer_chars - 1] + "…"
        cells[key] = MatrixCell(
            passed=sum(1 for r in checked if r["check_result"] == "pass"),
            checked=len(checked),
            runs=len(group),
            failed=sum(1 for r in group if r["status"] == lifecycle.FAILED),
            answer_start=first,
            run_ids=[r["id"] for r in group],
        )
    return Matrix(prompts, list(rows), cells)


# ---- several experiments --------------------------------------------------------


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k in sorted(value):
            out |= _flatten(value[k], f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(value, list) and value and all(isinstance(v, dict) and "id" in v for v in value):
        out = {}
        for item in value:
            rest = {k: v for k, v in item.items() if k != "id"}
            out |= _flatten(rest, f"{prefix}.{item['id']}")
        return out
    return {prefix: value}


@dataclass(frozen=True)
class ConfigDiff:
    path: str
    values: tuple[Any, ...]  # one per experiment; None when absent

    @property
    def text(self) -> str:
        return f"{self.path}: " + " → ".join(_fmt(v) for v in self.values)


def config_diff(snapshots: Sequence[Mapping[str, Any]]) -> list[ConfigDiff]:
    flat = [_flatten(dict(s)) for s in snapshots]
    paths = sorted({p for f in flat for p in f})
    diffs = []
    for path in paths:
        values = tuple(f.get(path) for f in flat)
        if len({json.dumps(v, sort_keys=True) for v in values}) > 1:
            diffs.append(ConfigDiff(path, values))
    return diffs


def match_key(run: RunRow) -> tuple[str, str, str, int]:
    """Runs of two experiments match on model, prompt, parameters (seed aside) and repetition."""
    return (
        run["model"],
        run["prompt_id"],
        json.dumps(_params(run), sort_keys=True),
        run["repetition"],
    )


@dataclass
class DifferentAnswer:
    model: str
    prompt_id: str
    repetition: int
    run_a: int
    run_b: int


@dataclass
class Agreement:
    matched: int  # matched pairs where both runs succeeded
    identical: int
    per_model: dict[str, tuple[int, int]]  # model -> (identical, matched)
    differing: list[DifferentAnswer]

    @property
    def share(self) -> float | None:
        return round(self.identical / self.matched, 4) if self.matched else None

    def model_share(self, model: str) -> float | None:
        same, total = self.per_model.get(model, (0, 0))
        return round(same / total, 4) if total else None


def agreement(runs_a: Sequence[RunRow], runs_b: Sequence[RunRow]) -> Agreement:
    index_b = {match_key(r): r for r in runs_b}
    per_model: dict[str, list[int]] = {}
    differing = []
    matched = identical = 0
    for a in runs_a:
        b = index_b.get(match_key(a))
        if b is None or a["status"] != lifecycle.SUCCEEDED or b["status"] != lifecycle.SUCCEEDED:
            continue
        matched += 1
        same = a["answer"] == b["answer"]
        identical += same
        counts = per_model.setdefault(a["model"], [0, 0])
        counts[0] += same
        counts[1] += 1
        if not same:
            differing.append(
                DifferentAnswer(a["model"], a["prompt_id"], a["repetition"], a["id"], b["id"])
            )
    return Agreement(matched, identical, {m: (c[0], c[1]) for m, c in per_model.items()}, differing)


@dataclass
class RowDelta:
    """Difference of one summary row against the first experiment."""

    pass_rate: float | None
    gen_tps: float | None
    gen_tps_pct: float | None


def _delta(base: SummaryRow | None, other: SummaryRow | None) -> RowDelta | None:
    if base is None or other is None:
        return None
    pr = (
        round(other.pass_rate - base.pass_rate, 4)
        if base.pass_rate is not None and other.pass_rate is not None
        else None
    )
    tps = pct = None
    if base.gen_tps_median is not None and other.gen_tps_median is not None:
        tps = round(other.gen_tps_median - base.gen_tps_median, 2)
        if base.gen_tps_median:
            pct = round(100 * tps / base.gen_tps_median, 1)
    return RowDelta(pr, tps, pct)


@dataclass
class ExperimentView:
    id: int
    name: str
    mode: str
    status: str
    config_hash: str
    parent_id: int | None
    rows: list[SummaryRow]
    runs: list[RunRow]
    fingerprint: dict[str, Any] | None


@dataclass
class AlignedRow:
    key: tuple[str, str]
    rows: list[SummaryRow | None]  # one per experiment
    deltas: list[RowDelta | None]  # against the first experiment; first is None


@dataclass
class Comparison:
    experiments: list[ExperimentView]
    aligned: list[AlignedRow]
    config_diff: list[ConfigDiff]
    same_config: bool
    agreements: list[Agreement | None]  # against the first experiment; first is None
    drift: list[list[fp.Drift]]  # against the first experiment; first is empty


def models_meta(fingerprint: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    return dict((fingerprint or {}).get("models", {}))


def load_view(repo: Repository, exp_id: int) -> ExperimentView:
    exp = repo.get_experiment(exp_id)
    runs: list[RunRow] = list(repo.runs(exp_id))
    fingerprint = repo.fingerprint(exp_id)
    return ExperimentView(
        id=exp["id"],
        name=exp["name"],
        mode=exp["mode"],
        status=exp["status"],
        config_hash=exp["config_hash"],
        parent_id=exp["parent_id"],
        rows=summarize(runs, models_meta(fingerprint)),
        runs=runs,
        fingerprint=fingerprint,
    )


def compare_experiments(
    repo: Repository, ids: Sequence[int], mode: str | None = None
) -> Comparison:
    if not MIN_COMPARE <= len(ids) <= MAX_COMPARE:
        raise CompareError(f"compare takes 2 to 4 experiments, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise CompareError("each experiment can be compared only once")
    views = [load_view(repo, i) for i in ids]
    if mode is not None and any(v.mode != mode for v in views):
        raise CompareError(f"only {mode}-mode experiments can be compared in {mode} mode")

    keys: list[tuple[str, str]] = []
    for view in views:
        for row in view.rows:
            if row.key not in keys:
                keys.append(row.key)
    aligned = []
    for key in keys:
        rows = [next((r for r in v.rows if r.key == key), None) for v in views]
        deltas: list[RowDelta | None] = [None]
        deltas += [_delta(rows[0], r) for r in rows[1:]]
        aligned.append(AlignedRow(key, rows, deltas))

    snapshots = [json.loads(repo.get_experiment(v.id)["config_json"]) for v in views]
    base = views[0]
    return Comparison(
        experiments=views,
        aligned=aligned,
        config_diff=config_diff(snapshots),
        same_config=len({v.config_hash for v in views}) == 1,
        agreements=[None] + [agreement(base.runs, v.runs) for v in views[1:]],
        drift=[[]] + [fp.drift(base.fingerprint, v.fingerprint) for v in views[1:]],
    )


@dataclass
class Reproducibility:
    original_id: int
    agreement: Agreement
    deltas: dict[str, RowDelta | None]  # per summary row title
    drift: list[fp.Drift]


def reproducibility(repo: Repository, rerun_id: int) -> Reproducibility | None:
    """Rerun against its original, or None when the experiment is not a rerun."""
    parent = repo.get_experiment(rerun_id)["parent_id"]
    if parent is None:
        return None
    comparison = compare_experiments(repo, [parent, rerun_id])
    deltas = {
        (a.rows[1] or a.rows[0]).title: a.deltas[1]  # type: ignore[union-attr]
        for a in comparison.aligned
    }
    agreement_ = comparison.agreements[1]
    assert agreement_ is not None
    return Reproducibility(parent, agreement_, deltas, comparison.drift[1])
