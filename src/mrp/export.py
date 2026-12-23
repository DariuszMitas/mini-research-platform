"""Export of the runs of an experiment as CSV or JSON, one record per run."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from mrp.repository import Repository

COLUMNS = [
    "mode",
    "experiment_id",
    "experiment_name",
    "config_hash",
    "run_id",
    "run_index",
    "model",
    "prompt_id",
    "params",
    "seed",
    "repetition",
    "attempt",
    "status",
    "error_type",
    "check_result",
    "duration_ms",
    "ttft_ms",
    "load_ms",
    "cold_start",
    "prompt_tokens",
    "gen_tokens",
    "gen_tps",
    "prompt_tps",
    "gpu_metrics",
    "gpu_mem_peak_mb",
    "gpu_util_mean",
    "ram_peak_mb",
    "cpu_mean",
    "model_size_mb",
    "model_vram_mb",
    "offload_share",
    "warning",
    "started_at",
    "finished_at",
    "answer",
]


# Left out by a stable export, so two executions of the same experiments can be
# compared byte by byte.
UNSTABLE = ("experiment_id", "run_id", "started_at", "finished_at")


def columns(stable: bool = False) -> list[str]:
    return [c for c in COLUMNS if not (stable and c in UNSTABLE)]


def run_records(repo: Repository, exp_id: int, *, stable: bool = False) -> list[dict[str, Any]]:
    exp = repo.get_experiment(exp_id)
    records = []
    for run in repo.runs(exp_id):
        record: dict[str, Any] = {
            "mode": exp["mode"],
            "experiment_id": exp["id"],
            "experiment_name": exp["name"],
            "config_hash": exp["config_hash"],
            "run_id": run["id"],
            "params": json.loads(run["params_json"]),
        }
        for column in COLUMNS:
            if column not in record:
                record[column] = run[column]
        for flag in ("cold_start", "gpu_metrics"):
            if record[flag] is not None:
                record[flag] = bool(record[flag])
        records.append({c: record[c] for c in columns(stable)})
    return records


def to_json(records: list[dict[str, Any]]) -> str:
    return json.dumps(records, indent=2, ensure_ascii=False) + "\n"


def to_csv(records: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    fields = list(records[0]) if records else COLUMNS
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for record in records:
        row = dict(record)
        row["params"] = json.dumps(row["params"], sort_keys=True)
        writer.writerow(row)
    return out.getvalue()
