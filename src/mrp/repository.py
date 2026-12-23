"""All SQL of the platform.

Public methods open their own write transaction unless one is already open, so a
caller can group several of them into one transaction with `Repository.tx()`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from mrp import fmt, lifecycle
from mrp.db import utc_now
from mrp.spec import ExperimentSpec

Row = sqlite3.Row

# Columns of `runs` that `transition_run` may set.
RUN_FIELDS = frozenset(
    [
        "attempt",
        "not_before",
        "worker_id",
        "heartbeat_at",
        "started_at",
        "finished_at",
        "answer",
        "reasoning",
        "check_result",
        "duration_ms",
        "ttft_ms",
        "load_ms",
        "prompt_tokens",
        "gen_tokens",
        "gen_tps",
        "prompt_tps",
        "cold_start",
        "gpu_metrics",
        "gpu_mem_peak_mb",
        "gpu_util_mean",
        "ram_peak_mb",
        "cpu_mean",
        "model_size_mb",
        "model_vram_mb",
        "offload_share",
        "warning",
        "error_type",
        "error_message",
        "error_hint",
        "error_trace",
    ]
)


class NotFoundError(LookupError):
    pass


class ConflictError(RuntimeError):
    """The request is valid but the current state does not allow it (HTTP 409)."""


class Repository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    # ---- transactions ----------------------------------------------------

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        if self.conn.in_transaction:
            yield self.conn
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    # ---- experiments -----------------------------------------------------

    def create_experiment(
        self,
        spec: ExperimentSpec,
        *,
        mode: str,
        config_yaml: str | None = None,
        parent_id: int | None = None,
    ) -> int:
        snapshot = spec.snapshot()
        planned = spec.expand()
        now = utc_now()
        with self.tx() as c:
            cur = c.execute(
                """INSERT INTO experiments (name, description, mode, status, config_yaml,
                       config_json, config_hash, parent_id, run_total, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    spec.name,
                    spec.description,
                    mode,
                    lifecycle.QUEUED,
                    config_yaml if config_yaml is not None else spec.to_yaml(),
                    json.dumps(snapshot, sort_keys=True),
                    spec.config_hash(),
                    parent_id,
                    len(planned),
                    now,
                ),
            )
            exp_id = int(cur.lastrowid or 0)
            c.executemany(
                """INSERT INTO runs (experiment_id, run_index, model, prompt_id, prompt_text,
                       system_prompt, expect_json, params_json, combo_index, repetition, seed,
                       status, max_attempts, timeout_s)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        exp_id,
                        r.index,
                        r.model,
                        r.prompt.id,
                        r.prompt.text,
                        r.system_prompt,
                        r.prompt.expect.model_dump_json(exclude_none=True)
                        if r.prompt.expect
                        else None,
                        json.dumps(r.params, sort_keys=True),
                        r.combo_index,
                        r.repetition,
                        r.seed,
                        lifecycle.QUEUED,
                        spec.max_attempts,
                        spec.timeout_s,
                    )
                    for r in planned
                ],
            )
            origin = f" (rerun of experiment {parent_id})" if parent_id else ""
            self.add_event(
                exp_id,
                None,
                "experiment.submitted",
                f"submitted with {fmt.count(len(planned), 'run')}{origin}",
                ts=now,
            )
            c.execute(
                """INSERT INTO events (experiment_id, run_id, ts, kind, message)
                   SELECT experiment_id, id, ?, 'run.queued', 'queued'
                   FROM runs WHERE experiment_id = ? ORDER BY run_index""",
                (now, exp_id),
            )
        return exp_id

    def get_experiment(self, exp_id: int) -> Row:
        row = self.conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"experiment {exp_id} does not exist")
        return row  # type: ignore[no-any-return]

    def count_experiments(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM experiments").fetchone()[0])

    def reruns(self, exp_id: int) -> list[Row]:
        return self.conn.execute(
            "SELECT * FROM experiments WHERE parent_id = ? ORDER BY id", (exp_id,)
        ).fetchall()

    def list_experiments(
        self,
        mode: str,
        *,
        status: str | None = None,
        name: str | None = None,
        model: str | None = None,
        limit: int = 200,
    ) -> list[Row]:
        """Experiments of one mode, newest first. `name` matches a substring."""
        sql = ["SELECT * FROM experiments WHERE mode = ?"]
        args: list[Any] = [mode]
        if status:
            sql.append("AND status = ?")
            args.append(status)
        if name:
            sql.append("AND name LIKE ? ESCAPE '\\'")
            escaped = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            args.append(f"%{escaped}%")
        if model:
            sql.append("AND id IN (SELECT DISTINCT experiment_id FROM runs WHERE model = ?)")
            args.append(model)
        sql.append("ORDER BY id DESC LIMIT ?")
        args.append(limit)
        return self.conn.execute(" ".join(sql), args).fetchall()

    def run_counts(self, exp_id: int) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, count(*) FROM runs WHERE experiment_id = ? GROUP BY status",
            (exp_id,),
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def refresh_experiment(self, exp_id: int) -> str:
        """Recompute the experiment status from its runs; record a change as an event."""
        with self.tx() as c:
            exp = self.get_experiment(exp_id)
            new = lifecycle.experiment_status(
                self.run_counts(exp_id), bool(exp["cancel_requested"])
            )
            if new != exp["status"]:
                now = utc_now()
                started = exp["started_at"] or (now if new != lifecycle.QUEUED else None)
                finished = now if new in lifecycle.EXPERIMENT_FINISHED else None
                c.execute(
                    "UPDATE experiments SET status = ?, started_at = ?, finished_at = ? "
                    "WHERE id = ?",
                    (new, started, finished, exp_id),
                )
                self.add_event(exp_id, None, "experiment.status", f"experiment {new}", status=new)
            return new

    def set_fingerprint(self, exp_id: int, fingerprint: Mapping[str, Any]) -> bool:
        """Store the fingerprint once, when the experiment starts executing."""
        with self.tx() as c:
            cur = c.execute(
                "UPDATE experiments SET fingerprint_json = ? "
                "WHERE id = ? AND fingerprint_json IS NULL",
                (json.dumps(fingerprint, sort_keys=True), exp_id),
            )
            return cur.rowcount == 1

    def fingerprint(self, exp_id: int) -> dict[str, Any] | None:
        raw = self.get_experiment(exp_id)["fingerprint_json"]
        return json.loads(raw) if raw else None

    # ---- runs ------------------------------------------------------------

    def get_run(self, run_id: int) -> Row:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"run {run_id} does not exist")
        return row  # type: ignore[no-any-return]

    def runs(self, exp_id: int) -> list[Row]:
        return self.conn.execute(
            "SELECT * FROM runs WHERE experiment_id = ? ORDER BY run_index", (exp_id,)
        ).fetchall()

    def transition_run(
        self,
        run_id: int,
        new_status: str,
        *,
        kind: str,
        message: str,
        fields: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        expected_status: str | None = None,
        expected_worker: str | None = None,
    ) -> Row:
        """Move a run to `new_status`, update `fields`, record one event, refresh the experiment.

        Raises `lifecycle.TransitionError` if the lifecycle forbids the change and
        `ConflictError` if the run is no longer in `expected_status` or no longer
        owned by `expected_worker` (its lease was taken over).
        """
        unknown = set(fields or {}) - RUN_FIELDS
        if unknown:
            raise ValueError(f"not run fields: {sorted(unknown)}")
        with self.tx() as c:
            run = self.get_run(run_id)
            if expected_status is not None and run["status"] != expected_status:
                raise ConflictError(f"run {run_id} is {run['status']}, expected {expected_status}")
            if expected_worker is not None and run["worker_id"] != expected_worker:
                raise ConflictError(f"run {run_id} is now owned by {run['worker_id']}")
            lifecycle.check_transition(run["status"], new_status)
            updates = {"status": new_status, **(fields or {})}
            assignments = ", ".join(f"{k} = ?" for k in updates)
            c.execute(
                f"UPDATE runs SET {assignments} WHERE id = ?",
                (*updates.values(), run_id),
            )
            self.add_event(run["experiment_id"], run_id, kind, message, **(data or {}))
            self.refresh_experiment(run["experiment_id"])
            return self.get_run(run_id)

    # ---- queue and workers ------------------------------------------------

    def claim_run(self, worker_id: str, now: float, mode: str | None = None) -> Row | None:
        """Atomically take the oldest claimable queued run for `worker_id`.

        One `UPDATE ... RETURNING` inside `BEGIN IMMEDIATE`: two workers can never
        take the same run. With `mode`, only runs of experiments in that mode are
        taken, so a demo worker never executes a real run even on a shared file.
        """
        with self.tx() as c:
            run = c.execute(
                """UPDATE runs
                   SET status = 'running', worker_id = ?, attempt = attempt + 1,
                       heartbeat_at = ?, started_at = ?, not_before = 0
                   WHERE id = (SELECT r.id FROM runs r JOIN experiments e
                                 ON e.id = r.experiment_id
                               WHERE r.status = 'queued' AND r.not_before <= ?
                                 AND (? IS NULL OR e.mode = ?)
                               ORDER BY r.experiment_id, r.run_index LIMIT 1)
                   RETURNING *""",
                (worker_id, now, utc_now(), now, mode, mode),
            ).fetchone()
            if run is None:
                return None
            self.add_event(
                run["experiment_id"],
                run["id"],
                "run.running",
                f"running (attempt {run['attempt']})",
                attempt=run["attempt"],
                worker=worker_id,
            )
            self.refresh_experiment(run["experiment_id"])
            # Claiming is a sign of life: the worker's row gets the run's heartbeat too.
            c.execute(
                "UPDATE workers SET current_run_id = ?, heartbeat_at = ? WHERE id = ?",
                (run["id"], now, worker_id),
            )
            return run  # type: ignore[no-any-return]

    def count_runs(self, status: str, mode: str | None = None) -> int:
        """Runs in `status` across all experiments (of one mode, when given)."""
        return int(
            self.conn.execute(
                "SELECT count(*) FROM runs r JOIN experiments e ON e.id = r.experiment_id "
                "WHERE r.status = ? AND (? IS NULL OR e.mode = ?)",
                (status, mode, mode),
            ).fetchone()[0]
        )

    def register_worker(self, worker_id: str, hostname: str, pid: int, now: float) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO workers (id, hostname, pid, started_at, heartbeat_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (id) DO UPDATE SET heartbeat_at = excluded.heartbeat_at""",
                (worker_id, hostname, pid, utc_now(), now),
            )

    def unregister_worker(self, worker_id: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM workers WHERE id = ?", (worker_id,))

    def set_worker_idle(self, worker_id: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE workers SET current_run_id = NULL WHERE id = ?", (worker_id,))

    def heartbeat(self, worker_id: str, run_id: int | None, now: float) -> None:
        with self.tx() as c:
            c.execute("UPDATE workers SET heartbeat_at = ? WHERE id = ?", (now, worker_id))
            if run_id is not None:
                c.execute(
                    "UPDATE runs SET heartbeat_at = ? "
                    "WHERE id = ? AND worker_id = ? AND status = 'running'",
                    (now, run_id, worker_id),
                )

    def workers(self) -> list[Row]:
        return self.conn.execute("SELECT * FROM workers ORDER BY started_at").fetchall()

    def retry_run(
        self,
        run_id: int,
        *,
        error_type: str,
        reason: str,
        not_before: float,
        finish_fields: Mapping[str, Any],
        data: Mapping[str, Any] | None = None,
        expected_worker: str | None = None,
    ) -> str:
        """Return a running run to the queue for its next attempt, unless its experiment
        is being cancelled: then the run becomes `cancelled`. Returns the new status.

        The cancel flag is read in the transaction that changes the run. `request_cancel`
        also runs in a `BEGIN IMMEDIATE` transaction, so either it finds the queued retry
        and cancels it, or this method finds the flag; a retry never outlives a cancel.
        `finish_fields` are written only when the run is cancelled.
        """
        with self.tx():
            run = self.get_run(run_id)
            attempt = run["attempt"]
            if self.is_cancel_requested(run["experiment_id"]):
                self.transition_run(
                    run_id,
                    lifecycle.CANCELLED,
                    kind="run.cancelled",
                    message=f"cancelled during attempt {attempt}: {error_type} ({reason}) "
                    "after the cancellation was requested",
                    fields=finish_fields,
                    expected_status=lifecycle.RUNNING,
                    expected_worker=expected_worker,
                )
                return lifecycle.CANCELLED
            self.transition_run(
                run_id,
                lifecycle.QUEUED,
                kind="run.retry",
                message=f"retry scheduled: {error_type} on attempt {attempt} ({reason})",
                fields={"worker_id": None, "heartbeat_at": None, "not_before": not_before},
                data={"error_type": error_type, "attempt": attempt, **(data or {})},
                expected_status=lifecycle.RUNNING,
                expected_worker=expected_worker,
            )
            return lifecycle.QUEUED

    def recover_stale_runs(
        self, now: float, lease_s: float, hint: str, retry_at: float = 0.0
    ) -> list[int]:
        """Return runs whose worker stopped sending heartbeats to the queue, or fail them.

        `now` and `retry_at` are wall-clock epoch seconds, as are heartbeats.
        """
        recovered: list[int] = []
        with self.tx() as c:
            stale = c.execute(
                "SELECT * FROM runs WHERE status = 'running' AND heartbeat_at < ?",
                (now - lease_s,),
            ).fetchall()
            for run in stale:
                silent = now - run["heartbeat_at"]
                reason = f"no heartbeat from worker {run['worker_id']} for {silent:.0f} s"
                if run["attempt"] < run["max_attempts"]:
                    self.retry_run(
                        run["id"],
                        error_type="worker_lost",
                        reason=reason,
                        not_before=retry_at,
                        finish_fields={"finished_at": utc_now()},
                    )
                else:
                    self.transition_run(
                        run["id"],
                        lifecycle.FAILED,
                        kind="run.failed",
                        message=f"failed: worker_lost on attempt {run['attempt']} ({reason})",
                        fields={
                            "error_type": "worker_lost",
                            "error_message": reason,
                            "error_hint": hint,
                            "finished_at": utc_now(),
                        },
                        expected_status=lifecycle.RUNNING,
                    )
                recovered.append(run["id"])
            c.execute("DELETE FROM workers WHERE heartbeat_at < ?", (now - lease_s,))
        return recovered

    # ---- cancellation ----------------------------------------------------

    def request_cancel(self, exp_id: int) -> int:
        """Cancel queued runs now and flag the running one. Returns runs cancelled now."""
        with self.tx() as c:
            exp = self.get_experiment(exp_id)
            if exp["status"] in lifecycle.EXPERIMENT_FINISHED:
                raise ConflictError(f"experiment {exp_id} has already finished ({exp['status']})")
            c.execute("UPDATE experiments SET cancel_requested = 1 WHERE id = ?", (exp_id,))
            self.add_event(exp_id, None, "experiment.cancel", "cancellation requested")
            queued = c.execute(
                "SELECT id FROM runs WHERE experiment_id = ? AND status = 'queued' "
                "ORDER BY run_index",
                (exp_id,),
            ).fetchall()
            now = utc_now()
            for row in queued:
                self.transition_run(
                    row["id"],
                    lifecycle.CANCELLED,
                    kind="run.cancelled",
                    message="cancelled before it started",
                    fields={"finished_at": now},
                )
            self.refresh_experiment(exp_id)
            return len(queued)

    def is_cancel_requested(self, exp_id: int) -> bool:
        row = self.conn.execute(
            "SELECT cancel_requested FROM experiments WHERE id = ?", (exp_id,)
        ).fetchone()
        return bool(row and row[0])

    # ---- resource samples --------------------------------------------------

    def insert_samples(
        self,
        run_id: int,
        attempt: int,
        samples: list[tuple[float, bool, Any]],
    ) -> None:
        """`samples` are (offset ms, is_baseline, Sample)."""
        with self.tx() as c:
            c.executemany(
                """INSERT INTO resource_samples
                   (run_id, attempt, t_ms, baseline, gpu_util, gpu_mem_mb, cpu_util, ram_mb)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        run_id,
                        attempt,
                        round(t, 3),
                        int(b),
                        s.gpu_util,
                        s.gpu_mem_mb,
                        s.cpu_util,
                        s.ram_mb,
                    )
                    for t, b, s in samples
                ],
            )

    def experiment_samples(self, exp_id: int) -> list[Row]:
        """Samples of the latest attempt of every run, without baselines."""
        return self.conn.execute(
            """SELECT s.* FROM resource_samples s JOIN runs r ON r.id = s.run_id
               WHERE r.experiment_id = ? AND s.attempt = r.attempt AND s.baseline = 0
               ORDER BY s.run_id, s.t_ms""",
            (exp_id,),
        ).fetchall()

    def latest_running_sample(self, mode: str) -> Row | None:
        row: Row | None = self.conn.execute(
            """SELECT s.* FROM resource_samples s
               JOIN runs r ON r.id = s.run_id JOIN experiments e ON e.id = r.experiment_id
               WHERE r.status = 'running' AND e.mode = ? AND s.attempt = r.attempt
               ORDER BY s.rowid DESC LIMIT 1""",
            (mode,),
        ).fetchone()
        return row

    def samples(self, run_id: int, attempt: int | None = None) -> list[Row]:
        if attempt is None:
            attempt = self.get_run(run_id)["attempt"]
        return self.conn.execute(
            "SELECT * FROM resource_samples WHERE run_id = ? AND attempt = ? "
            "ORDER BY baseline DESC, t_ms",
            (run_id, attempt),
        ).fetchall()

    # ---- events ----------------------------------------------------------

    def add_event(
        self,
        exp_id: int,
        run_id: int | None,
        kind: str,
        message: str,
        *,
        ts: str | None = None,
        **data: Any,
    ) -> None:
        self.conn.execute(
            "INSERT INTO events (experiment_id, run_id, ts, kind, message, data_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                exp_id,
                run_id,
                ts or utc_now(),
                kind,
                message,
                json.dumps(data, sort_keys=True) if data else None,
            ),
        )

    def events(self, exp_id: int, run_id: int | None = None) -> list[Row]:
        if run_id is None:
            return self.conn.execute(
                "SELECT * FROM events WHERE experiment_id = ? ORDER BY id", (exp_id,)
            ).fetchall()
        return self.conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
