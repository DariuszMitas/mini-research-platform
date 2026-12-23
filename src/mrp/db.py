"""SQLite connection setup and schema.

Every thread opens its own connection. Connections run in autocommit mode; writes
use explicit `BEGIN IMMEDIATE` transactions (see `transaction`).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE experiments (
    id               INTEGER PRIMARY KEY,
    name             TEXT    NOT NULL,
    description      TEXT    NOT NULL DEFAULT '',
    mode             TEXT    NOT NULL,
    status           TEXT    NOT NULL,
    config_yaml      TEXT    NOT NULL,
    config_json      TEXT    NOT NULL,
    config_hash      TEXT    NOT NULL,
    parent_id        INTEGER REFERENCES experiments(id),
    fingerprint_json TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    run_total        INTEGER NOT NULL,
    created_at       TEXT    NOT NULL,
    started_at       TEXT,
    finished_at      TEXT
);

CREATE TABLE runs (
    id              INTEGER PRIMARY KEY,
    experiment_id   INTEGER NOT NULL REFERENCES experiments(id),
    run_index       INTEGER NOT NULL,
    model           TEXT    NOT NULL,
    prompt_id       TEXT    NOT NULL,
    prompt_text     TEXT    NOT NULL,
    system_prompt   TEXT,
    expect_json     TEXT,
    params_json     TEXT    NOT NULL,
    combo_index     INTEGER NOT NULL,
    repetition      INTEGER NOT NULL,
    seed            INTEGER NOT NULL,
    status          TEXT    NOT NULL,
    attempt         INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL,
    timeout_s       INTEGER NOT NULL,
    not_before      REAL    NOT NULL DEFAULT 0,
    worker_id       TEXT,
    heartbeat_at    REAL,
    started_at      TEXT,
    finished_at     TEXT,
    answer          TEXT,
    reasoning       TEXT,
    check_result    TEXT,
    duration_ms     REAL,
    ttft_ms         REAL,
    load_ms         REAL,
    prompt_tokens   INTEGER,
    gen_tokens      INTEGER,
    gen_tps         REAL,
    prompt_tps      REAL,
    cold_start      INTEGER,
    gpu_metrics     INTEGER,
    gpu_mem_peak_mb REAL,
    gpu_util_mean   REAL,
    ram_peak_mb     REAL,
    cpu_mean        REAL,
    model_size_mb   REAL,
    model_vram_mb   REAL,
    offload_share   REAL,
    warning         TEXT,
    error_type      TEXT,
    error_message   TEXT,
    error_hint      TEXT,
    error_trace     TEXT,
    UNIQUE (experiment_id, run_index)
);
CREATE INDEX runs_queue ON runs (status, experiment_id, run_index);

CREATE TABLE resource_samples (
    run_id     INTEGER NOT NULL REFERENCES runs(id),
    attempt    INTEGER NOT NULL,
    t_ms       REAL    NOT NULL,
    baseline   INTEGER NOT NULL DEFAULT 0,
    gpu_util   REAL,
    gpu_mem_mb REAL,
    cpu_util   REAL,
    ram_mb     REAL
);
CREATE INDEX samples_run ON resource_samples (run_id, attempt, t_ms);

CREATE TABLE events (
    id            INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    run_id        INTEGER REFERENCES runs(id),
    ts            TEXT    NOT NULL,
    kind          TEXT    NOT NULL,
    message       TEXT    NOT NULL,
    data_json     TEXT
);
CREATE INDEX events_experiment ON events (experiment_id, id);
CREATE INDEX events_run ON events (run_id, id);

CREATE TABLE workers (
    id             TEXT PRIMARY KEY,
    hostname       TEXT NOT NULL,
    pid            INTEGER NOT NULL,
    started_at     TEXT NOT NULL,
    heartbeat_at   REAL NOT NULL,
    current_run_id INTEGER
);
"""


class SchemaVersionError(RuntimeError):
    """The database was created by another schema version."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def connect(path: Path) -> sqlite3.Connection:
    """Open (and if needed create) the database at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    _ensure_schema(conn, path)
    return conn


def _ensure_schema(conn: sqlite3.Connection, path: Path) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    tables = conn.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    if version == 0 and tables == 0:
        _create(conn)
        return
    raise SchemaVersionError(
        f"{path} has schema version {version}; this version of the platform needs "
        f"{SCHEMA_VERSION}. Delete the file or point MRP_DB to another one."
    )


def _create(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")
    try:
        # A second process may have created the schema while we waited for the lock.
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Write transaction that takes the database write lock at the start."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
