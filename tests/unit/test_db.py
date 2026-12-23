import sqlite3
from pathlib import Path

import pytest

from mrp.db import SCHEMA_VERSION, SchemaVersionError, connect


def test_new_database_gets_the_schema(db_path: Path) -> None:
    conn = connect(db_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"experiments", "runs", "resource_samples", "events", "workers"} <= tables
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_existing_database_is_reopened(db_path: Path) -> None:
    connect(db_path).close()
    connect(db_path).close()


def test_other_schema_version_is_refused(db_path: Path) -> None:
    connect(db_path).execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    with pytest.raises(SchemaVersionError, match="Delete the file"):
        connect(db_path)


def test_foreign_sqlite_file_is_refused(db_path: Path) -> None:
    other = sqlite3.connect(db_path)
    other.execute("CREATE TABLE something (x)")
    other.commit()
    other.close()
    with pytest.raises(SchemaVersionError):
        connect(db_path)
