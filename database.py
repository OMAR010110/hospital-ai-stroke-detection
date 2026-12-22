"""Tiny SQLite layer shared by authentication and the prediction log."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash BLOB    NOT NULL,
    created_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS prediction_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    username  TEXT NOT NULL,
    tab       TEXT NOT NULL,
    result    TEXT NOT NULL
);
"""


def utc_now() -> str:
    """Current time as an ISO-8601 string in UTC."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open the database, make sure the tables exist, commit and close afterwards."""
    path = Path(db_path) if db_path is not None else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_prediction(username: str, tab: str, result: str, db_path: Path | None = None) -> None:
    """Store one prediction event. Only timestamp, username, tab and result are kept.

    Logging must never break a prediction, so database errors are swallowed.
    """
    if not config.ENABLE_PREDICTION_LOG:
        return
    try:
        with connect(db_path) as conn:
            conn.execute(
                "INSERT INTO prediction_log (timestamp, username, tab, result) VALUES (?, ?, ?, ?)",
                (utc_now(), username, tab, result),
            )
    except sqlite3.Error:
        pass
