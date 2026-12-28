"""
What the stores of the TRUSTYFILE_API_DB file share: the write transaction
and the way a time is written. Used by src/api_keys.py, src/accounts.py and
src/history.py.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_text(moment: datetime) -> str:
    """UTC, to the second, fixed width — so stored times sort as text.

    Example:
        >>> to_text(datetime(2026, 11, 13, 9, 30, 5, 123, tzinfo=timezone.utc))
        '2026-11-13T09:30:05+00:00'
    """
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def from_text(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


@contextmanager
def write_transaction(path: str, schema: str) -> Iterator[sqlite3.Connection]:
    """One write transaction on its own connection, taken up front (BEGIN IMMEDIATE).

    A connection per call: calls come from several threads (FastAPI's
    threadpool), and a sqlite3 connection must not be shared between threads.

    IMMEDIATE grabs the write lock before the first read, so a
    read-then-write cannot interleave with another one: the second waits (up
    to `timeout`) instead.

    Args:
        path: The SQLite file, created when missing.
        schema: CREATE ... IF NOT EXISTS statements of the calling store.
    """
    # isolation_level=None: we issue BEGIN/COMMIT ourselves.
    conn = sqlite3.connect(path, timeout=5, isolation_level=None)
    try:
        # SQLite ignores REFERENCES ... ON DELETE CASCADE unless each connection asks for it.
        conn.execute("PRAGMA foreign_keys = ON")
        # A deleted row is overwritten: without this its text stays readable in the file.
        conn.execute("PRAGMA secure_delete = ON")
        conn.executescript(schema)
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()
