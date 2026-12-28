"""
The history of an account: the reports of its analyses, encrypted, for 1 day by default.

What is kept is the JSON report (src/report.py): file name, date, verdict, score,
findings; and a small image of the first page (src/preview.py: render_thumbnail), to
recognise the document. Never the PDF nor its full-size preview. Only the analyses made on the website while
signed in: the API already hands the report to its caller. Pages: src/web/account.py.

Storage: three tables in the SQLite file of the accounts (TRUSTYFILE_API_DB):
- ``kept_results``: a random id, the account, the time and the report, encrypted.
- ``kept_thumbnails``: the image of a result, encrypted too; it leaves with its result.
- ``history_delays``: how many days an account keeps its results. No row: DEFAULT_DAYS.
All are deleted with the account (``ON DELETE CASCADE``).

Encryption: the report quotes the document (dates, amounts, IBAN). ``Fernet``, from
`cryptography`, encrypts it and refuses to decrypt a text that was changed. Its key is
in the environment (TRUSTYFILE_HISTORY_KEY), not next to the database: a copy of the
file alone reads nothing. Without a key nothing is kept, rather than kept in clear.

Deleting: the delay is read when deleting, not written next to each result, so a
shorter one also applies to the results already kept. Every method starts by deleting
what has expired, so none can return it; the site also does it every hour
(`purge`, called by src/web/app.py).

Whose result it is: every method takes the `Account` and puts it in its query. An id
alone, however it was learned, opens nothing.

Example:
    >>> history = HistoryStore("/tmp/api.db", Fernet(Fernet.generate_key()))
    >>> result_id = history.keep(camille, '{"band": "GENUINE"}')
    >>> history.result(camille, result_id).report["band"]
    'GENUINE'
    >>> history.result(neighbour, result_id) is None
    True
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from src.accounts import Account, sign_in_enabled
from src.api_keys import DB_ENV
from src.database import from_text, to_text, utc_now, write_transaction

logger = logging.getLogger(__name__)

# The key made by `Fernet.generate_key()`: 32 random bytes, in base64.
HISTORY_KEY_ENV = "TRUSTYFILE_HISTORY_KEY"

# The delays an account can choose, in days. 0: nothing is kept.
DELAYS = (0, 1, 7, 30)
DEFAULT_DAYS = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kept_results (
    id         TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    report     BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS kept_results_by_account ON kept_results (account_id, created_at);
CREATE TABLE IF NOT EXISTS kept_thumbnails (
    result_id TEXT PRIMARY KEY REFERENCES kept_results(id) ON DELETE CASCADE,
    image     BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS history_delays (
    account_id INTEGER PRIMARY KEY REFERENCES accounts(id) ON DELETE CASCADE,
    days       INTEGER NOT NULL
);
"""
_SELECT = ("SELECT id, created_at, report, image FROM kept_results"
           " LEFT JOIN kept_thumbnails ON result_id = id")


@dataclass(frozen=True)
class KeptResult:
    """One result of the history.

    `text` is the JSON report, as the results page offers it for download. `thumbnail` is a small
    WebP of the first page; None when it could not be drawn, or for a result kept without one.
    """

    id: str
    created_at: datetime
    text: str
    thumbnail: bytes | None = None

    @property
    def report(self) -> dict[str, Any]:
        """The report as a dict (src/report.py: build_report)."""
        return json.loads(self.text)


def _fernet_from_env() -> Fernet | None:
    """The key of the environment, ready to use; None when it is missing or is not a key."""
    key = os.environ.get(HISTORY_KEY_ENV, "").strip()
    if not key:
        return None
    try:
        return Fernet(key)
    except ValueError:  # the wrong length, or not base64. The value itself never goes in the log.
        logger.error("%s is not a Fernet key: no result is kept", HISTORY_KEY_ENV)
        return None


class HistoryStore:
    """The results kept for the accounts, in the SQLite file at `path`, encrypted with `fernet`."""

    def __init__(self, path: str, fernet: Fernet):
        self.path = path
        self._fernet = fernet

    @classmethod
    def from_env(cls) -> HistoryStore | None:
        """The history of the site; None when sign-in is off or without a key: nothing is kept then."""
        fernet = _fernet_from_env() if sign_in_enabled() else None
        return cls(os.environ[DB_ENV].strip(), fernet) if fernet else None

    # --- how long ---------------------------------------------------------

    def days(self, account: Account) -> int:
        """How many days this account keeps its results, one of DELAYS."""
        with _transaction(self.path, utc_now()) as conn:
            return _days(conn, account)

    def set_days(self, account: Account, days: int, now: datetime | None = None) -> None:
        """Choose the delay. The results already kept follow it: those over a shorter one are deleted here.

        Raises:
            ValueError: `days` is not one of DELAYS.
        """
        if days not in DELAYS:
            raise ValueError(f"not a delay: {days}")
        now = now or utc_now()
        with _transaction(self.path, now) as conn:
            conn.execute("INSERT OR REPLACE INTO history_delays (account_id, days) VALUES (?, ?)", (account.id, days))
            _delete_expired(conn, now)

    # --- the results ------------------------------------------------------

    def keep(self, account: Account, text: str, now: datetime | None = None,
             thumbnail: bytes | None = None) -> str | None:
        """Encrypt and keep one report, and the small image of its document.

        Returns:
            Its id, 128 random bits; None when the account keeps nothing (nothing is written).

        Raises:
            sqlite3.IntegrityError: the account was deleted while the document was analysed.
        """
        now = now or utc_now()
        result_id = secrets.token_urlsafe(16)
        with _transaction(self.path, now) as conn:
            # Read in the transaction that writes: a choice made during the analysis counts.
            if _days(conn, account) == 0:
                return None
            conn.execute(
                "INSERT INTO kept_results (id, account_id, created_at, report) VALUES (?, ?, ?, ?)",
                (result_id, account.id, to_text(now), self._fernet.encrypt(text.encode())),
            )
            if thumbnail:
                conn.execute("INSERT INTO kept_thumbnails (result_id, image) VALUES (?, ?)",
                             (result_id, self._fernet.encrypt(thumbnail)))
        return result_id

    def results(self, account: Account, now: datetime | None = None) -> list[KeptResult]:
        """The results of this account, the latest first."""
        with _transaction(self.path, now or utc_now()) as conn:
            rows = conn.execute(
                f"{_SELECT} WHERE account_id = ?"
                " ORDER BY created_at DESC, kept_results.rowid DESC", (account.id,),
            ).fetchall()
        return [result for row in rows if (result := self._decrypt(row))]

    def result(self, account: Account, result_id: str, now: datetime | None = None) -> KeptResult | None:
        """One result of this account; None when it is gone, never existed or belongs to someone else."""
        with _transaction(self.path, now or utc_now()) as conn:
            row = conn.execute(
                f"{_SELECT} WHERE id = ? AND account_id = ?",
                (result_id, account.id),
            ).fetchone()
        return self._decrypt(row) if row else None

    def delete(self, account: Account, result_id: str) -> bool:
        """Delete one result of this account. False when it has no such result."""
        with _transaction(self.path, utc_now()) as conn:
            deleted = conn.execute(
                "DELETE FROM kept_results WHERE id = ? AND account_id = ?", (result_id, account.id),
            )
            return deleted.rowcount > 0

    def delete_all(self, account: Account) -> None:
        """Delete every result of this account. The delay it chose stays."""
        with _transaction(self.path, utc_now()) as conn:
            conn.execute("DELETE FROM kept_results WHERE account_id = ?", (account.id,))

    def _decrypt(self, row: tuple[str, str, bytes, bytes | None]) -> KeptResult | None:
        """The result a row holds; None if this key does not open it (the key was changed).

        The row stays: it leaves with its delay, or the old key put back opens it again.
        """
        try:
            text = self._fernet.decrypt(row[2]).decode()
            thumbnail = self._fernet.decrypt(row[3]) if row[3] else None
        except InvalidToken:
            logger.error("A kept result cannot be decrypted: was %s changed?", HISTORY_KEY_ENV)
            return None
        return KeptResult(row[0], from_text(row[1]), text, thumbnail)


def purge(path: str, now: datetime | None = None) -> None:
    """Delete the expired results of every account. Needs no key: it runs even once the key is gone."""
    with _transaction(path, now or utc_now()):
        pass  # the transaction starts by doing just that


@contextmanager
def _transaction(path: str, now: datetime) -> Iterator[sqlite3.Connection]:
    """A write transaction that starts by deleting what has expired, so that nothing after it can find it."""
    with write_transaction(path, _SCHEMA) as conn:
        _delete_expired(conn, now)
        yield conn


def _delete_expired(conn: sqlite3.Connection, now: datetime) -> None:
    """Delete the results older than the delay their account has now.

    One pass per delay, e.g. for 7 days: the results made 7 days ago or before, of the accounts
    that chose 7. With "keep nothing" (0) that is every result up to now.
    """
    for days in DELAYS:
        conn.execute(
            "DELETE FROM kept_results WHERE created_at <= ? AND ? ="
            " COALESCE((SELECT days FROM history_delays WHERE account_id = kept_results.account_id), ?)",
            (to_text(now - timedelta(days=days)), days, DEFAULT_DAYS),
        )


def _days(conn: sqlite3.Connection, account: Account) -> int:
    row = conn.execute("SELECT days FROM history_delays WHERE account_id = ?", (account.id,)).fetchone()
    return row[0] if row else DEFAULT_DAYS
