"""
Customer accounts: sign in with a link sent by e-mail, no password; the PDFs of the day.

Signing up and signing in are the same gesture: type an address, receive a
link, press the button of the page it opens. Pages: src/web/account.py; the
e-mail: src/web/mail.py.

Storage: four tables in the SQLite file of the API keys (TRUSTYFILE_API_DB):
- ``accounts``: the address, the creation date and the last visit. A row
  exists only once somebody has signed in, so an address typed by someone else
  never becomes an account.
- ``sign_in_links``: the SHA-256 of the link's token, never the token, and the
  address it was sent to. 15 minutes, one use.
- ``sessions``: the SHA-256 of the cookie, never the cookie. 30 days.
- ``account_usage``: one row per analysis of the day, account and time, never the document.
  `reserve`, `confirm` and `release` as in KeyStore (src/api_keys.py).
Both tokens are 256 random bits: a plain hash is enough, as for the API keys.

Whatever belongs to an account references ``accounts(id) ON DELETE CASCADE``,
so that deleting the account, by hand or after two years without a visit,
leaves nothing behind.

Example:
    >>> store = AccountStore("/tmp/api.db")
    >>> link = store.create_link("Camille@Exemple.fr")
    >>> store.link_email(link)          # opening the link does not use it up
    'camille@exemple.fr'
    >>> session = store.sign_in(link)   # the button does
    >>> store.sign_in(link) is None
    True
    >>> store.session_account(session).email
    'camille@exemple.fr'
"""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.api_keys import DB_ENV, PENDING_TTL, Quota, hash_key, next_free_day
from src.database import from_text, to_text, utc_now, write_transaction

# The key of the service that sends the e-mail (src/web/mail.py).
MAIL_KEY_ENV = "BREVO_API_KEY"

LINK_TTL = timedelta(minutes=15)
SESSION_TTL = timedelta(days=30)
# Analyses a day with an account; without one, FREE_PER_DAY in src/api_keys.py.
ACCOUNT_PER_DAY = 3
# An account nobody opened for this long is deleted (the privacy page says so).
UNUSED_TTL = timedelta(days=2 * 365)

# One address, and nothing that could make it two or add a name to it. Whether
# it exists is for the e-mail to say.
_EMAIL_RE = re.compile(r"[^@\s,;:<>()\[\]\"\\]+@[^@\s,;:<>()\[\]\"\\]+\.[^@\s,;:<>()\[\]\"\\.]+")
MAX_EMAIL_CHARS = 254

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    email        TEXT NOT NULL UNIQUE,
    created_at   TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sign_in_links (
    link_hash  TEXT PRIMARY KEY,
    email      TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_hash TEXT PRIMARY KEY,
    account_id   INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created_at   TEXT NOT NULL,
    expires_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_by_account ON sessions (account_id);
-- AUTOINCREMENT: the id of a deleted row never comes back, so a late `release` cannot hit another analysis.
CREATE TABLE IF NOT EXISTS account_usage (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    done       INTEGER NOT NULL DEFAULT 0
);
"""


def sign_in_enabled() -> bool:
    """False without the database or the e-mail key: every trace of the accounts is then hidden."""
    return all(os.environ.get(name, "").strip() for name in (DB_ENV, MAIL_KEY_ENV))


def clean_email(text: str) -> str | None:
    """The address as it is stored (lower case), or None when it is not one.

    Example:
        >>> clean_email(" Camille@Exemple.fr "), clean_email("camille"), clean_email("a@b.fr, c@d.fr")
        ('camille@exemple.fr', None, None)
    """
    email = text.strip().lower()
    return email if len(email) <= MAX_EMAIL_CHARS and _EMAIL_RE.fullmatch(email) else None


@dataclass(frozen=True)
class Account:
    """One customer."""

    id: int
    email: str
    created_at: datetime


class AccountStore:
    """The accounts, their links, their sessions and their analyses of the day, in the SQLite file at `path`."""

    def __init__(self, path: str):
        self.path = path

    @classmethod
    def from_env(cls) -> AccountStore:
        """The store named by TRUSTYFILE_API_DB; only call it when `sign_in_enabled`."""
        return cls(os.environ[DB_ENV].strip())

    @contextmanager
    def _transaction(self, now: datetime) -> Iterator[sqlite3.Connection]:
        """A write transaction that starts by deleting what has expired, so
        that no method below can find it."""
        with write_transaction(self.path, _SCHEMA) as conn:
            conn.execute("DELETE FROM sign_in_links WHERE expires_at <= ?", (to_text(now),))
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (to_text(now),))
            conn.execute("DELETE FROM accounts WHERE last_seen_at <= ?", (to_text(now - UNUSED_TTL),))
            yield conn

    def purge(self, now: datetime | None = None) -> None:
        """Delete what has expired, the analyses of the days before included.

        The site calls it at startup and at each midnight UTC (src/web/app.py):
        nothing has to happen on an account for yesterday's rows to go.
        """
        now = now or utc_now()
        with self._transaction(now) as conn:
            _forget_days_before(conn, now)

    # --- the link ---------------------------------------------------------

    def create_link(self, email: str, now: datetime | None = None) -> str:
        """A new sign-in token for this address, to be sent there and nowhere else.

        The links sent before it stay good: people open the wrong e-mail.
        """
        now = now or utc_now()
        link = secrets.token_urlsafe(32)
        with self._transaction(now) as conn:
            conn.execute(
                "INSERT INTO sign_in_links (link_hash, email, expires_at) VALUES (?, ?, ?)",
                (hash_key(link), email.lower(), to_text(now + LINK_TTL)),
            )
        return link

    def link_email(self, link: str, now: datetime | None = None) -> str | None:
        """The address this link signs in, without using the link up; None if it is not good any more."""
        with self._transaction(now or utc_now()) as conn:
            return _link_email(conn, link)

    def sign_in(self, link: str, now: datetime | None = None) -> str | None:
        """Use the link up and open a session, creating the account the first time.

        Returns:
            The session token, for the cookie; None for a used, expired or unknown link.
        """
        now = now or utc_now()
        session = secrets.token_urlsafe(32)
        with self._transaction(now) as conn:
            email = _link_email(conn, link)
            if email is None:
                return None
            # Every link of the address: the ones left in the mailbox have no use now.
            conn.execute("DELETE FROM sign_in_links WHERE email = ?", (email,))
            (account_id,) = conn.execute(
                "INSERT INTO accounts (email, created_at, last_seen_at) VALUES (?, ?, ?)"
                " ON CONFLICT (email) DO UPDATE SET last_seen_at = excluded.last_seen_at RETURNING id",
                (email, to_text(now), to_text(now)),
            ).fetchone()
            conn.execute(
                "INSERT INTO sessions (session_hash, account_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (hash_key(session), account_id, to_text(now), to_text(now + SESSION_TTL)),
            )
        return session

    # --- the session ------------------------------------------------------

    def session_account(self, session: str, now: datetime | None = None) -> Account | None:
        """Whose session this is, noted as a visit; None if it is not open."""
        now = now or utc_now()
        with self._transaction(now) as conn:
            row = conn.execute(
                "UPDATE accounts SET last_seen_at = ?"
                " WHERE id = (SELECT account_id FROM sessions WHERE session_hash = ?)"
                " RETURNING id, email, created_at",
                (to_text(now), hash_key(session)),
            ).fetchone()
        return Account(row[0], row[1], from_text(row[2])) if row else None

    def sign_out(self, session: str) -> None:
        """Close this session; the account's other devices stay signed in."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sessions WHERE session_hash = ?", (hash_key(session),))

    def delete(self, account: Account) -> None:
        """Delete the account, its sessions and its count of the day (cascade), and the links sent to its address."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sign_in_links WHERE email = ?", (account.email,))
            conn.execute("DELETE FROM accounts WHERE id = ?", (account.id,))

    # --- the analyses of the day ------------------------------------------

    def reserve(self, account: Account, now: datetime | None = None) -> tuple[int | None, Quota]:
        """
        Take one of the account's analyses of the day (UTC) for one about to run.

        Returns:
            (usage_id, quota after the reservation), or (None, quota) when none
            is left. Pass usage_id to `confirm` or `release`.
        """
        now = now or utc_now()
        resets_at = next_free_day(now)
        with self._transaction(now) as conn:
            _forget_days_before(conn, now)
            (used,) = conn.execute(
                "SELECT COUNT(*) FROM account_usage WHERE account_id = ? AND (done OR created_at > ?)",
                (account.id, to_text(now - PENDING_TTL)),
            ).fetchone()
            if used >= ACCOUNT_PER_DAY:
                return None, Quota(limit=ACCOUNT_PER_DAY, used=used, resets_at=resets_at)
            cur = conn.execute(
                "INSERT INTO account_usage (account_id, created_at) VALUES (?, ?)", (account.id, to_text(now)),
            )
            return cur.lastrowid, Quota(limit=ACCOUNT_PER_DAY, used=used + 1, resets_at=resets_at)

    def confirm(self, usage_id: int, pages: int) -> None:
        """The analysis succeeded: it counts. `pages` is for KeyStore only, nothing here needs it."""
        with self._transaction(utc_now()) as conn:
            conn.execute("UPDATE account_usage SET done = 1 WHERE id = ?", (usage_id,))

    def release(self, usage_id: int) -> None:
        """The analysis did not happen: give it back."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM account_usage WHERE id = ? AND NOT done", (usage_id,))


def _forget_days_before(conn: sqlite3.Connection, now: datetime) -> None:
    """The days before are of no use to the count: nothing of them is kept."""
    today = next_free_day(now) - timedelta(days=1)  # this morning, 00:00 UTC
    conn.execute("DELETE FROM account_usage WHERE created_at < ?", (to_text(today),))


def _link_email(conn: sqlite3.Connection, link: str) -> str | None:
    row = conn.execute("SELECT email FROM sign_in_links WHERE link_hash = ?", (hash_key(link),)).fetchone()
    return row[0] if row else None
