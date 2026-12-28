"""
Customer accounts: sign in with a link sent by e-mail, no password; the PDFs of the day; the API key.

Signing up and signing in are the same gesture: type an address, receive a
link, open it. Pages: src/web/account.py; the e-mail: src/web/mail.py.

Storage: five tables in the SQLite file of the API keys (TRUSTYFILE_API_DB):
- ``accounts``: the address, the creation date and the last visit. A row
  exists only once somebody has signed in, so an address typed by someone else
  never becomes an account.
- ``sign_in_links``: the SHA-256 of the link's token, never the token, and the
  address it was sent to. 15 minutes, one use.
- ``sessions``: the SHA-256 of the cookie, never the cookie. It ends after 7 days
  without a visit, 30 days after the sign-in at most.
- ``account_usage``: one row per analysis of the day, account and time, never the document.
  `reserve`, `confirm` and `release` as in KeyStore (src/api_keys.py).
- ``account_keys``: the SHA-256 of the account's API key, never the key, and its first
  characters. One row per account at most: a new key takes the place of the old one. Its
  analyses go in ``account_usage`` with those of the website. The keys made by hand, with
  their monthly quota, are apart: ``api_keys``, in src/api_keys.py.
The tokens are 256 random bits: a plain hash is enough, as for the API keys.

Whatever belongs to an account references ``accounts(id) ON DELETE CASCADE``,
so that deleting the account, by hand or after two years without a visit,
leaves nothing behind. The results it keeps are such rows too: src/history.py.

Example:
    >>> store = AccountStore("/tmp/api.db")
    >>> link = store.create_link("Camille@Exemple.fr")
    >>> store.link_email(link)          # reading the link does not use it up
    'camille@exemple.fr'
    >>> session = store.sign_in(link)   # signing in does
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
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from src.api_keys import DB_ENV, PENDING_TTL, SHOWN_CHARS, Quota, hash_key, new_secret, next_free_day
from src.database import from_text, to_text, utc_now, write_transaction

# The key of the service that sends the e-mail (src/web/mail.py).
MAIL_KEY_ENV = "BREVO_API_KEY"

LINK_TTL = timedelta(minutes=15)
# A session ends at the first of the two: this long after the last visit, this long after the sign-in.
SESSION_IDLE_TTL = timedelta(days=7)
SESSION_TTL = timedelta(days=30)
# Analyses a day with an account, website and API key together; without one, FREE_PER_DAY in src/api_keys.py.
ACCOUNT_PER_DAY = 3
# An account nobody used for this long is deleted (the privacy page says so).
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
    expires_at   TEXT NOT NULL  -- moved forward by each visit
);
CREATE INDEX IF NOT EXISTS sessions_by_account ON sessions (account_id);
-- AUTOINCREMENT: the id of a deleted row never comes back, so a late `release` cannot hit another analysis.
CREATE TABLE IF NOT EXISTS account_usage (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    done       INTEGER NOT NULL DEFAULT 0
);
-- The primary key is the account: it cannot have two keys.
CREATE TABLE IF NOT EXISTS account_keys (
    account_id INTEGER PRIMARY KEY REFERENCES accounts(id) ON DELETE CASCADE,
    key_hash   TEXT NOT NULL UNIQUE,
    shown      TEXT NOT NULL,
    created_at TEXT NOT NULL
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

    @property
    def name(self) -> str:
        """What the header shows: the address before the "@". No name is asked for."""
        return self.email.partition("@")[0]


@dataclass(frozen=True)
class AccountKey:
    """The API key of an account, as "My account" shows it: `shown` is its first characters, e.g. "tf_live_AbCd"."""

    shown: str
    created_at: datetime


class AccountStore:
    """The accounts, their links, sessions, analyses of the day and API keys, in the SQLite file at `path`."""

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

        The site calls it at startup and at every hour, midnight UTC included (src/web/app.py):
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
                (hash_key(session), account_id, to_text(now), to_text(now + SESSION_IDLE_TTL)),
            )
        return session

    # --- the session ------------------------------------------------------

    def session_account(self, session: str, now: datetime | None = None) -> Account | None:
        """Whose session this is, noted as a visit; None if it is not open.

        The visit gives the session SESSION_IDLE_TTL more, never past SESSION_TTL after the sign-in.
        """
        now = now or utc_now()
        with self._transaction(now) as conn:
            row = conn.execute(
                "SELECT account_id, created_at FROM sessions WHERE session_hash = ?", (hash_key(session),),
            ).fetchone()
            if row is None:
                return None
            account_id, signed_in_at = row
            ends_at = min(now + SESSION_IDLE_TTL, from_text(signed_in_at) + SESSION_TTL)
            conn.execute("UPDATE sessions SET expires_at = ? WHERE session_hash = ?", (to_text(ends_at), hash_key(session)))
            return _visit(conn, account_id, now)

    def sign_out(self, session: str) -> None:
        """Close this session; the account's other devices stay signed in."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sessions WHERE session_hash = ?", (hash_key(session),))

    def sign_out_everywhere(self, account: Account) -> None:
        """Close every session of the account, on all its devices. Its API key goes on working."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sessions WHERE account_id = ?", (account.id,))

    def delete(self, account: Account) -> None:
        """Delete the account, its sessions, its count of the day, its API key and its results
        (cascade), and the links sent to its address."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sign_in_links WHERE email = ?", (account.email,))
            conn.execute("DELETE FROM accounts WHERE id = ?", (account.id,))

    # --- the API key ------------------------------------------------------

    def create_key(self, account: Account, now: datetime | None = None) -> str:
        """Give the account a new API key; the one it had stops working.

        Returns:
            The key, to be shown once: only its hash is stored.
        """
        now = now or utc_now()
        secret = new_secret()
        with self._transaction(now) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO account_keys (account_id, key_hash, shown, created_at) VALUES (?, ?, ?, ?)",
                (account.id, hash_key(secret), secret[:SHOWN_CHARS], to_text(now)),
            )
        return secret

    def key(self, account: Account) -> AccountKey | None:
        """The key the account has now, None without one."""
        with self._transaction(utc_now()) as conn:
            row = conn.execute(
                "SELECT shown, created_at FROM account_keys WHERE account_id = ?", (account.id,),
            ).fetchone()
        return AccountKey(row[0], from_text(row[1])) if row else None

    def revoke_key(self, account: Account) -> None:
        """The key stops working, and nothing of it is kept."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM account_keys WHERE account_id = ?", (account.id,))

    def key_account(self, secret: str, now: datetime | None = None) -> Account | None:
        """Whose key this is, noted as a visit; None for an unknown, replaced or revoked key.

        A visit, because somebody who only uses the key must not lose the account after UNUSED_TTL.
        """
        now = now or utc_now()
        with self._transaction(now) as conn:
            row = conn.execute("SELECT account_id FROM account_keys WHERE key_hash = ?", (hash_key(secret),)).fetchone()
            return _visit(conn, row[0], now) if row else None

    # --- the analyses of the day ------------------------------------------

    def quota(self, account: Account, now: datetime | None = None) -> Quota:
        """Where the account stands today, website and API key together. Takes nothing."""
        now = now or utc_now()
        with self._transaction(now) as conn:
            return _quota(conn, account, now)

    def reserve(self, account: Account, now: datetime | None = None) -> tuple[int | None, Quota]:
        """
        Take one of the account's analyses of the day (UTC) for one about to run.

        Returns:
            (usage_id, quota after the reservation), or (None, quota) when none
            is left. Pass usage_id to `confirm` or `release`.
        """
        now = now or utc_now()
        with self._transaction(now) as conn:
            quota = _quota(conn, account, now)
            if quota.remaining == 0:
                return None, quota
            cur = conn.execute(
                "INSERT INTO account_usage (account_id, created_at) VALUES (?, ?)", (account.id, to_text(now)),
            )
            return cur.lastrowid, replace(quota, used=quota.used + 1)

    def confirm(self, usage_id: int, pages: int) -> None:
        """The analysis succeeded: it counts. `pages` is for KeyStore only, nothing here needs it."""
        with self._transaction(utc_now()) as conn:
            conn.execute("UPDATE account_usage SET done = 1 WHERE id = ?", (usage_id,))

    def release(self, usage_id: int) -> None:
        """The analysis did not happen: give it back."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM account_usage WHERE id = ? AND NOT done", (usage_id,))


def _visit(conn: sqlite3.Connection, account_id: int, now: datetime) -> Account:
    """The account with this id; its last visit is now."""
    row = conn.execute(
        "UPDATE accounts SET last_seen_at = ? WHERE id = ? RETURNING id, email, created_at",
        (to_text(now), account_id),
    ).fetchone()
    return Account(row[0], row[1], from_text(row[2]))


def _quota(conn: sqlite3.Connection, account: Account, now: datetime) -> Quota:
    """Count the analyses of the day: the ones done, and the ones still running."""
    _forget_days_before(conn, now)
    (used,) = conn.execute(
        "SELECT COUNT(*) FROM account_usage WHERE account_id = ? AND (done OR created_at > ?)",
        (account.id, to_text(now - PENDING_TTL)),
    ).fetchone()
    return Quota(limit=ACCOUNT_PER_DAY, used=used, resets_at=next_free_day(now))


def _forget_days_before(conn: sqlite3.Connection, now: datetime) -> None:
    """The days before are of no use to the count: nothing of them is kept."""
    today = next_free_day(now) - timedelta(days=1)  # this morning, 00:00 UTC
    conn.execute("DELETE FROM account_usage WHERE created_at < ?", (to_text(today),))


def _link_email(conn: sqlite3.Connection, link: str) -> str | None:
    row = conn.execute("SELECT email FROM sign_in_links WHERE link_hash = ?", (hash_key(link),)).fetchone()
    return row[0] if row else None
