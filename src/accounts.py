"""
Customer accounts: sign in with a link sent by e-mail, no password.

Signing up and signing in are the same gesture: type an address, receive a
link, press the button of the page it opens. Pages: src/web/account.py; the
e-mail: src/web/mail.py.

Storage: three tables in the SQLite file of the API keys (TRUSTYFILE_API_DB):
- ``accounts``: the address, the creation date and the last visit. A row
  exists only once somebody has signed in, so an address typed by someone else
  never becomes an account.
- ``sign_in_links``: the SHA-256 of the link's token, never the token, and the
  address it was sent to. 15 minutes, one use.
- ``sessions``: the SHA-256 of the cookie, never the cookie. 30 days.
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

from src.api_keys import DB_ENV, hash_key
from src.database import from_text, to_text, utc_now, write_transaction

# The key of the service that sends the e-mail (src/web/mail.py).
MAIL_KEY_ENV = "BREVO_API_KEY"

LINK_TTL = timedelta(minutes=15)
SESSION_TTL = timedelta(days=30)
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
    """The accounts, their links and their sessions, in the SQLite file at `path`."""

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
        """Delete the account, its sessions (cascade) and the links sent to its address."""
        with self._transaction(utc_now()) as conn:
            conn.execute("DELETE FROM sign_in_links WHERE email = ?", (account.email,))
            conn.execute("DELETE FROM accounts WHERE id = ?", (account.id,))


def _link_email(conn: sqlite3.Connection, link: str) -> str | None:
    row = conn.execute("SELECT email FROM sign_in_links WHERE link_hash = ?", (hash_key(link),)).fetchone()
    return row[0] if row else None
