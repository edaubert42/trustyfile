"""Accounts, sign-in links and sessions: src/accounts.py, with explicit times.

The pages are tested in tests/test_account_pages.py.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.accounts import (
    ACCOUNT_PER_DAY,
    LINK_TTL,
    SESSION_IDLE_TTL,
    SESSION_TTL,
    UNUSED_TTL,
    Account,
    AccountStore,
    clean_email,
)
from src.api_keys import KEY_PREFIX, PENDING_TTL, KeyStore, hash_key

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
SECOND = timedelta(seconds=1)
EMAIL = "camille@exemple.fr"


@pytest.fixture
def store(tmp_path):
    return AccountStore(str(tmp_path / "api.db"))


def rows(store: AccountStore) -> dict[str, int]:
    """How many rows each table holds, read without going through the store."""
    conn = sqlite3.connect(store.path)
    try:
        return {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("accounts", "sign_in_links", "sessions", "account_usage", "account_keys")}
    finally:
        conn.close()


@pytest.mark.parametrize(("text", "email"), [
    (" Camille@Exemple.fr ", EMAIL),
    ("camille+paie@mail.exemple.co.uk", "camille+paie@mail.exemple.co.uk"),
    ("camille", None),
    ("camille@exemple", None),
    ("camille@exemple.", None),
    ("camille@exemple.fr, autre@exemple.fr", None),
    ("camille@exemple.fr\nautre@exemple.fr", None),
    ("Camille <camille@exemple.fr>", None),
    ("a" * 250 + "@exemple.fr", None),
    ("", None),
])
def test_clean_email(text, email):
    assert clean_email(text) == email


def test_the_first_sign_in_creates_the_account_and_the_next_one_finds_it(store):
    first = store.session_account(store.sign_in(store.create_link(EMAIL, NOW), NOW), NOW)
    later = NOW + timedelta(days=3)
    again = store.session_account(store.sign_in(store.create_link("CAMILLE@exemple.fr", later), later), later)
    assert first == again
    assert (first.email, first.created_at) == (EMAIL, NOW)


def test_asking_for_a_link_creates_no_account(store):
    store.create_link(EMAIL, NOW)
    assert rows(store) == {"accounts": 0, "sign_in_links": 1, "sessions": 0, "account_usage": 0, "account_keys": 0}


def test_opening_the_link_does_not_use_it_up_signing_in_does(store):
    link = store.create_link(EMAIL, NOW)
    assert [store.link_email(link, NOW) for _ in range(3)] == [EMAIL] * 3
    assert store.sign_in(link, NOW)
    assert store.link_email(link, NOW) is None
    assert store.sign_in(link, NOW) is None


def test_two_presses_at_once_open_one_session(store):
    link = store.create_link(EMAIL)
    with ThreadPoolExecutor(8) as pool:
        sessions = list(pool.map(lambda _: store.sign_in(link), range(8)))
    assert sum(session is not None for session in sessions) == 1


def test_a_link_lasts_15_minutes(store):
    link = store.create_link(EMAIL, NOW)
    assert store.link_email(link, NOW + LINK_TTL - SECOND) == EMAIL
    assert store.sign_in(link, NOW + LINK_TTL) is None
    assert rows(store)["sign_in_links"] == 0, "the address leaves with the link"


def test_a_session_ends_after_7_days_without_a_visit(store):
    session = store.sign_in(store.create_link(EMAIL, NOW), NOW)
    visit = NOW + SESSION_IDLE_TTL - SECOND
    assert store.session_account(session, visit)
    assert store.session_account(session, visit + SESSION_IDLE_TTL - SECOND), "counted from the last visit"
    assert store.session_account(session, visit + 2 * SESSION_IDLE_TTL) is None
    assert rows(store)["sessions"] == 0


def test_a_session_lasts_30_days_at_most_even_with_a_visit_a_day(store):
    session = store.sign_in(store.create_link(EMAIL, NOW), NOW)
    for day in range(1, SESSION_TTL.days):
        assert store.session_account(session, NOW + timedelta(days=day))
    assert store.session_account(session, NOW + SESSION_TTL - SECOND)
    assert store.session_account(session, NOW + SESSION_TTL) is None


def test_unknown_link_and_session(store):
    assert store.link_email("guess") is None
    assert store.sign_in("guess") is None
    assert store.session_account("guess") is None


def test_signing_out_closes_this_session_only(store):
    phone, computer = (store.sign_in(store.create_link(EMAIL)) for _ in range(2))
    store.sign_out(phone)
    assert store.session_account(phone) is None
    assert store.session_account(computer)


def test_signing_out_everywhere_closes_the_sessions_of_this_account_only(store):
    phone, computer = (store.sign_in(store.create_link(EMAIL)) for _ in range(2))
    neighbour = store.sign_in(store.create_link("voisin@exemple.fr"))
    camille = store.session_account(phone)
    key = store.create_key(camille)
    store.sign_out_everywhere(camille)
    assert store.session_account(phone) is None and store.session_account(computer) is None
    assert store.session_account(neighbour)
    assert store.key_account(key) == camille


def test_deleting_the_account_leaves_nothing_of_it(store):
    session, other_device = (store.sign_in(store.create_link(EMAIL)) for _ in range(2))
    store.create_link(EMAIL)
    neighbour = store.sign_in(store.create_link("voisin@exemple.fr"))
    for owner in (session, neighbour):
        store.reserve(store.session_account(owner))
        store.create_key(store.session_account(owner))
    store.delete(store.session_account(session))
    assert store.session_account(session) is None
    assert store.session_account(other_device) is None
    assert rows(store) == {"accounts": 1, "sign_in_links": 0, "sessions": 1, "account_usage": 1, "account_keys": 1}
    assert EMAIL.encode() not in Path(store.path).read_bytes(), "overwritten, not only unlinked"
    assert store.session_account(neighbour)


def test_two_years_without_a_visit_delete_the_account(store):
    session = store.sign_in(store.create_link(EMAIL, NOW), NOW)
    visit = NOW + timedelta(days=6)
    assert store.session_account(session, visit)
    store.link_email("any call", visit + UNUSED_TTL - SECOND)
    assert rows(store)["accounts"] == 1, "counted from the last visit, not from the sign-in"
    store.link_email("any call", visit + UNUSED_TTL)
    assert rows(store)["accounts"] == 0


def test_the_database_holds_no_token(store):
    used, waiting = store.create_link(EMAIL), store.create_link("voisin@exemple.fr")
    session = store.sign_in(used)
    dump = "\n".join(sqlite3.connect(store.path).iterdump())
    assert not any(token in dump for token in (used, waiting, session))
    assert hash_key(waiting) in dump and hash_key(session) in dump


def test_the_api_keys_live_in_the_same_file(store):
    secret, key = KeyStore(store.path).create("Acme", monthly_quota=10)
    session = store.sign_in(store.create_link(EMAIL))
    assert KeyStore(store.path).lookup(secret) == key
    assert store.session_account(session)


# --- The analyses of the day --------------------------------------------------


def account(store: AccountStore, email: str = EMAIL, now: datetime = NOW) -> Account:
    return store.session_account(store.sign_in(store.create_link(email, now), now), now)


def test_the_day_stops_at_the_limit_even_after_a_restart(store):
    camille = account(store)
    for left in reversed(range(ACCOUNT_PER_DAY)):
        usage_id, quota = store.reserve(camille, NOW)
        store.confirm(usage_id, pages=1)
        assert quota.remaining == left
    restarted = AccountStore(store.path)
    usage_id, quota = restarted.reserve(camille, NOW)
    assert usage_id is None
    assert quota.resets_at == datetime(2026, 12, 24, tzinfo=timezone.utc)


def test_each_account_has_its_own_count(store):
    camille, neighbour = account(store), account(store, "voisin@exemple.fr")
    for _ in range(ACCOUNT_PER_DAY):
        store.reserve(camille, NOW)
    assert store.reserve(camille, NOW)[0] is None
    assert store.reserve(neighbour, NOW)[1].used == 1


def test_analyses_at_once_cannot_share_the_last_one(store):
    camille = account(store)
    for _ in range(ACCOUNT_PER_DAY - 1):
        store.reserve(camille, NOW)
    with ThreadPoolExecutor(8) as pool:
        taken = list(pool.map(lambda _: AccountStore(store.path).reserve(camille, NOW)[0], range(8)))
    assert sum(usage_id is not None for usage_id in taken) == 1


def test_a_released_analysis_comes_back_and_a_confirmed_one_does_not(store):
    camille = account(store)
    released, _ = store.reserve(camille, NOW)
    store.release(released)
    confirmed, quota = store.reserve(camille, NOW)
    assert quota.used == 1
    store.confirm(confirmed, pages=1)
    store.release(confirmed)
    assert store.reserve(camille, NOW)[1].used == 2


def test_an_analysis_cut_by_a_restart_stops_counting(store):
    camille = account(store)
    done, _ = store.reserve(camille, NOW)
    store.confirm(done, pages=1)
    store.reserve(camille, NOW)  # the process dies here: never confirmed nor released
    assert store.reserve(camille, NOW + PENDING_TTL - SECOND)[1].used == 3
    assert store.reserve(camille, NOW + 2 * PENDING_TTL)[1].used == 2, "the confirmed one, and this one"


def test_a_new_day_starts_from_zero_and_forgets_the_day_before(store):
    late = datetime(2026, 12, 23, 23, 59, 59, tzinfo=timezone.utc)
    camille = account(store, now=late)
    ids = [store.reserve(camille, late)[0] for _ in range(ACCOUNT_PER_DAY)]
    usage_id, quota = store.reserve(camille, late + SECOND)
    assert quota.used == 1 and usage_id not in ids
    store.release(ids[0])  # the analysis of 23:59 failed after midnight: today's count does not move
    assert rows(store)["account_usage"] == 1


def test_the_purge_forgets_the_day_before_without_an_analysis(store):
    camille = account(store)
    store.reserve(camille, NOW)
    midnight = datetime(2026, 12, 24, tzinfo=timezone.utc)
    store.purge(midnight - SECOND)
    assert rows(store)["account_usage"] == 1, "still the same day"
    store.purge(midnight)
    assert rows(store)["account_usage"] == 0


def test_reading_the_count_takes_nothing_and_forgets_the_day_before(store):
    camille = account(store)
    store.confirm(store.reserve(camille, NOW)[0], pages=1)
    assert [store.quota(camille, NOW).used for _ in range(2)] == [1, 1]
    assert store.quota(camille, NOW).remaining == ACCOUNT_PER_DAY - 1
    tomorrow = store.quota(camille, NOW + timedelta(days=1))
    assert (tomorrow.used, tomorrow.resets_at) == (0, datetime(2026, 12, 25, tzinfo=timezone.utc))


# --- The API key --------------------------------------------------------------


def test_the_key_finds_its_account_and_is_never_stored(store):
    camille, neighbour = account(store), account(store, "voisin@exemple.fr")
    assert store.key(camille) is None
    secret = store.create_key(camille, NOW)
    store.create_key(neighbour, NOW)
    assert secret.startswith(KEY_PREFIX)
    assert store.key_account(secret, NOW) == camille
    assert store.key_account(secret + "x", NOW) is None
    assert (store.key(camille).shown, store.key(camille).created_at) == (secret[:12], NOW)
    dump = "\n".join(sqlite3.connect(store.path).iterdump())
    assert secret not in dump and hash_key(secret) in dump


def test_a_new_key_replaces_the_old_one_and_keeps_the_count(store):
    camille = account(store)
    old = store.create_key(camille, NOW)
    store.reserve(store.key_account(old, NOW), NOW)
    new = store.create_key(camille, NOW)
    assert store.key_account(old, NOW) is None
    assert store.quota(store.key_account(new, NOW), NOW).used == 1
    assert rows(store)["account_keys"] == 1


def test_a_revoked_key_leaves_nothing(store):
    camille, neighbour = account(store), account(store, "voisin@exemple.fr")
    secret, other = store.create_key(camille, NOW), store.create_key(neighbour, NOW)
    store.revoke_key(camille)
    assert store.key_account(secret, NOW) is None and store.key(camille) is None
    assert store.key_account(other, NOW) == neighbour


def test_using_the_key_is_a_visit(store):
    """Somebody who only analyses from Claude keeps the account."""
    camille = account(store)
    secret = store.create_key(camille, NOW)
    later = NOW + UNUSED_TTL - SECOND
    assert store.key_account(secret, later) == camille
    assert store.key_account(secret, later + UNUSED_TTL - SECOND) == camille
    assert store.key_account(secret, later + 3 * UNUSED_TTL) is None
