"""The results an account keeps: src/history.py, with explicit times.

The pages and who may read what: tests/test_history_pages.py.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from src.accounts import MAIL_KEY_ENV, Account, AccountStore
from src.api_keys import DB_ENV
from src.history import DEFAULT_DAYS, HISTORY_KEY_ENV, HistoryStore, purge

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
SECOND, DAY = timedelta(seconds=1), timedelta(days=1)
REPORT = json.dumps({"file": {"name": "loyer-camille.pdf"}, "summary": {"verdict": "« 1 025,00 € » a été cachée."}},
                    ensure_ascii=False)


@pytest.fixture
def accounts(tmp_path) -> AccountStore:
    return AccountStore(str(tmp_path / "api.db"))


@pytest.fixture
def history(accounts) -> HistoryStore:
    return HistoryStore(accounts.path, Fernet(Fernet.generate_key()))


def account(accounts: AccountStore, email: str = "camille@exemple.fr") -> Account:
    return accounts.session_account(accounts.sign_in(accounts.create_link(email)))


def kept(history: HistoryStore) -> int:
    """How many results the file holds, read without going through the store."""
    conn = sqlite3.connect(history.path)
    try:
        return conn.execute("SELECT COUNT(*) FROM kept_results").fetchone()[0]
    finally:
        conn.close()


def test_a_result_comes_back_as_it_was_the_latest_first(accounts, history):
    camille = account(accounts)
    first, second = history.keep(camille, REPORT, NOW), history.keep(camille, "{}", NOW)
    assert first != second and len(first) == 22
    assert [result.id for result in history.results(camille, NOW)] == [second, first]
    result = history.result(camille, first, NOW)
    assert (result.text, result.created_at) == (REPORT, NOW)
    assert result.report["file"]["name"] == "loyer-camille.pdf"


def test_the_file_holds_neither_the_name_nor_an_amount(accounts, history):
    camille = account(accounts)
    history.keep(camille, REPORT)
    data = Path(history.path).read_bytes()
    for clear in ("loyer", "1 025,00", "verdict"):
        assert clear.encode() not in data
    assert history.results(camille)[0].text == REPORT


def test_the_image_is_encrypted_and_leaves_with_its_result(accounts, history):
    camille = account(accounts)
    with_image = history.keep(camille, REPORT, NOW, thumbnail=b"RIFF-image")
    without = history.keep(camille, REPORT, NOW + SECOND)
    assert [result.thumbnail for result in history.results(camille, NOW)] == [None, b"RIFF-image"]
    assert b"RIFF-image" not in Path(history.path).read_bytes()

    def images() -> int:
        conn = sqlite3.connect(history.path)
        try:
            return conn.execute("SELECT COUNT(*) FROM kept_thumbnails").fetchone()[0]
        finally:
            conn.close()

    assert images() == 1
    purge(history.path, NOW + DAY)  # its time is over, not the other one's
    assert images() == 0 and history.result(camille, with_image, NOW + DAY) is None
    assert history.result(camille, without, NOW + DAY)


def test_a_database_from_before_the_images_still_opens(accounts, history):
    camille = account(accounts)
    result_id = history.keep(camille, REPORT, NOW)
    with sqlite3.connect(history.path) as conn:
        conn.execute("DROP TABLE kept_thumbnails")
    assert history.result(camille, result_id, NOW).thumbnail is None


def test_nobody_else_reads_or_deletes_it(accounts, history):
    camille, neighbour = account(accounts), account(accounts, "voisin@exemple.fr")
    result_id = history.keep(camille, REPORT)
    assert history.results(neighbour) == [] and history.result(neighbour, result_id) is None
    assert history.delete(neighbour, result_id) is False
    history.delete_all(neighbour)
    history.set_days(neighbour, 0)
    assert history.result(camille, result_id)
    assert history.delete(camille, result_id) is True
    assert history.delete(camille, result_id) is False
    assert kept(history) == 0


@pytest.mark.parametrize("days", [None, 1, 7, 30])
def test_a_result_leaves_the_database_when_its_delay_ends(accounts, history, days):
    camille, neighbour = account(accounts), account(accounts, "voisin@exemple.fr")
    history.set_days(neighbour, 30, NOW)
    if days:
        history.set_days(camille, days, NOW)
    end = NOW + (days or DEFAULT_DAYS) * DAY
    result_id = history.keep(camille, REPORT, NOW)
    history.keep(neighbour, REPORT, end - SECOND)
    purge(history.path, end - SECOND)
    assert kept(history) == 2
    purge(history.path, end)
    assert kept(history) == 1, "the neighbour's delay is their own"
    assert history.result(camille, result_id, end) is None


def test_an_expired_result_is_not_shown_before_the_hourly_clean_up(accounts, history):
    camille = account(accounts)
    result_id = history.keep(camille, REPORT, NOW)
    assert history.result(camille, result_id, NOW + DAY - SECOND)
    assert history.result(camille, result_id, NOW + DAY) is None
    history.keep(camille, REPORT, NOW)
    assert history.results(camille, NOW + DAY) == []


def test_a_shorter_delay_applies_at_once_to_what_is_kept(accounts, history):
    camille = account(accounts)
    history.set_days(camille, 30, NOW)
    for age in (0, 2, 10):
        history.keep(camille, REPORT, NOW - age * DAY)
    assert kept(history) == 3
    history.set_days(camille, 7, NOW)
    assert kept(history) == 2
    history.set_days(camille, 0, NOW)
    assert kept(history) == 0


def test_a_longer_delay_brings_nothing_back(accounts, history):
    camille = account(accounts)
    history.keep(camille, REPORT, NOW)
    history.set_days(camille, 30, NOW + DAY)
    assert kept(history) == 0


def test_keep_nothing_writes_nothing(accounts, history):
    camille = account(accounts)
    history.set_days(camille, 0)
    before = Path(history.path).read_bytes()
    assert history.keep(camille, REPORT) is None
    assert Path(history.path).read_bytes() == before


@pytest.mark.parametrize("days", [-1, 2, 365])
def test_only_the_delays_of_the_page(accounts, history, days):
    camille = account(accounts)
    with pytest.raises(ValueError):
        history.set_days(camille, days)
    assert history.days(camille) == DEFAULT_DAYS


def test_deleting_the_account_deletes_its_results(accounts, history):
    camille, neighbour = account(accounts), account(accounts, "voisin@exemple.fr")
    history.set_days(camille, 30)
    for owner in (camille, neighbour):
        history.keep(owner, REPORT)
    accounts.delete(camille)
    assert kept(history) == 1
    with pytest.raises(sqlite3.IntegrityError):  # the account went while its PDF was analysed
        history.keep(camille, REPORT)
    assert history.days(account(accounts)) == DEFAULT_DAYS, "a new account starts from the default"


def test_another_key_reads_nothing_and_destroys_nothing(accounts, history, caplog):
    caplog.set_level("ERROR")
    camille = account(accounts)
    result_id = history.keep(camille, REPORT)
    other = HistoryStore(history.path, Fernet(Fernet.generate_key()))
    assert other.results(camille) == [] and other.result(camille, result_id) is None
    assert HISTORY_KEY_ENV in caplog.text and result_id not in caplog.text
    assert history.result(camille, result_id).text == REPORT


def test_the_key_comes_from_the_environment(monkeypatch, tmp_path, caplog):
    caplog.set_level("ERROR")
    monkeypatch.setenv(DB_ENV, str(tmp_path / "api.db"))
    monkeypatch.setenv(MAIL_KEY_ENV, "xkeysib-test")
    monkeypatch.delenv(HISTORY_KEY_ENV, raising=False)
    assert HistoryStore.from_env() is None
    monkeypatch.setenv(HISTORY_KEY_ENV, "too-short")
    assert HistoryStore.from_env() is None
    assert HISTORY_KEY_ENV in caplog.text and "too-short" not in caplog.text
    monkeypatch.setenv(HISTORY_KEY_ENV, Fernet.generate_key().decode())
    assert HistoryStore.from_env()
    monkeypatch.delenv(MAIL_KEY_ENV)
    assert HistoryStore.from_env() is None, "no sign-in, no history"
