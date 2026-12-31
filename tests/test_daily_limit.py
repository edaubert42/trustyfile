"""The free PDFs of the day: 1 without an account, 3 with one, on the website and with its API key.

Driven in-process through TestClient, like tests/test_web_pages.py. The counts on
their own: tests/test_accounts.py (accounts) and tests/test_api_keys.py (addresses).
"""

from __future__ import annotations

import dataclasses
import functools
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

import src.web.app as web_app
import src.web.documents as documents
from src.accounts import ACCOUNT_PER_DAY, MAIL_KEY_ENV, AccountStore
from src.api_keys import DB_ENV, FreeUse, KeyStore
from src.batch import BatchItem
from src.database import utc_now
from src.web import limited
from src.web.account import SESSION_COOKIE
from src.web.api.limits import free_use
from src.web.pages import upload
from src.web.store import store
from src.web.views.limit import limit_html
from tests.test_web_pages import _pdf_with_pages, _upload, client  # noqa: F401 (fixture)

PDF = _pdf_with_pages(1)
NOT_A_PDF = ("notes.pdf", b"not a pdf")


@functools.cache
def _analysis(data: bytes, lang: str) -> BatchItem:
    return documents.analyse_item("", data, lang)


def analyse_once(name: str, data: bytes, lang: str, document_type: str | None = None) -> BatchItem:
    """The real analysis, kept: these tests send the same PDF dozens of times and count the sends."""
    return dataclasses.replace(_analysis(data, lang), name=name)


@pytest.fixture(autouse=True)
def accounts(client, tmp_path, monkeypatch) -> AccountStore:  # noqa: F811
    """Sign-in is on, nobody has used anything today."""
    monkeypatch.setenv(DB_ENV, str(tmp_path / "api.db"))
    monkeypatch.setenv(MAIL_KEY_ENV, "xkeysib-test")
    monkeypatch.setattr(free_use, "__dict__", vars(FreeUse()))
    monkeypatch.setattr(upload, "analyse_item", analyse_once)
    return AccountStore.from_env()


def signed_in(accounts: AccountStore, email: str = "camille@exemple.fr") -> TestClient:
    """The browser of this account, behind the same address as every other client here."""
    browser = TestClient(web_app.app, follow_redirects=False)
    browser.cookies.set(SESSION_COOKIE, accounts.sign_in(accounts.create_link(email)))
    return browser


def statuses(browser: TestClient, count: int) -> list[int]:
    return [_upload(browser, (f"{n}.pdf", PDF)).status_code for n in range(count)]


def problems(location: str) -> list[str | None]:
    return [file.item.problem for file in store.get(location.split("?")[0].split("/")[-1]).files]


# --- One file at a time -------------------------------------------------------


def test_without_an_account_the_second_pdf_is_refused_and_the_account_offered(client):  # noqa: F811
    assert statuses(client, 1) == [303]
    refused = _upload(client, ("<b>c</b>.pdf", PDF))
    assert refused.status_code == 429
    assert "Votre PDF gratuit du jour est utilisé" in refused.text
    assert '<a class="tf-pr-btn" href="/compte">Créer un compte gratuit</a>' in refused.text
    assert "Demander une clé" not in refused.text, "the account takes the place of the key asked by e-mail"
    assert "&lt;b&gt;c&lt;/b&gt;.pdf" in refused.text and "<b>c</b>" not in refused.text
    assert "/assets/pricing.css?v=" in refused.text


def test_with_an_account_the_fourth_pdf_is_refused_even_after_a_restart(client, accounts, monkeypatch):  # noqa: F811
    browser = signed_in(accounts)
    assert statuses(browser, ACCOUNT_PER_DAY) == [303] * ACCOUNT_PER_DAY
    monkeypatch.setattr(free_use, "__dict__", vars(FreeUse()))  # what a restart forgets
    refused = _upload(browser, ("d.pdf", PDF))
    assert refused.status_code == 429
    assert "Vos 3 PDF gratuits du jour sont utilisés" in refused.text
    assert "Créer un compte" not in refused.text and "Demander une clé" in refused.text
    assert "connexion internet" not in refused.text, "an account shares its limit with nobody"


def test_two_accounts_and_a_visitor_behind_one_address_count_apart(client, accounts):  # noqa: F811
    camille, neighbour = signed_in(accounts), signed_in(accounts, "voisin@exemple.fr")
    assert statuses(camille, ACCOUNT_PER_DAY + 1)[-1] == 429
    assert statuses(neighbour, ACCOUNT_PER_DAY + 1) == [303] * ACCOUNT_PER_DAY + [429]
    assert statuses(client, 2) == [303, 429]


def test_the_website_and_the_api_share_the_count_of_an_address(client):  # noqa: F811
    from_the_api = client.post("/api/v1/analyze", files={"file": ("b.pdf", PDF)}, params={"external": "false"})
    assert from_the_api.status_code == 200, from_the_api.text
    assert statuses(client, 1) == [429]


def test_uploads_at_once_cannot_share_the_last_pdf(accounts):
    browser = signed_in(accounts)
    assert statuses(browser, ACCOUNT_PER_DAY - 1) == [303] * (ACCOUNT_PER_DAY - 1)
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda name: _upload(browser, (name, PDF)).status_code, ("a.pdf", "b.pdf")))
    assert sorted(answers) == [303, 429]


# --- With the API key of the account ------------------------------------------


def from_the_api(secret: str, data: bytes = PDF):
    return TestClient(web_app.app).post(
        "/api/v1/analyze", files={"file": ("k.pdf", data)}, params={"external": "false"},
        headers={"Authorization": f"Bearer {secret}"},
    )


def usage(secret: str):
    return TestClient(web_app.app).get("/api/v1/usage", headers={"Authorization": f"Bearer {secret}"})


def test_the_website_and_the_key_take_from_the_same_three(accounts):
    browser = signed_in(accounts)
    camille = accounts.session_account(browser.cookies[SESSION_COOKIE])
    secret = accounts.create_key(camille)
    assert usage(secret).json()["used"] == 0
    assert statuses(browser, 2) == [303, 303]
    assert from_the_api(secret, b"not a pdf").status_code == 415, "refused: takes nothing"

    third = from_the_api(secret)
    assert third.status_code == 200, third.text
    assert (third.headers["x-quota-limit"], third.headers["x-quota-remaining"]) == ("3", "0")

    fourth = from_the_api(secret)
    assert fourth.status_code == 429 and fourth.json()["error"]["code"] == "QUOTA_EXCEEDED"
    assert "website and API together" in fourth.json()["error"]["message"]
    assert "monthly" not in fourth.json()["error"]["message"]
    assert 1 <= int(fourth.headers["retry-after"]) <= 24 * 3600
    assert statuses(browser, 1) == [429]

    seen = usage(secret)
    assert (seen.json()["daily_quota"], seen.json()["used"], seen.json()["remaining"]) == (3, 3, 0)
    assert seen.json()["key"] == secret[:12] and "camille" not in seen.text
    # A new key gives no new analyses.
    assert from_the_api(accounts.create_key(camille)).status_code == 429


def test_a_replaced_revoked_or_deleted_key_is_refused_at_once(accounts):
    camille = accounts.session_account(signed_in(accounts).cookies[SESSION_COOKIE])

    def refused(secret: str) -> bool:
        answers = from_the_api(secret), usage(secret)
        return all(answer.status_code == 401 and answer.json()["error"]["code"] == "API_KEY_INVALID"
                   for answer in answers)

    old = accounts.create_key(camille)
    new = accounts.create_key(camille)
    assert refused(old) and usage(new).status_code == 200
    accounts.revoke_key(camille)
    assert refused(new)
    last = accounts.create_key(camille)
    assert usage(last).status_code == 200
    accounts.delete(camille)
    assert refused(last)


def test_a_key_made_by_hand_keeps_its_monthly_quota(accounts):
    """Even for a customer who also has an account with the same address."""
    browser = signed_in(accounts)
    secret, _ = KeyStore(accounts.path).create("Acme", monthly_quota=5, email="camille@exemple.fr")
    assert statuses(browser, ACCOUNT_PER_DAY + 1)[-1] == 429
    assert [from_the_api(secret).status_code for _ in range(4)] == [200] * 4
    body = usage(secret).json()
    assert (body["name"], body["monthly_quota"], body["used"], body["remaining"]) == ("Acme", 5, 4, 1)
    assert "daily_quota" not in body


# --- What does not count ------------------------------------------------------


@pytest.mark.parametrize("with_account", [False, True])
@pytest.mark.parametrize("error", [RuntimeError("boom"), limited.Stopped("over 30 s")])
def test_refused_failed_and_sample_documents_do_not_count(client, accounts, monkeypatch, with_account, error):  # noqa: F811
    browser = signed_in(accounts) if with_account else client
    for _ in range(ACCOUNT_PER_DAY):
        assert _upload(browser, NOT_A_PDF).status_code == 415
        assert browser.get("/demo").status_code == 200

    def fail(*args, **kwargs):
        raise error

    with monkeypatch.context() as broken:
        broken.setattr(upload, "to_document", fail)  # analysed, but no results page
        assert set(statuses(browser, ACCOUNT_PER_DAY)) <= {422, 500}
    allowed = ACCOUNT_PER_DAY if with_account else 1
    assert statuses(browser, allowed + 1) == [303] * allowed + [429]


def test_a_count_that_fails_does_not_cost_the_report(accounts, monkeypatch):
    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(AccountStore, "confirm", locked)
    assert statuses(signed_in(accounts), 1) == [303]


# --- Several files ------------------------------------------------------------


def test_a_batch_without_an_account_analyses_one_pdf_and_offers_the_account(client):  # noqa: F811
    location = _upload(client, NOT_A_PDF, ("a.pdf", PDF), ("b.pdf", PDF)).headers["location"]
    assert problems(location) == ["not_a_pdf", None, "free_limit"]
    page = client.get(location).text
    assert "La limite gratuite du jour est atteinte" in page
    assert '<a href="/compte">Créer un compte gratuit</a>' in page
    assert "FREE_LIMIT" in client.get(location.split("?")[0] + "/report.json?lang=fr").text


def test_a_batch_with_an_account_analyses_what_is_left(accounts):
    browser = signed_in(accounts)
    assert statuses(browser, 1) == [303]
    location = _upload(browser, *[(f"{n}.pdf", PDF) for n in range(3)]).headers["location"]
    assert problems(location) == [None, None, "free_limit"]
    assert "Créer un compte" not in browser.get(location).text


def test_a_batch_within_the_limit_offers_nothing(client):  # noqa: F811
    location = _upload(client, NOT_A_PDF, ("a.pdf", PDF)).headers["location"]
    assert "Créer un compte" not in client.get(location).text


def test_a_file_that_is_not_a_pdf_says_so_when_nothing_is_left(client):  # noqa: F811
    assert statuses(client, 1) == [303]
    assert _upload(client, NOT_A_PDF).status_code == 415
    location = _upload(client, NOT_A_PDF, ("a.pdf", PDF)).headers["location"]
    assert problems(location) == ["not_a_pdf", "free_limit"]


def test_a_batch_with_nothing_left_is_the_limit_page(client):  # noqa: F811
    assert statuses(client, 1) == [303]
    several = _upload(client, ("d.pdf", PDF), ("e.pdf", PDF))
    assert several.status_code == 429 and "Vos 2 fichiers n'ont pas été analysés" in several.text


# --- The page -----------------------------------------------------------------


@pytest.mark.parametrize("wait, text", [
    (timedelta(hours=8, minutes=31, seconds=5), "8 h 32 min"),
    (timedelta(hours=2), "2 h"),
    (timedelta(seconds=20), "1 min"),
])
def test_the_limit_page_says_how_long_to_wait(wait, text):
    for lang in ("fr", "en"):
        for signed in (False, True):
            page = limit_html(["a.pdf"], wait, lang, signed_in=signed, offer_account=True)
            assert f"<strong>{text}</strong>" in page and "None" not in page  # None: a tool link that is gone


def test_no_account_is_offered_when_sign_in_is_off(client, monkeypatch):  # noqa: F811
    monkeypatch.delenv(MAIL_KEY_ENV)
    assert statuses(client, 1) == [303]
    refused = _upload(client, ("b.pdf", PDF)).text
    assert "/compte" not in refused and "Demander une clé" in refused


# --- What is kept -------------------------------------------------------------


def test_starting_the_site_forgets_the_analyses_of_the_days_before(accounts, monkeypatch):
    monkeypatch.setattr(limited, "warm_up", lambda: None)
    camille = accounts.session_account(accounts.sign_in(accounts.create_link("camille@exemple.fr")))
    accounts.reserve(camille, utc_now() - timedelta(days=1))

    def left() -> int:
        conn = sqlite3.connect(accounts.path)
        try:
            return conn.execute("SELECT COUNT(*) FROM account_usage").fetchone()[0]
        finally:
            conn.close()

    assert left() == 1
    with TestClient(web_app.app):
        deadline = time.monotonic() + 5
        while left() and time.monotonic() < deadline:
            time.sleep(0.01)
    assert left() == 0
