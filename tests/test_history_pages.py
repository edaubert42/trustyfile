"""The history of results on the website: what is kept after an upload, and who can reach it.

Driven in-process through TestClient, like tests/test_daily_limit.py. The storage on
its own, with explicit times: tests/test_history.py.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import io
import json
import logging
import re
import sqlite3
import time
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

import src.web.app as web_app
import src.web.documents as documents
from src.accounts import MAIL_KEY_ENV, AccountStore
from src.api_keys import DB_ENV
from src.batch import BatchItem
from src.database import to_text, utc_now
from src.history import DELAYS, HISTORY_KEY_ENV, HistoryStore
from src.models import ModuleResult
from src.web.account import SESSION_COOKIE
from src.web.pages import upload
from src.web.views.account import COPY, NOTICES, PATHS, RESULT_PATHS
from tests.test_web_pages import DEMO_PDF, _jpeg, _upload, client  # noqa: F401 (fixture)

SITE = "https://testserver"
FROM_US = {"sec-fetch-site": "same-origin"}
NAME = "loyer-camille.pdf"
# An amount the report of the sample invoice quotes.
AMOUNT = "2 025,00"
LANGS = ("fr", "en")


@functools.cache
def _analysis(data: bytes, lang: str) -> BatchItem:
    return documents.analyse_item(NAME, data, lang)


@pytest.fixture(autouse=True)
def accounts(client, tmp_path, monkeypatch) -> AccountStore:  # noqa: F811
    """Sign-in and the history are on, the database is empty; one real analysis serves every test."""
    monkeypatch.setenv(DB_ENV, str(tmp_path / "api.db"))
    monkeypatch.setenv(MAIL_KEY_ENV, "xkeysib-test")
    monkeypatch.setenv(HISTORY_KEY_ENV, Fernet.generate_key().decode())
    monkeypatch.setattr(upload, "analyse_item", lambda name, data, lang, document_type=None: _analysis(data, lang))
    return AccountStore.from_env()


def visitor() -> TestClient:
    return TestClient(web_app.app, base_url=SITE, follow_redirects=False)


def signed_in(accounts: AccountStore, email: str = "camille@exemple.fr") -> TestClient:
    browser = visitor()
    browser.cookies.set(SESSION_COOKIE, accounts.sign_in(accounts.create_link(email)))
    return browser


def analyse(browser: TestClient, lang: str = "fr") -> None:
    assert _upload(browser, (NAME, DEMO_PDF.read_bytes()), lang=lang).status_code == 303


def ids(browser: TestClient, lang: str = "fr") -> list[str]:
    """The results "My account" lists."""
    return re.findall(rf'href="{PATHS[lang]["account"]}/result\w*/([\w-]+)"', browser.get(PATHS[lang]["account"]).text)


def rows(accounts: AccountStore) -> int:
    conn = sqlite3.connect(accounts.path)
    try:
        return conn.execute("SELECT COUNT(*) FROM kept_results").fetchone()[0]
    except sqlite3.OperationalError:  # no table: nothing was ever kept
        return 0
    finally:
        conn.close()


def choose(browser: TestClient, days: object, lang: str = "fr"):
    return browser.post(PATHS[lang]["keep_days"], data={"days": days}, headers=FROM_US)


# --- One's own results ----------------------------------------------------------


@pytest.mark.parametrize("lang", LANGS)
def test_find_read_download_and_delete_a_result(accounts, lang):
    browser, paths = signed_in(accounts), PATHS[lang]
    assert COPY[lang]["results_none"] in browser.get(paths["account"]).text
    analyse(browser, lang)
    (result_id,) = ids(browser, lang)
    listed = browser.get(paths["account"]).text
    assert NAME in listed and "0&nbsp;/&nbsp;100" in listed

    shown = browser.get(RESULT_PATHS[lang]["result"].format(id=result_id))
    assert shown.status_code == 200
    assert NAME in shown.text and "0&nbsp;/&nbsp;100" in shown.text and AMOUNT in shown.text

    download = browser.get(RESULT_PATHS[lang]["report"].format(id=result_id))
    report = download.json()
    assert report["file"]["name"] == NAME and report["language"] == lang
    name = f'trustyfile-{report["file"]["sha256"][:12]}.json'
    assert download.headers["content-disposition"] == f'attachment; filename="{name}"'

    deleted = browser.post(RESULT_PATHS[lang]["delete_result"].format(id=result_id), headers=FROM_US)
    assert (deleted.status_code, deleted.headers["location"]) == (303, paths["account"])
    assert ids(browser, lang) == [] and rows(accounts) == 0


def test_the_kept_report_is_the_download_of_the_results_page(accounts):
    browser = signed_in(accounts)
    location = _upload(browser, (NAME, DEMO_PDF.read_bytes())).headers["location"]
    from_the_page = browser.get(location.split("?")[0] + "/report.json?lang=fr").text
    # The stubbed analysis is the same object: the file name aside, nothing may differ.
    assert browser.get(f"/compte/resultats/{ids(browser)[0]}/rapport.json").text == from_the_page


def test_every_file_of_a_batch_is_kept_and_all_deleted_at_once(accounts):
    browser, neighbour = signed_in(accounts), signed_in(accounts, "voisin@exemple.fr")
    analyse(neighbour)
    data = DEMO_PDF.read_bytes()
    assert _upload(browser, ("a.pdf", data), ("notes.pdf", b"not a pdf"), ("b.pdf", data)).status_code == 303
    page = browser.get("/compte").text
    assert len(ids(browser)) == 2 and "a.pdf" in page and "b.pdf" in page and "notes.pdf" not in page
    assert browser.post("/compte/resultats/suppression", headers=FROM_US).status_code == 303
    assert ids(browser) == [] and len(ids(neighbour)) == 1


@pytest.mark.parametrize("lang", LANGS)
def test_a_report_stays_in_the_language_of_the_analysis(accounts, lang):
    browser = signed_in(accounts)
    analyse(browser, "fr")
    page = browser.get(RESULT_PATHS[lang]["result"].format(id=ids(browser)[0])).text
    assert f'<html lang="{lang}"' in page and COPY[lang]["download"] in page
    assert '<h1><span lang="fr">' in page


def test_a_file_name_is_escaped(accounts):
    browser = signed_in(accounts)
    _upload(browser, ("<img src=x>.pdf", DEMO_PDF.read_bytes()))
    for path in ("/compte", f"/compte/resultats/{ids(browser)[0]}"):
        page = browser.get(path).text
        assert "&lt;img src=x&gt;.pdf" in page and "<img src=x>" not in page


def images(browser: TestClient) -> list[Image.Image]:
    """The small images "My results" shows."""
    found = re.findall(r'src="data:image/webp;base64,([^"]+)"', browser.get("/compte").text)
    return [Image.open(io.BytesIO(base64.b64decode(image))) for image in found]


def test_a_result_shows_a_small_image_of_its_document(accounts):
    browser, neighbour = signed_in(accounts), signed_in(accounts, "voisin@exemple.fr")
    analyse(browser)
    (image,) = images(browser)
    assert image.format == "WEBP" and image.width == 160
    assert images(neighbour) == []
    assert b"WEBP" not in Path(accounts.path).read_bytes(), "encrypted, like the report"


def test_a_page_that_cannot_be_drawn_still_has_its_result(accounts, monkeypatch, caplog):
    caplog.set_level("WARNING")

    def broken(path):
        raise RuntimeError(NAME)

    monkeypatch.setattr(documents, "render_thumbnail", broken)
    browser = signed_in(accounts)
    analyse(browser)
    assert len(ids(browser)) == 1 and images(browser) == []
    assert "No thumbnail" in caplog.text and NAME not in caplog.text


@pytest.mark.parametrize("change", [
    {"document_type": "identity"},
    # Picked as an invoice, but the analysis found it looks like an identity card.
    {"document_type": "invoice", "modules": [ModuleResult(module="identity", flags=[], score=100, confidence=1.0)]},
])
def test_an_identity_document_has_no_image(accounts, monkeypatch, change):
    item = _analysis(DEMO_PDF.read_bytes(), "fr")
    card = dataclasses.replace(item, result=dataclasses.replace(item.result, **change))
    monkeypatch.setattr(upload, "analyse_item", lambda *args: card)
    browser = signed_in(accounts)
    analyse(browser)
    assert len(ids(browser)) == 1 and images(browser) == []


def test_no_image_is_drawn_for_who_keeps_nothing(accounts, monkeypatch):
    drawn = []
    monkeypatch.setattr(upload, "thumbnail", lambda *args: drawn.append(1))
    browser = signed_in(accounts)
    choose(browser, 0)
    analyse(browser)
    assert drawn == []


# --- Nobody else's --------------------------------------------------------------


@pytest.mark.parametrize("lang", LANGS)
def test_neither_account_reaches_the_other_ones_results_nor_does_a_visitor(accounts, lang):
    camille, neighbour = signed_in(accounts), signed_in(accounts, "voisin@exemple.fr")
    for browser in (camille, neighbour):
        analyse(browser, lang)
    (hers,), (theirs,) = ids(camille), ids(neighbour)
    assert hers != theirs
    paths = RESULT_PATHS[lang]
    for browser, result_id in ((camille, theirs), (neighbour, hers), (visitor(), hers), (visitor(), theirs)):
        for wanted in (result_id, "no-such-result"):
            answers = [browser.get(paths["result"].format(id=wanted)), browser.get(paths["report"].format(id=wanted)),
                       browser.post(paths["delete_result"].format(id=wanted), headers=FROM_US)]
            for answer in answers:
                assert answer.status_code == 404
                assert NOTICES[lang]["no_result"][0] in answer.text
                assert NAME not in answer.text and AMOUNT not in answer.text
        # The account cannot be named by the request either.
        assert browser.get(paths["result"].format(id=result_id), params={"account_id": 1, "account": 2}).status_code == 404
    # Signed out, the buttons that act on a whole account do nothing.
    assert visitor().post(PATHS[lang]["clear"], headers=FROM_US).status_code == 303
    assert choose(visitor(), 0, lang).status_code == 303
    assert ids(camille) == [hers] and ids(neighbour) == [theirs]


def test_the_answer_is_the_same_for_someone_elses_result_and_for_none(accounts):
    camille, neighbour = signed_in(accounts), signed_in(accounts, "voisin@exemple.fr")
    analyse(neighbour)
    for path in ("/compte/resultats/{}", "/compte/resultats/{}/rapport.json"):
        assert camille.get(path.format(ids(neighbour)[0])).text == camille.get(path.format("A" * 22)).text


def test_a_closed_session_reads_nothing(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    path = f"/compte/resultats/{ids(browser)[0]}"
    session = browser.cookies[SESSION_COOKIE]
    browser.post("/compte/deconnexion/partout", headers=FROM_US)
    stolen = visitor()
    stolen.cookies.set(SESSION_COOKIE, session)
    assert stolen.get(path).status_code == 404


def test_the_forms_of_another_site_are_refused(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    result_id = ids(browser)[0]
    for path, data in ((f"/compte/resultats/{result_id}/suppression", {}), ("/compte/resultats/suppression", {}),
                       ("/compte/conservation", {"days": "0"})):
        assert browser.post(path, data=data, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        opened = browser.get(path)  # and opening the address of a button does nothing
        page = "/compte/reglages" if path == "/compte/conservation" else "/compte"
        assert (opened.status_code, opened.headers["location"]) == (303, page)
    assert ids(browser) == [result_id]


def test_the_pages_are_private(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    path = f"/compte/resultats/{ids(browser)[0]}"
    for answer in (browser.get("/compte"), browser.get("/compte/reglages"), browser.get(path),
                   browser.get(f"{path}/rapport.json"), visitor().get(path)):
        assert answer.headers["cache-control"] == "private, no-store"
        assert answer.headers["x-robots-tag"] == "noindex"
        assert "umami" not in answer.text, "no other script next to a result"
    assert '<meta name="robots" content="noindex, nofollow">' in browser.get(path).text


# --- How long -------------------------------------------------------------------


@pytest.mark.parametrize("lang", LANGS)
def test_the_delay_is_said_next_to_the_upload_and_can_be_changed(accounts, lang):
    browser = signed_in(accounts)
    home = {"fr": "/?lang=fr", "en": "/en"}[lang]
    words = {"fr": ("gardés 1 jour", "gardés 7 jours", "non gardé"),
             "en": ("kept for 1 day", "kept for 7 days", "not kept")}[lang]
    for days, text in zip((None, 7, 0), words):
        if days is not None:
            assert choose(browser, days, lang).status_code == 303
            assert f'<option value="{days}" selected>' in browser.get(PATHS[lang]["settings"]).text
        page = browser.get(home)
        assert f"{text} " in page.text and f'href="{PATHS[lang]["settings"]}#tf-keep"' in page.text
        assert page.headers["cache-control"] == "private, no-store"
    settings = browser.get(PATHS[lang]["settings"]).text
    assert 'id="tf-keep"' in settings and COPY[lang]["tab_results"] in settings
    assert COPY[lang]["results_off"] in browser.get(PATHS[lang]["account"]).text
    assert "tf-kept-note" not in visitor().get(home).text


def test_the_upload_page_opens_when_the_database_fails(accounts, monkeypatch):
    browser = signed_in(accounts)
    monkeypatch.setenv(DB_ENV, "/nowhere/api.db")
    page = browser.get("/")
    assert page.status_code == 200 and "tf-kept-note" not in page.text


def test_keep_nothing_erases_what_is_kept_and_writes_nothing_more(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    assert rows(accounts) == 1
    choose(browser, 0)
    assert rows(accounts) == 0
    analyse(browser)
    assert rows(accounts) == 0


@pytest.mark.parametrize("days", ["", "2", "-1", "365", "1 OR 1=1"])
def test_a_delay_that_is_not_in_the_list_changes_nothing(accounts, days):
    browser = signed_in(accounts)
    choose(browser, 30)
    assert choose(browser, days).status_code == 303
    assert '<option value="30" selected>' in browser.get("/compte/reglages").text
    assert browser.get("/compte/reglages").text.count("<option") == len(DELAYS)


def test_the_site_deletes_the_expired_results_by_itself(accounts, monkeypatch):
    """Without the key too: a result must not stay because the key was taken away."""
    monkeypatch.setattr(web_app.limited, "warm_up", lambda: None)
    browser = signed_in(accounts)
    analyse(browser)
    with sqlite3.connect(accounts.path) as conn:
        conn.execute("UPDATE kept_results SET created_at = ?", (to_text(utc_now() - web_app.timedelta(days=1)),))
    monkeypatch.delenv(HISTORY_KEY_ENV)
    assert rows(accounts) == 1
    with TestClient(web_app.app):
        deadline = time.monotonic() + 5
        while rows(accounts) and time.monotonic() < deadline:
            time.sleep(0.01)
    assert rows(accounts) == 0


def test_the_clean_up_runs_every_hour(accounts, monkeypatch):
    waits = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            raise RuntimeError("enough")

    async def call(work) -> None:
        work()

    cleaned = []
    monkeypatch.setattr(web_app, "_clean_up", lambda: cleaned.append(1))
    monkeypatch.setattr(web_app, "run_in_threadpool", call)
    monkeypatch.setattr(web_app.asyncio, "sleep", sleep)
    with pytest.raises(RuntimeError, match="enough"):
        web_app.asyncio.run(web_app._clean_up_every_hour())
    assert len(cleaned) == 3 and all(0 < wait <= 3600 for wait in waits)


# --- What is kept ----------------------------------------------------------------


def test_the_database_holds_no_name_and_no_amount(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    report = browser.get(f"/compte/resultats/{ids(browser)[0]}/rapport.json").text
    assert NAME in report and AMOUNT in report, "the report does quote them"
    data = Path(accounts.path).read_bytes()
    verdict = json.loads(report)["summary"]["verdict"]
    for clear in (NAME, AMOUNT, verdict, "META_ONLINE_CONVERTER"):
        assert clear.encode() not in data


def test_only_what_is_analysed_on_the_website_while_signed_in(accounts):
    browser = signed_in(accounts)
    secret = accounts.create_key(accounts.session_account(browser.cookies[SESSION_COOKIE]))
    data = DEMO_PDF.read_bytes()
    from_the_api = browser.post("/api/v1/analyze", files={"file": (NAME, data)}, params={"external": "false"},
                                headers={"Authorization": f"Bearer {secret}"})
    assert from_the_api.status_code == 200, from_the_api.text
    analyse(visitor())
    assert browser.get("/demo").status_code == 200
    _upload(browser, ("photo.jpg", _jpeg()))
    assert _upload(browser, ("notes.pdf", b"not a pdf")).status_code == 415
    assert rows(accounts) == 0


def test_without_a_key_nothing_is_kept_and_nothing_is_said(accounts, monkeypatch):
    monkeypatch.delenv(HISTORY_KEY_ENV)
    browser = signed_in(accounts)
    analyse(browser)
    assert rows(accounts) == 0
    assert "tf-kept-note" not in browser.get("/").text
    assert browser.get("/compte").headers["location"] == "/compte/reglages", "no results to show"
    page = browser.get("/compte/reglages")
    assert page.status_code == 200 and 'id="tf-keep"' not in page.text
    assert COPY["fr"]["tab_results"] not in page.text, "a tab that would only lead back here"
    assert browser.get("/compte/resultats/x").status_code == 404
    assert choose(browser, 7).status_code == 303


def test_a_history_that_fails_does_not_cost_the_report(accounts, monkeypatch, caplog):
    caplog.set_level("ERROR")
    def broken(self, account, text, now=None, thumbnail=None):
        raise sqlite3.OperationalError(text)

    monkeypatch.setattr(HistoryStore, "keep", broken)
    analyse(signed_in(accounts))
    assert "OperationalError" in caplog.text and NAME not in caplog.text


def test_deleting_the_account_deletes_its_results(accounts):
    browser = signed_in(accounts)
    analyse(browser)
    assert browser.post("/compte/suppression", headers=FROM_US).status_code == 200
    assert rows(accounts) == 0


def test_no_file_name_and_no_result_in_the_logs(accounts, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(upload, "analyse_item", documents.analyse_item)  # a real analysis, not the stub
    browser = signed_in(accounts)
    analyse(browser)
    result_id = ids(browser)[0]
    browser.get(f"/compte/resultats/{result_id}")
    choose(browser, 0)

    class Broken:
        def analyze(self, path, document_type=None):
            raise RuntimeError("boom")

    monkeypatch.setattr(documents, "make_analyzer", Broken)
    assert _upload(browser, (NAME, DEMO_PDF.read_bytes())).status_code == 500
    ours = "\n".join(caplog.handler.format(record) for record in caplog.records
                     if not record.name.startswith("httpx"))  # the test's own browser
    assert "Upload handled" in ours and "an analysis failed" in ours
    for secret in (NAME, result_id, "score="):
        assert secret not in ours


@pytest.mark.parametrize("missing", [DB_ENV, MAIL_KEY_ENV])
def test_when_sign_in_is_off_the_addresses_do_not_exist(accounts, monkeypatch, missing):
    browser = signed_in(accounts)
    analyse(browser)
    result_id = ids(browser)[0]
    monkeypatch.delenv(missing)
    for paths in RESULT_PATHS.values():
        assert browser.get(paths["result"].format(id=result_id)).status_code == 404
        assert browser.get(paths["report"].format(id=result_id)).status_code == 404
        assert browser.post(paths["delete_result"].format(id=result_id), headers=FROM_US).status_code == 404
