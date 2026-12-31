"""The account pages (src/web/account.py), driven in-process through TestClient.

The e-mail is caught before Brevo; tests/test_mail.py covers what is sent.
The base URL is https: the browser keeps a `__Host-` cookie on nothing else.
"""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.web.account as account
import src.web.app as web_app
from src.accounts import MAIL_KEY_ENV, AccountStore
from src.api_keys import DB_ENV
from src.web.api.limits import SlidingWindowLimiter

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://testserver"
EMAIL = "camille@exemple.fr"
FROM_US = {"sec-fetch-site": "same-origin"}
PAGES = [("fr", "/compte"), ("en", "/en/account")]
SETTINGS = {"fr": "/compte/reglages", "en": "/en/account/settings"}


class Outbox(list):
    """The links sent: (address, URL, language). `works=False`: Brevo refuses."""

    works = True

    def send(self, email: str, url: str, lang: str) -> bool:
        self.append((email, url, lang))
        return self.works


@pytest.fixture
def outbox(tmp_path, monkeypatch) -> Outbox:
    """Sign-in switched on, on an empty database, with nothing sent yet."""
    box = Outbox()
    monkeypatch.setenv(DB_ENV, str(tmp_path / "api.db"))
    monkeypatch.setenv(MAIL_KEY_ENV, "xkeysib-test")
    monkeypatch.setattr(account, "send_sign_in_link", box.send)
    for name in ("per_client", "per_email", "per_day"):
        monkeypatch.setattr(account, name, SlidingWindowLimiter(getattr(account, name).limit, 3600))
    return box


def browser() -> TestClient:
    return TestClient(web_app.app, base_url=SITE, follow_redirects=False)


@pytest.fixture
def client(outbox) -> TestClient:
    return browser()


def ask(client: TestClient, outbox: Outbox, email: str = EMAIL, path: str = "/compte") -> str:
    """Ask for a link; returns its path on the site, token included."""
    response = client.post(path, data={"email": email}, headers=FROM_US)
    assert response.status_code == 200, response.text
    assert outbox[-1][1].startswith("https://www.trustyfile.com/")
    return outbox[-1][1].removeprefix("https://www.trustyfile.com")


def press(client: TestClient, link: str):
    """Press the button of the page the link opens."""
    path, token = link.split("?token=")
    return client.post(path, data={"token": token}, headers=FROM_US)


def signed_in(outbox: Outbox, email: str = EMAIL) -> TestClient:
    client = browser()
    assert press(client, ask(client, outbox, email)).status_code == 303
    return client


# --- From the address to the deleted account -----------------------------------


@pytest.mark.parametrize(("lang", "path"), PAGES)
def test_ask_open_press_sign_out(outbox, lang, path):
    client = browser()
    assert 'name="email"' in client.get(path).text
    link = ask(browser(), outbox, path=path)  # asked for on another device
    assert outbox[-1][0] == EMAIL and outbox[-1][2] == lang

    opened = client.get(link)
    assert opened.status_code == 200 and EMAIL in opened.text
    assert f'<html lang="{lang}"' in opened.text

    pressed = press(client, link)
    assert (pressed.status_code, pressed.headers["location"]) == (303, path)
    mine = client.get(SETTINGS[lang])
    assert EMAIL in mine.text and 'name="email"' not in mine.text

    out = client.post(account.PATHS[lang]["sign_out"], headers=FROM_US)
    assert (out.status_code, out.headers["location"]) == (303, path)
    assert 'name="email"' in client.get(path).text


def test_the_session_cookie(client, outbox):
    cookie = press(client, ask(client, outbox)).headers["set-cookie"]
    name, _, attributes = cookie.partition("=")
    assert name == "__Host-session"
    kept = {part.strip().lower() for part in attributes.split(";")[1:]}
    assert {"secure", "httponly", "samesite=lax", "path=/", "max-age=2592000"} <= kept
    assert "domain" not in cookie.lower(), "__Host- forbids it"


def test_signing_in_again_replaces_the_session(outbox):
    client = signed_in(outbox)
    old = client.cookies[account.SESSION_COOKIE]
    press(client, ask(client, outbox))
    assert client.cookies[account.SESSION_COOKIE] != old
    assert AccountStore.from_env().session_account(old) is None


def test_a_session_chosen_by_someone_else_is_never_opened(outbox):
    client = browser()
    client.cookies.set(account.SESSION_COOKIE, "chosen-by-someone-else")
    press(client, ask(client, outbox))
    assert AccountStore.from_env().session_account("chosen-by-someone-else") is None


def test_deleting_the_account(outbox, tmp_path):
    client, other_device = signed_in(outbox), signed_in(outbox)
    waiting = ask(client, outbox)
    response = client.post("/compte/suppression", headers=FROM_US)
    assert response.status_code == 200 and "supprimé" in response.text
    assert 'name="email"' in client.get("/compte").text
    assert 'name="email"' in other_device.get("/compte").text, "an open session stops working"
    assert client.get(waiting).status_code == 410
    assert EMAIL.encode() not in (tmp_path / "api.db").read_bytes()


@pytest.mark.parametrize(("lang", "path"), PAGES)
def test_signing_out_everywhere(outbox, lang, path):
    client, other_device, neighbour = (
        signed_in(outbox), signed_in(outbox), signed_in(outbox, "voisin@exemple.fr"))
    everywhere = account.PATHS[lang]["sign_out_all"]
    assert browser().post(everywhere, headers=FROM_US).status_code == 303, "signed out: nothing to close"
    assert f'action="{everywhere}"' in client.get(SETTINGS[lang]).text

    out = client.post(everywhere, headers=FROM_US)
    assert (out.status_code, out.headers["location"]) == (303, path)
    for gone in (client, other_device):
        assert 'name="email"' in gone.get(path).text
    assert "voisin@exemple.fr" in neighbour.get(SETTINGS[lang]).text


def test_deleting_signed_out_deletes_nothing(outbox):
    client = signed_in(outbox)
    assert browser().post("/compte/suppression", headers=FROM_US).status_code == 303
    assert EMAIL in client.get("/compte/reglages").text


# --- The API key ----------------------------------------------------------------


def key_in(page: str) -> str | None:
    """The whole key a page shows, None when it shows none."""
    found = re.search(r"tf_live_[\w-]{43}", page)
    return found[0] if found else None


@pytest.mark.parametrize(("lang", "path"), PAGES)
def test_the_key_is_shown_once_then_replaced_then_revoked(outbox, lang, path):
    client, copy, paths, path = signed_in(outbox), account.views.COPY[lang], account.PATHS[lang], SETTINGS[lang]
    store = AccountStore.from_env()
    assert copy["key_create"] in client.get(path).text

    created = client.post(paths["key"], headers=FROM_US)
    first = key_in(created.text)
    assert created.status_code == 200 and copy["key_new"] in created.text
    assert created.headers["cache-control"] == "private, no-store"
    assert "umami" not in created.text, "no other script next to the key"
    assert store.key_account(first).email == EMAIL

    later = client.get(path).text
    assert key_in(later) is None and f"{first[:12]}…" in later
    assert copy["key_create"] not in later and copy["key_replace"] in later

    second = key_in(client.post(paths["key"], headers=FROM_US).text)
    assert second != first
    assert store.key_account(first) is None and store.key_account(second)

    revoked = client.post(paths["revoke_key"], headers=FROM_US)
    assert (revoked.status_code, revoked.headers["location"]) == (303, path)
    assert store.key_account(second) is None
    assert copy["key_create"] in client.get(path).text


def test_no_key_without_a_session(outbox):
    client = signed_in(outbox)
    secret = key_in(client.post("/compte/cle", headers=FROM_US).text)
    for path in ("/compte/cle", "/compte/cle/revocation"):
        assert browser().post(path, headers=FROM_US).status_code == 303
    assert AccountStore.from_env().key_account(secret)


# --- The link -------------------------------------------------------------------


@pytest.mark.parametrize(("lang", "path"), PAGES)
def test_the_browser_that_asked_is_signed_in_without_a_button(outbox, lang, path):
    client = signed_in(outbox, "avant@exemple.fr")
    old = client.cookies[account.SESSION_COOKIE]
    link = ask(client, outbox, path=path)
    opened = client.get(link)
    assert (opened.status_code, opened.headers["location"]) == (303, path)
    assert opened.headers["referrer-policy"] == "no-referrer"
    assert EMAIL in client.get(SETTINGS[lang]).text
    assert AccountStore.from_env().session_account(old) is None

    again = client.get(link)
    assert again.status_code == 410, "a used link is refused, there as anywhere else"
    assert "set-cookie" not in again.headers


def test_the_link_cookie(client, outbox):
    response = client.post("/compte", data={"email": EMAIL}, headers=FROM_US)
    name, _, attributes = response.headers["set-cookie"].partition("=")
    assert name == "__Host-link"
    kept = {part.strip().lower() for part in attributes.split(";")[1:]}
    assert {"secure", "httponly", "samesite=lax", "path=/", "max-age=900"} <= kept
    token = outbox[-1][1].split("?token=")[1]
    assert token not in response.headers["set-cookie"] and token not in response.text, "only the mailbox has it"


@pytest.mark.parametrize("cookie", ["", "guess", None])
def test_a_wrong_or_expired_cookie_gets_the_button(client, outbox, cookie):
    link = ask(client, outbox)
    client.cookies.clear()  # what the browser does after 15 minutes
    if cookie is not None:
        client.cookies.set(account.LINK_COOKIE, cookie)
    opened = client.get(link)
    assert opened.status_code == 200 and "Se connecter</button>" in opened.text
    assert press(client, link).status_code == 303


def test_an_earlier_link_of_the_same_browser_gets_the_button(client, outbox):
    first, second = ask(client, outbox), ask(client, outbox)
    assert client.get(first).status_code == 200
    assert client.get(second).status_code == 303


def test_the_cookie_does_not_outlive_the_link(client, outbox):
    link = ask(client, outbox)
    with sqlite3.connect(AccountStore.from_env().path) as conn:
        conn.execute("UPDATE sign_in_links SET expires_at = '2026-01-01T00:00:00+00:00'")
    assert client.get(link).status_code == 410


def test_a_head_request_never_uses_the_link_up(client, outbox):
    link = ask(client, outbox)
    checked = client.head(link)
    assert checked.status_code == 200 and "set-cookie" not in checked.headers
    assert client.get(link).status_code == 303


def test_opening_the_link_does_not_use_it_up(client, outbox):
    link = ask(client, outbox)
    for _ in range(3):  # a mail service that opens links, then the person
        assert browser().get(link).status_code == 200
    assert press(client, link).status_code == 303


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_a_link_that_is_no_longer_good_says_what_to_do(client, outbox, monkeypatch, lang):
    paths = account.PATHS[lang]
    used = ask(client, outbox, path=paths["account"])
    press(client, used)
    expired = ask(client, outbox, path=paths["account"])
    with sqlite3.connect(AccountStore.from_env().path) as conn:
        conn.execute("UPDATE sign_in_links SET expires_at = '2026-01-01T00:00:00+00:00'")
    for link in (used, expired, f"{paths['link']}?token=guess", f"{paths['link']}?token="):
        for response in (browser().get(link), press(browser(), link)):
            assert response.status_code == 410
            assert account.views.NOTICES[lang]["bad_link"][1] in response.text
            assert f'href="{paths["account"]}"' in response.text
            assert "set-cookie" not in response.headers


def test_the_link_page_keeps_its_address_to_itself(client, outbox):
    link = ask(client, outbox)
    used = ask(client, outbox, "voisin@exemple.fr")
    press(browser(), used)
    # `client` asked for `used` last: its cookie is the one of a link that no longer works.
    for page in (client.get(link), client.get(used), browser().get(used)):
        assert page.headers["referrer-policy"] == "no-referrer"
        assert page.headers["cache-control"] == "private, no-store"
        assert "umami" not in page.text, "the analytics script would send the token"
        assert '<meta name="robots" content="noindex, nofollow">' in page.text
    assert "umami" in client.get("/compte").text


def test_the_link_page_keeps_its_address_to_itself_when_the_database_fails(client, outbox, monkeypatch):
    link = ask(client, outbox)
    monkeypatch.setenv(DB_ENV, "/nowhere/api.db")
    page = client.get(link)
    assert page.status_code == 503
    assert page.headers["referrer-policy"] == "no-referrer"
    assert "umami" not in page.text, "the token is still good once the database is back"


def test_the_link_page_in_the_other_language_is_still_the_link(client, outbox):
    link = ask(client, outbox)
    other = browser()
    href = re.search(r'<a href="([^"]+)" hreflang="en"', other.get(link).text)[1]
    assert href.startswith("/en/account/link?token=")
    assert EMAIL in other.get(href).text


def test_the_link_ignores_the_host_header(client, outbox):
    client.post("/compte", data={"email": EMAIL}, headers={**FROM_US, "host": "evil.example"})
    assert outbox[-1][1].startswith("https://www.trustyfile.com/compte/lien?token=")


# --- Asking ----------------------------------------------------------------------


def test_same_answer_for_a_known_and_an_unknown_address(outbox):
    signed_in(outbox, "connue@exemple.fr")
    known, unknown = (browser().post("/compte", data={"email": email}, headers=FROM_US)
                      for email in ("connue@exemple.fr", "inconnu@exemple.fr"))
    assert known.status_code == unknown.status_code == 200
    assert known.text.replace("connue@", "x@") == unknown.text.replace("inconnu@", "x@")
    known_cookie, unknown_cookie = (re.sub(r"=[0-9a-f]{64};", "=x;", answer.headers["set-cookie"])
                                    for answer in (known, unknown))
    assert known_cookie == unknown_cookie


@pytest.mark.parametrize("typed", ["", "camille", '"><script>alert(1)</script>'])
def test_what_is_not_an_address_is_shown_back_escaped(client, outbox, typed):
    response = client.post("/compte", data={"email": typed}, headers=FROM_US)
    assert response.status_code == 422 and not outbox
    assert 'role="alert"' in response.text and "<script>alert" not in response.text


def test_five_links_an_hour_for_one_address(outbox):
    for _ in range(5):
        ask(browser(), outbox)
    refused = browser().post("/compte", data={"email": EMAIL.upper()}, headers=FROM_US)
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
    assert len(outbox) == 5
    ask(browser(), outbox, "voisin@exemple.fr")


def test_twenty_links_an_hour_from_one_internet_address(outbox):
    def post(i: int, ip: str) -> int:
        return browser().post("/compte", data={"email": f"p{i}@exemple.fr"},
                              headers={**FROM_US, "x-real-ip": ip}).status_code

    assert [post(i, "203.0.113.7") for i in range(21)] == [200] * 20 + [429]
    assert post(21, "203.0.113.8") == 200


def test_the_day_stops_before_brevo_does(outbox, monkeypatch):
    assert account.per_day.limit < 300
    monkeypatch.setattr(account, "per_day", SlidingWindowLimiter(limit=1, window_s=86400))
    ask(browser(), outbox)
    assert browser().post("/compte", data={"email": "b@exemple.fr"}, headers=FROM_US).status_code == 429


def test_an_email_that_does_not_leave_is_said(client, outbox):
    outbox.works = False
    response = client.post("/compte", data={"email": EMAIL}, headers=FROM_US)
    assert response.status_code == 503 and "pas parti" in response.text


# --- Forms sent from elsewhere ------------------------------------------------------


@pytest.mark.parametrize("headers", [
    {"sec-fetch-site": "cross-site", "origin": SITE},
    {"sec-fetch-site": "same-site"},
    {"sec-fetch-site": "none"},
    {"origin": "https://evil.example"},
    {"origin": "null"},
    {},
])
def test_a_form_from_another_site_is_refused(outbox, headers):
    client = signed_in(outbox)
    link, sent = ask(client, outbox, "autre@exemple.fr"), len(outbox)
    path, token = link.split("?token=")
    for action, data in (("/compte", {"email": EMAIL}), (path, {"token": token}),
                         ("/compte/deconnexion", {}), ("/compte/suppression", {}),
                         ("/compte/cle", {}), ("/compte/cle/revocation", {}),
                         ("/compte/deconnexion/partout", {})):
        response = client.post(action, data=data, headers=headers)
        assert response.status_code == 403, action
        assert "set-cookie" not in response.headers
    assert len(outbox) == sent
    assert EMAIL in client.get("/compte/reglages").text, "still signed in, still there"


def test_an_older_browser_sends_only_its_origin(client, outbox):
    assert client.post("/compte", data={"email": EMAIL}, headers={"origin": SITE}).status_code == 200


def test_a_form_too_long_for_ours_is_refused(client, outbox):
    response = client.post("/compte", data={"email": "a" * account.MAX_FORM_BYTES}, headers=FROM_US)
    assert response.status_code == 403 and not outbox


def test_nothing_happens_by_opening_the_address_of_a_button(outbox):
    client = signed_in(outbox)
    secret = key_in(client.post("/compte/cle", headers=FROM_US).text)
    for path in ("/compte/deconnexion", "/compte/suppression", "/compte/cle", "/compte/cle/revocation",
                 "/compte/deconnexion/partout"):
        opened = client.get(path)
        assert (opened.status_code, opened.headers["location"]) == (303, "/compte/reglages")
    assert EMAIL in client.get("/compte/reglages").text
    assert AccountStore.from_env().key_account(secret)


# --- Logs, failures, sign-in switched off ----------------------------------------


def test_nothing_personal_in_the_logs(outbox, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    client = signed_in(outbox)
    token = ask(client, outbox).split("?token=")[1]
    session = client.cookies[account.SESSION_COOKIE]
    client.get(f"/compte/lien?token={token}")
    key = key_in(client.post("/compte/cle", headers=FROM_US).text)
    client.get("/api/v1/usage", headers={"Authorization": f"Bearer {key}"})
    # The worst case: a failure, which logs a traceback.
    monkeypatch.setenv(DB_ENV, "/nowhere/api.db")
    assert client.get("/api/v1/usage", headers={"Authorization": f"Bearer {key}"}).status_code == 503
    for response in (client.get("/compte"), client.get(f"/compte/lien?token={token}"),
                     client.post("/compte/cle", headers=FROM_US),
                     client.post("/compte", data={"email": EMAIL}, headers=FROM_US)):
        assert response.status_code == 503 and "ne répondent pas" in response.text
    ours = "\n".join(caplog.handler.format(record) for record in caplog.records
                     if not record.name.startswith("httpx"))  # the test's own browser
    assert "The accounts database failed" in ours
    for secret in (EMAIL, token, session, key):
        assert secret not in ours


@pytest.mark.parametrize("missing", [DB_ENV, MAIL_KEY_ENV])
def test_without_the_database_or_the_key_sign_in_is_hidden(outbox, monkeypatch, missing):
    client = signed_in(outbox)
    monkeypatch.delenv(missing)
    for paths in account.PATHS.values():
        for path in paths.values():
            assert client.post(path, headers=FROM_US).status_code == 404
        assert client.get(paths["account"]).status_code == 404
        assert client.get(paths["link"]).status_code == 404
    for path in ("/", "/en", "/tarifs", "/api/docs"):
        page = client.get(path)
        assert page.status_code == 200 and "tf-account-link" not in page.text


@pytest.mark.parametrize(("path", "href"), [
    ("/?lang=fr", "/compte"), ("/en", "/en/account"), ("/tarifs", "/compte"), ("/api/docs", "/en/account"),
])
def test_the_header_links_the_account(client, path, href):
    assert f'class="tf-chip tf-account-link" href="{href}"' in client.get(path).text


# --- The name in the header -------------------------------------------------------


def test_the_header_gets_the_name_and_loses_it_with_the_session(outbox):
    client, other_device = signed_in(outbox, "camille.martin@exemple.fr"), signed_in(outbox, "camille.martin@exemple.fr")
    cookie = client.get("/compte/reglages").headers["set-cookie"]
    name, _, attributes = cookie.partition("=")
    assert (name, attributes.split(";")[0]) == ("__Host-name", "camille.martin")
    kept = {part.strip().lower() for part in attributes.split(";")[1:]}
    assert {"secure", "samesite=lax", "path=/", "max-age=604800"} <= kept
    assert "httponly" not in kept, "the header of the generated pages is filled by a script"

    # The upload page follows the session too: closed from another device, the name goes.
    assert other_device.get("/").headers["set-cookie"].startswith("__Host-name=camille.martin;")
    client.post("/compte/deconnexion/partout", headers=FROM_US)
    assert account.NAME_COOKIE not in client.cookies
    other_device.get("/")
    assert account.NAME_COOKIE not in other_device.cookies
    assert "set-cookie" not in browser().get("/").headers, "nothing for a visitor"


def test_a_name_cannot_break_the_cookie(outbox):
    client = signed_in(outbox, "zoé/'=&%@exemple.fr")
    client.get("/compte/reglages")
    assert client.cookies[account.NAME_COOKIE] == "zo%C3%A9%2F%27%3D%26%25"


@pytest.mark.parametrize("path", ["/compte/reglages", "/en/account/settings"])
def test_the_settings_need_a_session(client, path):
    opened = client.get(path)
    assert (opened.status_code, opened.headers["location"]) == (303, path.rsplit("/", 1)[0])


def test_link_checkers_find_the_account_page(client):
    assert client.head("/compte").status_code == 200


def test_caddy_keeps_the_token_out_of_its_log_and_the_referrer_policy_of_the_link_page():
    """Both were seen on the production image; a plain `Referrer-Policy` line would overwrite the app's."""
    caddyfile = (ROOT / "Caddyfile").read_text()
    assert "replace token REDACTED" in caddyfile
    assert re.findall(r"^\s*(\S*Referrer-Policy) ", caddyfile, re.M) == ["?Referrer-Policy"]


def test_start_sh_hides_the_link_of_the_generated_pages(tmp_path):
    """Run the lines of start.sh on a copy of public/: a page loses its link and nothing else."""
    script = re.search(r"^if \[ -z \"\$TRUSTYFILE_API_DB.*?^fi$", (ROOT / "start.sh").read_text(), re.S | re.M)[0]
    page = Path("public/guides/fr/index.html")
    (tmp_path / page).parent.mkdir(parents=True)

    def served(**env: str) -> str:
        shutil.copy(ROOT / page, tmp_path / page)
        subprocess.run(["bash", "-c", script], cwd=tmp_path, check=True, env={"PATH": "/usr/bin:/bin", **env})
        return (tmp_path / page).read_text()

    before = (ROOT / page).read_text()
    assert before.count("tf-account-link") == 1
    assert served(TRUSTYFILE_API_DB="/data/api.db", BREVO_API_KEY="k") == before
    hidden = "".join(line for line in before.splitlines(keepends=True) if "tf-account-link" not in line)
    assert served() == served(BREVO_API_KEY="k") == served(TRUSTYFILE_API_DB="/data/api.db") == hidden
