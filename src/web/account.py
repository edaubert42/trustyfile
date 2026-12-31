"""
The routes of the accounts: ask for a link, open it, the results of the account, its settings
(API key, delay, sign out, delete the account). French and English.

    POST /compte              the address typed: the link leaves by e-mail
    GET  /compte/lien?token=  the link, in the browser that asked for it: the session
                              opens -> 303 /compte. Anywhere else: a page with a
                              button, nothing is used up
    POST /compte/lien         the button: the session opens -> 303 /compte
    GET  /compte              the results of the account, or the sign-in form
    GET  /compte/reglages     the settings
    POST /compte/cle          a new API key, in this answer and never again; it replaces the old one
    POST /compte/cle/revocation
    POST /compte/deconnexion, POST /compte/deconnexion/partout, POST /compte/suppression
    POST /compte/conservation            how many days the results are kept
    GET  /compte/resultats/<id>          one result; /rapport.json downloads it
    POST /compte/resultats/<id>/suppression, POST /compte/resultats/suppression (all)

A result is looked for among those of the account of the session, never from its id
alone: someone else's answers 404, exactly like one that does not exist.

Mounted by src/web/app.py. Storage: src/accounts.py, src/history.py; HTML: src/web/views/account.py
and account_results.py; the e-mail: src/web/mail.py. No address, link, session, key or result is ever logged.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import timedelta
from urllib.parse import parse_qsl, quote, urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response
from markupsafe import Markup
from starlette.concurrency import run_in_threadpool

from src.accounts import LINK_TTL, SESSION_IDLE_TTL, SESSION_TTL, Account, AccountStore, clean_email, sign_in_enabled
from src.api_keys import hash_key
from src.history import DELAYS, HistoryStore, KeptResult
from src.report import filename_for_hash
from src.site.content import SITE
from src.web.api.limits import SlidingWindowLimiter, client_key
from src.web.mail import send_sign_in_link
from src.web.rendering import app_head, not_found_page, render_page, url_with
from src.web.views import account as views
from src.web.views import account_results
from src.web.views.account import PATHS, RESULT_PATHS

logger = logging.getLogger(__name__)

# __Host-: the browser takes it over HTTPS only, for this exact host and every path.
SESSION_COOKIE = "__Host-session"
# The SHA-256 of the last link this browser asked for. It only tells the person from a mail
# service that opens links by itself; without the link it opens nothing.
# shortcut: one link per browser, so an earlier e-mail shows the button; keep a list if people often ask twice.
LINK_COOKIE = "__Host-link"
# The name the header shows (src/site/chrome.py), the only cookie a script of the page can
# read. It says who is signed in and proves nothing: the session does.
NAME_COOKIE = "__Host-name"
_COOKIE = {"path": "/", "secure": True, "httponly": True, "samesite": "lax"}
# A form here holds one address or one token.
MAX_FORM_BYTES = 4096

# E-mails sent, tried in this order: a caller over their own limit takes nothing
# from the others'. An office shares one internet address; Brevo's free plan
# stops at 300 a day.
# shortcut: counted in memory, so a restart starts again from zero; count in the
# database if somebody ever gets past the 300 that way.
HOUR_S = 3600
per_client = SlidingWindowLimiter(limit=20, window_s=HOUR_S)
per_email = SlidingWindowLimiter(limit=5, window_s=HOUR_S)
per_day = SlidingWindowLimiter(limit=250, window_s=24 * HOUR_S)

Form = dict[str, str]
router = APIRouter()


def current_account(request: Request) -> Account | None:
    """Whose session the request carries; None when signed out, or when sign-in is off."""
    session = request.cookies.get(SESSION_COOKIE)
    return AccountStore.from_env().session_account(session) if session and sign_in_enabled() else None


def show_name(request: Request, response: Response) -> None:
    """Leave the name of the person signed in for the header of every page, or take it away.

    Follows the session as it is after the request: signed out here, on another device or by
    time, the name goes at the next page of the account or of the upload.
    """
    try:
        account = current_account(request)
    except sqlite3.Error:  # logged by the page itself; the name stays as it is
        return
    if account:
        response.set_cookie(NAME_COOKIE, quote(account.name, safe=""), max_age=int(SESSION_IDLE_TTL.total_seconds()),
                            **{**_COOKIE, "httponly": False})
    elif NAME_COOKIE in request.cookies:
        response.delete_cookie(NAME_COOKIE, **{**_COOKIE, "httponly": False})
    else:
        return
    response.headers["Cache-Control"] = "private, no-store"


def history_days(request: Request) -> int | None:
    """
    How many days the result of an upload will be kept for the person signed in.

    Returns:
        0 when they chose to keep nothing; None when there is nothing to say: signed
        out, no encryption key, or a database that does not answer (the upload page
        has to open all the same).
    """
    try:
        account = current_account(request)
        history = HistoryStore.from_env() if account else None
        return history.days(account) if history else None
    except sqlite3.Error:
        logger.exception("The accounts database failed")
        return None


# --- What every route goes through --------------------------------------------


def _from_this_site(request: Request) -> bool:
    """
    Whether one of our own pages sent this form.

    Every current browser says so in Sec-Fetch-Site. Older ones only send
    Origin; a request with neither is refused.
    """
    if site := request.headers.get("sec-fetch-site"):
        return site == "same-origin"
    return urlsplit(request.headers.get("origin", "")).netloc == request.headers.get("host")


async def _read_form(request: Request) -> Form | None:
    """The fields of a form, None when it is longer than any of ours."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_FORM_BYTES:
            return None
    return dict(parse_qsl(body.decode("utf-8", "replace")))


def _route(handler: Callable[[Request, str, Form], Response], lang: str) -> Callable[[Request], Awaitable[Response]]:
    """`handler` in one language, behind the checks common to all of them."""

    async def route(request: Request) -> Response:
        if not sign_in_enabled():
            return not_found_page(request)
        # The link carries its token in the address, whatever the answer turns out to be.
        secret = "token" in request.query_params
        form: Form | None = {}
        if request.method == "POST":
            form = await _read_form(request) if _from_this_site(request) else None
        if form is None:
            response = _notice(lang, "other_site", 403)
        else:
            try:
                response = await run_in_threadpool(handler, request, lang, form)
            except sqlite3.Error:
                logger.exception("The accounts database failed")
                response = _notice(lang, "unavailable", 503, analytics=not secret)
        if response.status_code < 400:  # a refused request changes nothing
            await run_in_threadpool(show_name, request, response)
        response.headers["Cache-Control"] = "private, no-store"
        # On top of the tag in the pages: a downloaded report has no tag.
        response.headers["X-Robots-Tag"] = "noindex"
        if secret:
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    return route


def _add(method: str, key: str, handler: Callable[[Request, str, Form], Response],
         paths_by_lang: dict[str, dict[str, str]] = PATHS) -> None:
    # HEAD as well as GET: "My account" is on every page, and link checkers ask for the headers only.
    methods = ["GET", "HEAD"] if method == "GET" else [method]
    for lang, paths in paths_by_lang.items():
        router.add_api_route(paths[key], _route(handler, lang), methods=methods, include_in_schema=False)


def _page(lang: str, body: str, status: int = 200, lang_urls: dict[str, str] | None = None,
          analytics: bool = True) -> Response:
    return render_page(
        "pricing.html", lang, status=status, analytics=analytics, themable=True, body=Markup(body),
        head=app_head(lang, views.COPY[lang]["lead"], stylesheets=("pricing.css", "account.css"),
                      title=f"{views.COPY[lang]['account_title']} | trustyfile"),
        lang_urls=lang_urls or {code: paths["account"] for code, paths in PATHS.items()},
    )


def _notice(lang: str, notice: str, status: int, wait: timedelta = timedelta(), analytics: bool = True) -> Response:
    return _page(lang, views.notice_html(lang, notice, wait), status, analytics=analytics)


# --- The routes ---------------------------------------------------------------


def _show_account(request: Request, lang: str, _: Form) -> Response:
    """The results, or the sign-in form. A site that keeps no result only has the settings to show."""
    account = current_account(request)
    if account is None:
        return _page(lang, views.sign_in_html(lang))
    history = HistoryStore.from_env()
    if history is None:
        return _to_settings(request, lang, _)
    # No analytics next to results: no other script runs on this page.
    return _page(lang, account_results.results_html(lang, history.days(account), history.results(account)),
                 analytics=False)


def _show_settings(request: Request, lang: str, _: Form) -> Response:
    account = current_account(request)
    return _settings_page(lang, account) if account else _to_account(request, lang, _)


def _settings_page(lang: str, account: Account, secret: str | None = None) -> Response:
    """The settings. `secret`: the API key just created, shown this once. No analytics next to a key and an address."""
    history = HistoryStore.from_env()
    body = views.settings_html(lang, account, AccountStore.from_env().key(account), secret,
                               history.days(account) if history else None)
    return _page(lang, body, analytics=False,
                 lang_urls={code: paths["settings"] for code, paths in PATHS.items()})


def _ask_for_link(request: Request, lang: str, form: Form) -> Response:
    """Send a link. Nothing here looks for the account: the answer cannot tell whether it exists."""
    typed = form.get("email", "")
    email = clean_email(typed)
    if email is None:
        return _page(lang, views.sign_in_html(lang, refused=typed), 422)
    for limiter, key in ((per_client, client_key(request)), (per_email, email), (per_day, "")):
        if not limiter.allow(key):
            wait = limiter.retry_after(key)
            response = _notice(lang, "too_many", 429, timedelta(seconds=wait))
            response.headers["Retry-After"] = str(wait)
            return response
    link = AccountStore.from_env().create_link(email)
    # SITE, never the Host header: a forged one would send our visitor's token elsewhere.
    if not send_sign_in_link(email, SITE + url_with(PATHS[lang]["link"], token=link), lang):
        return _notice(lang, "not_sent", 503)
    response = _page(lang, views.sent_html(lang, email))
    response.set_cookie(LINK_COOKIE, hash_key(link), max_age=int(LINK_TTL.total_seconds()), **_COOKIE)
    return response


def _show_link(request: Request, lang: str, _: Form) -> Response:
    """
    The link, opened. The browser that asked for it is signed in; any other one gets
    the page with the button. The token is in its address: no analytics, no referrer.
    """
    token = request.query_params.get("token", "")
    # GET only: a HEAD request is a link checker, never the person.
    if request.method == "GET" and request.cookies.get(LINK_COOKIE) == hash_key(token):
        return _open_session(request, lang, token)
    email = AccountStore.from_env().link_email(token)
    if email is None:
        return _notice(lang, "bad_link", 410, analytics=False)
    return _page(lang, views.link_html(lang, email, token), analytics=False,
                 lang_urls={code: url_with(paths["link"], token=token) for code, paths in PATHS.items()})


def _use_link(request: Request, lang: str, form: Form) -> Response:
    """The button."""
    return _open_session(request, lang, form.get("token", ""))


def _open_session(request: Request, lang: str, token: str) -> Response:
    """Use the link up and open a new session, in place of this browser's old one."""
    store = AccountStore.from_env()
    session = store.sign_in(token)
    if session is None:  # no analytics: the token may be in the address
        return _notice(lang, "bad_link", 410, analytics=False)
    if old := request.cookies.get(SESSION_COOKIE):
        store.sign_out(old)
    response = RedirectResponse(PATHS[lang]["account"], status_code=303)
    response.set_cookie(SESSION_COOKIE, session, max_age=int(SESSION_TTL.total_seconds()), **_COOKIE)
    return response


def _to_account(request: Request, lang: str, _: Form) -> Response:
    """The address of a button, opened by hand or reloaded: nothing happens, here is the account."""
    return RedirectResponse(PATHS[lang]["account"], status_code=303)


def _to_settings(request: Request, lang: str, _: Form) -> Response:
    """The same, for a button of the settings."""
    return RedirectResponse(PATHS[lang]["settings"], status_code=303)


def _sign_out(request: Request, lang: str, _: Form) -> Response:
    if session := request.cookies.get(SESSION_COOKIE):
        AccountStore.from_env().sign_out(session)
    return _signed_out(lang)


def _sign_out_everywhere(request: Request, lang: str, _: Form) -> Response:
    """Close the session of every device of the account, this one included."""
    if account := current_account(request):
        AccountStore.from_env().sign_out_everywhere(account)
    return _signed_out(lang)


def _signed_out(lang: str) -> Response:
    """Back to the sign-in form, without the cookie."""
    response = RedirectResponse(PATHS[lang]["account"], status_code=303)
    response.delete_cookie(SESSION_COOKIE, **_COOKIE)
    return response


def _create_key(request: Request, lang: str, _: Form) -> Response:
    """
    A new API key, in place of the old one.

    Shown in this very answer: a redirect would have to keep the key somewhere.
    """
    account = current_account(request)
    if account is None:
        return _to_account(request, lang, _)
    return _settings_page(lang, account, AccountStore.from_env().create_key(account))


def _revoke_key(request: Request, lang: str, _: Form) -> Response:
    """The key stops working at once; signed out, nothing happens."""
    if account := current_account(request):
        AccountStore.from_env().revoke_key(account)
    return _to_settings(request, lang, _)


# --- The results kept (src/history.py) ----------------------------------------


def _own_history(request: Request) -> tuple[HistoryStore, Account] | None:
    """The history and the account of the session; None signed out, or when the site keeps nothing."""
    account = current_account(request)
    history = HistoryStore.from_env() if account else None
    return (history, account) if history else None


def _own_result(request: Request) -> KeptResult | None:
    """The result the address names, looked for among those of the signed-in account only."""
    own = _own_history(request)
    return own[0].result(own[1], request.path_params["id"]) if own else None


def _no_result(lang: str) -> Response:
    """The one answer for a result that is gone, that never existed, that is someone else's, or signed out."""
    return _notice(lang, "no_result", 404, analytics=False)


def _show_result(request: Request, lang: str, _: Form) -> Response:
    result = _own_result(request)
    if result is None:
        return _no_result(lang)
    return _page(lang, account_results.result_html(lang, result), analytics=False,
                 lang_urls={code: account_results.result_path(code, "result", result.id) for code in RESULT_PATHS})


def _download_result(request: Request, lang: str, _: Form) -> Response:
    """The JSON report, as it was the day of the analysis."""
    result = _own_result(request)
    if result is None:
        return _no_result(lang)
    filename = filename_for_hash(result.report["file"]["sha256"])
    return Response(result.text, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def _delete_result(request: Request, lang: str, _: Form) -> Response:
    own = _own_history(request)
    if own is None or not own[0].delete(own[1], request.path_params["id"]):
        return _no_result(lang)
    return _to_account(request, lang, _)


def _delete_results(request: Request, lang: str, _: Form) -> Response:
    """Every result of the account; signed out, nothing happens."""
    if own := _own_history(request):
        own[0].delete_all(own[1])
    return _to_account(request, lang, _)


def _set_days(request: Request, lang: str, form: Form) -> Response:
    """The delay chosen in the list. Any other value does not come from our page: nothing changes."""
    own = _own_history(request)
    days = {str(delay): delay for delay in DELAYS}.get(form.get("days", ""))
    if own and days is not None:
        own[0].set_days(own[1], days)
    return _to_settings(request, lang, form)


def _delete_account(request: Request, lang: str, _: Form) -> Response:
    """Delete the account of the session, never one named by the form."""
    account = current_account(request)
    if account is None:
        return RedirectResponse(PATHS[lang]["account"], status_code=303)
    AccountStore.from_env().delete(account)
    response = _notice(lang, "deleted", 200)
    response.delete_cookie(SESSION_COOKIE, **_COOKIE)
    return response


_add("GET", "account", _show_account)
_add("GET", "settings", _show_settings)
_add("POST", "account", _ask_for_link)
_add("GET", "link", _show_link)
_add("POST", "link", _use_link)
_add("POST", "sign_out", _sign_out)
_add("POST", "delete", _delete_account)
_add("POST", "key", _create_key)
_add("POST", "revoke_key", _revoke_key)
_add("POST", "sign_out_all", _sign_out_everywhere)
_add("POST", "keep_days", _set_days)
_add("POST", "clear", _delete_results)
_add("GET", "sign_out", _to_settings)
_add("GET", "delete", _to_settings)
_add("GET", "key", _to_settings)
_add("GET", "revoke_key", _to_settings)
_add("GET", "sign_out_all", _to_settings)
_add("GET", "keep_days", _to_settings)
# Before "result": its address has the shape of a result's.
_add("GET", "clear", _to_account)
_add("GET", "result", _show_result, RESULT_PATHS)
_add("GET", "report", _download_result, RESULT_PATHS)
_add("POST", "delete_result", _delete_result, RESULT_PATHS)
_add("GET", "delete_result", _to_account, RESULT_PATHS)
