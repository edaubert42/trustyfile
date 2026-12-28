"""
The website: landing page, upload, results, batch — server-rendered HTML.

One FastAPI application serves the pages and, mounted underneath, the JSON
API (`src/web/api.py`). It took over from a Streamlit app without changing
what the visitor sees: the HTML of every block still comes
from `src/web/views/`, the templates only arrange those blocks on the page.

How a document travels through it:

    POST /scan             the code read by the live 2D-Doc scanner (static/scan.js)
    POST /analyse          the upload: checked, analysed, put in the store
      -> 303 /r/<token>    the results page (GET, so reload and "back" work)
         /r/<token>/page/1.png      preview, rendered on demand
         /r/<token>/original/1.png  the same page before the edits (before/after bar)
         /r/<token>/report.json     same bytes as the API answer
         /r/<token>/feedback        thumbs up / down

Several files at once land on `/b/<token>`, one row each. Nothing is written
to disk; the store (`src/web/store.py`) forgets an entry after 15 minutes
unread, and after one hour in any case. For a person signed in, the JSON report
and a small image of page 1 (never the PDF) also go, encrypted, in their history (`src/history.py`).

Run locally:
    uvicorn src.web.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from markupsafe import Markup
from starlette.concurrency import run_in_threadpool

from src.web import account, limited
from src.web import api as json_api
from src.accounts import Account, AccountStore, sign_in_enabled
from src.api_keys import DB_ENV, FreeUse, next_free_day
from src.batch import FREE_LIMIT, TOO_COMPLEX, BatchItem
from src.document_type import DECLARABLE_TYPES
from src.feedback import MAX_COMMENT_CHARS, FeedbackRecord, add_comment, save_feedback
from src.history import HistoryStore
from src.history import purge as purge_history
from src.i18n import DEFAULT_LANG, SUPPORTED_LANGS, translator
from src.intake import MAX_BYTES, NOT_A_PDF, TOO_MANY_PAGES, looks_like_photo
from src.preview import first_flagged_page
from src.report import (
    batch_report_filename,
    build_batch_report,
    build_report,
    report_filename,
    report_json,
)
from src.site import chrome
from src.site.content import SITE
from src.site.page import head_inner, landing_head_args
from src.summary import generate_rich_summary
from src.web.views.twod_doc import photo_result_html, twod_pdf_panel_html
from src.web.documents import (
    BatchFile,
    FeedbackState,
    StoredBatch,
    StoredDocument,
    StoredPhoto,
    analyse_item,
    original_png,
    page_png,
    summary_for,
    thumbnail,
    to_document,
)
from src.web.key_facts import key_facts
from src.web.rendering import (
    STYLE_TAGS,
    app_head,
    error_page,
    not_found_page,
    render_page,
    resolve_lang,
    stylesheet_tag,
    url_with,
)
from src.web.store import TTLStore
from src.web.viewmodel import module_checks
from src.web.views import actions, details, findings, limit, pricing, properties, verdict
from src.web.views import batch as batch_views
from src.web.views.account_results import kept_note_html
from src.web.views.links import GUIDES, TOOLS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT / "public" / "static"
DEMO_PDF = PUBLIC_DIR / "demo" / "facture-exemple.pdf"
DEMO_NAME = "facture-exemple.pdf"
# The sample document lives in the store under this fixed token, pinned.
DEMO_TOKEN = "demo"

# Files in one upload; the rest are dropped with a notice on the batch page.
MAX_BATCH_FILES = 10
# How long an upload waits for a free analysis slot before giving up. The
# API refuses at once (a script can retry); a person is better served by a
# short wait than by an error page.
SLOT_WAIT_S = 120
# The most a DataMatrix can hold (3116 digits): the live scanner sends nothing longer.
MAX_CODE_BYTES = 3116
# Outcomes that do not stop the live scanner: the next image may be sharper.
KEEP_LOOKING = {"photo_no_code", "photo_sig_unconfirmed"}

# Icons and images served from public/static/. In
# production Caddy serves most of these itself; the routes exist so the app
# is complete when run on its own.
PUBLIC_FILES = {
    "/favicon.ico": "favicon.ico",
    "/favicon.png": "favicon-48x48.png",
    "/favicon-48x48.png": "favicon-48x48.png",
    "/favicon-192x192.png": "favicon-192x192.png",
    "/apple-touch-icon.png": "apple-touch-icon.png",
    "/site.webmanifest": "site.webmanifest",
    "/og-image.png": "og-image-1200x630.png",
    "/logo.png": "logo.png",
}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """Get the analysis processes ready while the site starts, and keep nothing of the accounts past its time."""
    limited.warm_up()
    # On the database alone: rows may be left from before sign-in was switched off.
    purge = asyncio.create_task(_clean_up_every_hour()) if os.environ.get(DB_ENV, "").strip() else None
    yield
    if purge:
        purge.cancel()


async def _clean_up_every_hour() -> None:
    """Delete what the accounts keep past its time: now, then at each full hour, midnight UTC included."""
    while True:
        try:
            await run_in_threadpool(_clean_up)
        except Exception:  # an unreadable database must not end the task
            logger.exception("Could not clean the accounts up")
        now = datetime.now(timezone.utc)
        next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        await asyncio.sleep((next_hour - now).total_seconds())


def _clean_up() -> None:
    """The links, sessions and accounts out of date, the analyses of the days before, the expired results."""
    accounts = AccountStore.from_env()
    accounts.purge()
    purge_history(accounts.path)


app = FastAPI(title="trustyfile", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)
store = TTLStore()
# Where a visitor's analyses of the day are counted, and for whom (`_day_count`).
DayCount = tuple[AccountStore, Account] | tuple[FreeUse, str]


# --- Rendering ----------------------------------------------------------------


def _landing_head(lang: str) -> Markup:
    """<head> of the landing page: the same metadata the crawler copy declares."""
    style = STYLE_TAGS + stylesheet_tag("landing.css") + stylesheet_tag("scan.css")
    return Markup(head_inner(**landing_head_args(lang), style=style))


def _limit_page(lang: str, names: list[str], signed_in: bool) -> HTMLResponse:
    """The free PDFs of the day are used: none of the files `names` was analysed."""
    wait = next_free_day() - datetime.now(timezone.utc)
    body = limit.limit_html(names, wait, lang, signed_in=signed_in, offer_account=sign_in_enabled())
    return render_page("pricing.html", lang, status=429, head=app_head(lang, stylesheets=("pricing.css",)),
                       themable=True, lang_urls={"fr": "/", "en": "/en"}, body=Markup(body))


# --- Static files -------------------------------------------------------------


def _public_file(name: str):
    path = PUBLIC_DIR / name

    def serve() -> FileResponse:
        return FileResponse(path, headers={"Cache-Control": "public, max-age=604800"})

    return serve


for _route, _name in PUBLIC_FILES.items():
    app.add_api_route(_route, _public_file(_name), methods=["GET"], include_in_schema=False)


# --- Landing ------------------------------------------------------------------


LANDING_PATHS = {"fr": "/?lang=fr", "en": "/en"}


def _landing(request: Request, path_lang: str | None) -> HTMLResponse:
    lang = resolve_lang(request, path_lang)
    kept_days = account.history_days(request)
    page = render_page(
        "landing.html",
        lang,
        head=_landing_head(lang),
        themable=True,
        # Real addresses, not ?lang=: crawlers would index /?lang=en, /en?lang=fr...
        # as duplicates. FR keeps ?lang=fr: bare / follows the browser's language.
        lang_urls=LANDING_PATHS,
        guides=GUIDES.get(lang, []),
        tools=TOOLS.get(lang, []),
        demo_available=DEMO_PDF.exists(),
        max_bytes=MAX_BYTES,
        declarable_types=DECLARABLE_TYPES,
        kept_note=None if kept_days is None else Markup(kept_note_html(lang, kept_days)),
    )
    account.show_name(request, page)
    return page


# HEAD as well as GET: link checkers and uptime monitors ask for the headers
# only, and must not be told the home page does not exist.
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def landing_page(request: Request) -> HTMLResponse:
    """The upload page. Language from ?lang=, else the browser, else French."""
    return _landing(request, None)


@app.api_route("/en", methods=["GET", "HEAD"], response_class=HTMLResponse)
def landing_page_en(request: Request) -> HTMLResponse:
    """The upload page in English."""
    return _landing(request, "en")


# --- Pricing ------------------------------------------------------------------

PRICING_PATHS = chrome.PRICING_PATHS


def _pricing(lang: str) -> HTMLResponse:
    """The plans and their prices; one address per language, indexed."""
    urls = {code: f"{SITE}{path}" for code, path in PRICING_PATHS.items()}
    title, description = pricing.HEAD[lang]
    head = head_inner(
        lang=lang, title=title, description=description, canonical=urls[lang],
        alternates={**urls, "x-default": urls["fr"]}, json_ld=[], og_type="website",
        style=STYLE_TAGS + stylesheet_tag("pricing.css"),
    )
    return render_page("pricing.html", lang, head=Markup(head), themable=True,
                       lang_urls=PRICING_PATHS, body=Markup(pricing.pricing_html(lang)))


@app.api_route("/tarifs", methods=["GET", "HEAD"], response_class=HTMLResponse)
def pricing_page() -> HTMLResponse:
    """The pricing page in French."""
    return _pricing("fr")


@app.api_route("/en/pricing", methods=["GET", "HEAD"], response_class=HTMLResponse)
def pricing_page_en() -> HTMLResponse:
    """The pricing page in English."""
    return _pricing("en")


@app.get("/fr")
@app.get("/fr/")
def to_home_fr() -> RedirectResponse:
    """/fr asks for French: the bare / would follow the browser's language instead."""
    return RedirectResponse("/?lang=fr", status_code=301)


@app.get("/index.html")
@app.get("/r/")
@app.get("/b/")
def to_home() -> RedirectResponse:
    """Old or partial addresses lead to the upload page."""
    return RedirectResponse("/", status_code=301)


@app.get("/en/")
def to_home_en() -> RedirectResponse:
    """One address per page: /en/ is /en."""
    return RedirectResponse("/en", status_code=301)


# --- Upload -------------------------------------------------------------------


async def _read_uploads(
    request: Request,
) -> tuple[list[tuple[str, bytes, int]], bool, str | None, str | None]:
    """
    Read the uploaded files of a POST /analyse.

    Returns:
        (files, truncated, lang, document_type). Each file is (name, bytes, real size); for a
        file over the limit only the first MAX_BYTES + 1 bytes are read, which
        is enough for the checks to refuse it without holding it in memory.
        `truncated` is True when more than MAX_BATCH_FILES were sent.
        `document_type` is the type picked on the form, None for the
        automatic detection or any value outside DECLARABLE_TYPES.
    """
    form = await request.form()
    uploads = [item for item in form.getlist("files") if hasattr(item, "read") and item.filename]
    files: list[tuple[str, bytes, int]] = []
    for upload in uploads[:MAX_BATCH_FILES]:
        data = await upload.read(MAX_BYTES + 1)
        size = upload.size if upload.size is not None else len(data)
        files.append(((upload.filename or "upload.pdf")[:255], data, size))
    lang = form.get("lang")
    declared = form.get("document_type")
    return (
        files,
        len(uploads) > MAX_BATCH_FILES,
        lang if isinstance(lang, str) else None,
        declared if declared in DECLARABLE_TYPES else None,
    )


def _scan_photo(data: bytes) -> str:
    """Scan one photo for a 2D-Doc and store the outcome. Returns the token.

    Raises limited.Stopped when the scan passed a limit."""
    from src.modules.twod_doc_photo import photo_verdict, scan_photo

    result = limited.run(scan_photo, limited.DISPLAY_LIMIT_S, data)
    return _store_scan(result, *photo_verdict(result))


def _store_scan(result, level: str, message_key: str) -> str:
    """Keep the outcome of a photo scan for its results page. Returns the token."""
    # No personal data in the log: verdict key, attempt name, timing.
    logger.info("Photo scan: %s (%s) in %.2fs", message_key, result.attempt or "-", result.elapsed_s)
    return store.put(StoredPhoto(result, level, message_key))


def _scan_live(code: bytes, again: bool, lang: str) -> dict | None:
    """
    Check the code the live scanner read. Runs in the threadpool.

    Returns:
        The verdict the scanner shows and the address of the results page;
        None when it has to go on with the next image.
    """
    from src.modules.twod_doc_photo import check_code, photo_verdict

    result = check_code(code, again)
    level, message_key = photo_verdict(result)
    if message_key in KEEP_LOOKING:
        return None
    return {
        "level": level,
        "title": translator(lang)(f"{message_key}_title"),
        "url": url_with(f"/r/{_store_scan(result, level, message_key)}", lang=lang),
    }


@app.post("/scan")
async def scan_live(request: Request, again: bool = False) -> Response:
    """
    The code read by the live 2D-Doc scanner: 200 and the verdict, or 204 to go on.

    Body: the bytes of the code. `again`: the scanner read the same ones on two images.
    """
    code = await request.body()
    if not 0 < len(code) <= MAX_CODE_BYTES:
        return Response(status_code=413 if code else 400)
    answer = await run_in_threadpool(_scan_live, code, again, resolve_lang(request))
    return JSONResponse(answer) if answer else Response(status_code=204)


def _too_complex(lang: str) -> tuple[str, str, int]:
    """The error card of a document stopped over its time or memory limit."""
    return "too_complex_title", translator(lang)("too_complex_message"), 422


def _day_count(request: Request) -> DayCount:
    """The signed-in account's own count, else the one of the internet address, shared with the API."""
    user = account.current_account(request)
    if user:
        return AccountStore.from_env(), user
    return json_api.free_use, json_api.client_key(request)


def _analyse_free(
    day: DayCount, name: str, data: bytes, lang: str, document_type: str | None,
) -> tuple[BatchItem, int | str | None]:
    """
    Analyse one upload on the free plan.

    Returns:
        (item, usage id). `problem` is FREE_LIMIT when nothing is left for
        today. A document that could not be analysed is given back here; the
        caller confirms the others, or releases them if there is nothing to show.
    """
    count, who = day
    usage_id, _ = count.reserve(who)
    if usage_id is None:
        return BatchItem(name=name, size_bytes=len(data), pages=0, problem=FREE_LIMIT), None
    item = analyse_item(name, data, lang, document_type)
    if not item.ok:
        count.release(usage_id)
    return item, usage_id


def _confirm(day: DayCount, usage_id: int | str, pages: int) -> None:
    """Count the analysis. A database that fails now must not cost the visitor their report."""
    try:
        day[0].confirm(usage_id, pages)
    except sqlite3.Error:
        logger.exception("Upload not counted")


def _keep_in_history(day: DayCount, name: str, data: bytes, item: BatchItem, lang: str) -> None:
    """
    Keep the report of an analysis, and a small image, for the person signed in; for a visitor, nothing.

    No image of an identity document: even that small, it could show a face.

    The same JSON as the download of the results page. A failure must not cost them
    the page they are waiting for.
    """
    who = day[1]
    if not isinstance(who, Account):
        return
    try:
        history = HistoryStore.from_env()
        if history and history.days(who):
            report = build_report(item.result, filename=name, analysed_at=item.analysed_at,
                                  lang=lang, summary=item.summary)
            image = None if item.result.document_type == "identity" else thumbnail(data)
            history.keep(who, report_json(report), thumbnail=image)
    except Exception as exc:
        # The kind of error only: its message could quote the report.
        logger.error("Result not kept in the history: %s", type(exc).__name__)


def _analyse_single(
    day: DayCount, name: str, data: bytes, size: int, lang: str, document_type: str | None,
) -> tuple[str, object]:
    """
    Handle one uploaded file. Runs in the threadpool (CPU bound).

    Returns:
        ("redirect", token) when there is a page to show,
        ("limit", None) when the free PDFs of the day are used, or
        ("error", (title key, message, HTTP status)) when the file is refused.
    """
    t = translator(lang)
    if size > MAX_BYTES:
        megabytes = f"{size / (1024 * 1024):.1f}"
        return "error", ("too_large_title", t("too_large_message").format(size=megabytes), 413)
    # A photo (recognised by its bytes, not its name) never enters the PDF
    # pipeline: it only gets the 2D-Doc scan, and never a trust score.
    if looks_like_photo(data):
        try:
            return "redirect", _scan_photo(data)
        except limited.Stopped as exc:
            logger.warning("Photo scan stopped: %s (%d bytes)", exc, len(data))
            return "error", _too_complex(lang)

    item, usage_id = _analyse_free(day, name, data, lang, document_type)
    if item.problem == FREE_LIMIT:
        return "limit", None
    if item.problem == NOT_A_PDF:
        return "error", ("not_a_pdf_title", t("batch_problem_not_a_pdf"), 415)
    if item.problem == TOO_MANY_PAGES:
        return "error", ("too_many_pages_title", t("too_many_pages_message").format(count=item.pages), 422)
    if item.problem == TOO_COMPLEX:
        return "error", _too_complex(lang)
    if not item.ok:
        return "error", ("render_error_title", t("render_error_message"), 500)
    try:
        document = to_document(name, data, item, lang)
    except limited.Stopped:
        day[0].release(usage_id)
        return "error", _too_complex(lang)
    except Exception:
        day[0].release(usage_id)  # no results page: the file does not count
        raise
    _confirm(day, usage_id, item.pages)
    _keep_in_history(day, name, data, item, lang)
    return "redirect", store.put(document, size=len(data))


def _analyse_batch(
    day: DayCount, files: list[tuple[str, bytes, int]], truncated: bool, lang: str, document_type: str | None,
) -> str | None:
    """Analyse several files one after the other, all as the one declared type
    (or detected each). Returns the batch token, or None when the free PDFs of
    the day were already used and no file was analysed."""
    batch = StoredBatch(truncated=truncated)
    for name, data, size in files:
        if size > MAX_BYTES:
            # Refused without analysis; the bytes are not kept.
            item = BatchItem(name=name, size_bytes=size, pages=0, problem="too_large")
            data = b""
        else:
            item, usage_id = _analyse_free(day, name, data, lang, document_type)
            if item.ok:
                _confirm(day, usage_id, item.pages)
                _keep_in_history(day, name, data, item, lang)
        batch.files.append(BatchFile(name=name, data=data if item.ok else b"", item=item, summary_lang=lang))
    over_limit = [f.item.problem == FREE_LIMIT for f in batch.files]
    if all(over_limit):
        return None
    batch.offer_account = any(over_limit) and not isinstance(day[0], AccountStore) and sign_in_enabled()
    return store.put(batch, size=sum(len(f.data) for f in batch.files))


def _with_slot(work, *args):
    """Run `work` while holding one of the analysis slots shared with the API."""
    with json_api.analysis_slot(timeout=SLOT_WAIT_S):
        return work(*args)


@app.post("/analyse")
async def analyse(request: Request) -> Response:
    """
    Receive the upload form.

    One file: analysed, then redirected to its results page (or answered with
    the error card when refused). Several: analysed in turn, then redirected
    to the batch page.
    """
    files, truncated, form_lang, document_type = await _read_uploads(request)
    lang = form_lang if form_lang in SUPPORTED_LANGS else resolve_lang(request)
    if not files:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)

    started = time.monotonic()
    try:
        day = await run_in_threadpool(_day_count, request)
        signed_in = isinstance(day[0], AccountStore)
        if len(files) == 1:
            name, data, size = files[0]
            kind, payload = await run_in_threadpool(
                _with_slot, _analyse_single, day, name, data, size, lang, document_type)
            if kind == "limit":
                return _limit_page(lang, [name], signed_in)
            if kind == "error":
                title_key, message, status = payload
                return error_page(lang, title_key, message, status)
            target = url_with(f"/r/{payload}", lang=lang)
        else:
            token = await run_in_threadpool(
                _with_slot, _analyse_batch, day, files, truncated, lang, document_type)
            if token is None:
                return _limit_page(lang, [name for name, _, _ in files], signed_in)
            target = url_with(f"/b/{token}", lang=lang)
    except Exception:
        logger.exception("upload handling failed (%d file(s))", len(files))
        t = translator(lang)
        return error_page(lang, "render_error_title", t("render_error_message"), 500)
    logger.info("Upload handled: %d file(s) in %.1fs", len(files), time.monotonic() - started)
    # 303: the browser follows with a GET, so reloading the results page
    # does not send the document again.
    return RedirectResponse(target, status_code=303)


# --- Results ------------------------------------------------------------------

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _demo_document(lang: str) -> StoredDocument | None:
    """The sample document, analysed once per process and pinned in the store."""
    document = store.get(DEMO_TOKEN)
    if document is None and DEMO_PDF.exists():
        data = DEMO_PDF.read_bytes()
        item = analyse_item(DEMO_NAME, data, lang)
        if not item.ok:
            return None
        document = to_document(DEMO_NAME, data, item, lang, demo=True)
        store.put(document, token=DEMO_TOKEN, pinned=True)
    return document


def _results_blocks(document: StoredDocument, token: str, lang: str) -> dict:
    """Every HTML block of the results page, built by src/web/views."""
    result, view = document.result, document.view
    summary = summary_for(document, lang)
    # One fold for everything below the verdict: the evidence bars, every
    # point found, what the file contains, then the per-check results.
    file_panels = (
        details.history_panel_html(view, lang)
        + details.entities_panel_html(result, view.full_text, lang)
        + details.bank_panel_html(result, view.full_text, lang)
        + details.mrz_panel_html(result, lang)
    )
    checks = module_checks(result)
    # What went right is worth a list when nothing louder is on the page.
    show_clean = result.band in ("GENUINE", "REVIEW") and not document.twod_docs
    blocks = {
        "print_header": verdict.print_header_html(document.name, result.file_hash, document.analysed_at, lang),
        "hero": verdict.hero_html(result, view, summary, key_facts(result, view, lang), lang, demo=document.demo),
        "reasons": findings.reasons_html(result, view, lang),
        # The signed barcode data is what a reader checks first: not folded.
        "twod_doc": twod_pdf_panel_html(document.twod_docs, document.twod_signatures, lang),
        "clean_checks": findings.clean_checks_html(checks, lang) if show_clean else "",
        "actions": actions.actions_html(url_with(f"/r/{token}/report.json", lang=lang), lang),
        "feedback_question": actions.feedback_question_html(lang),
        "feedback_thanks": actions.feedback_thanks_html(lang),
        "feedback_privacy": actions.feedback_privacy_html(lang),
        "history": findings.history_html(view, lang),
        "properties_label": properties.properties_label_html(view, lang),
        "properties": properties.file_properties_html(view, lang),
        "all_details": details.all_details_html(
            findings.evidence_bars_html(result, lang),
            details.issues_html(view.all_flags, result.document_type, lang),
            file_panels,
            details.modules_panel_html(result, lang),
            lang,
            has_score=result.band != "UNVERIFIABLE",
            checks=checks,
        ),
    }
    return {name: Markup(html) for name, html in blocks.items()}


def _results_page(request: Request, token: str, document: StoredDocument, lang: str) -> HTMLResponse:
    """The results page of one stored document."""
    try:
        blocks = _results_blocks(document, token, lang)
    except Exception:
        # The analyzer isolates each detection module, but nothing guards the
        # rendering: one odd flag detail must show the usual card, not a
        # traceback. Full trace in the server log.
        logger.exception("results rendering failed")
        t = translator(lang)
        return error_page(lang, "render_error_title", t("render_error_message"), 500)

    page_count = document.view.page_count
    # Default page: the first one carrying a highlighted finding.
    page_number = min(first_flagged_page(document.result) + 1, page_count)
    came_from = request.query_params.get("from", "")
    batch_url = url_with(f"/b/{came_from}", lang=lang) if _TOKEN_RE.match(came_from) else None
    description = translator(lang)("demo_meta_description") if document.demo else None
    return render_page(
        "results.html",
        lang,
        head=app_head(lang, description, stylesheets=("results.css",)),
        token=token,
        tone=verdict.BAND_TONE[document.result.band][0],
        demo=document.demo,
        batch_url=batch_url,
        page_count=page_count,
        page_number=page_number,
        themable=True,
        vote=document.vote,
        comment_sent=document.comment_sent,
        max_comment_chars=MAX_COMMENT_CHARS,
        # 1-based pages where the earlier version looks different: the
        # preview gets the before/after bar on those pages only.
        changed_pages=[i + 1 for i in document.recovered.pages] if document.recovered else [],
        **blocks,
    )


@app.get("/demo", response_class=HTMLResponse)
async def demo_page(request: Request) -> Response:
    """The sample document's results page."""
    lang = resolve_lang(request)
    document = await run_in_threadpool(_demo_document, lang)
    if document is None:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)
    return await run_in_threadpool(_results_page, request, DEMO_TOKEN, document, lang)


@app.get("/r/{token}", response_class=HTMLResponse)
def results_page(request: Request, token: str) -> Response:
    """Results of one upload: a document's analysis or a photo's 2D-Doc scan."""
    lang = resolve_lang(request)
    entry = store.get(token)
    if isinstance(entry, StoredPhoto):
        card = photo_result_html(entry.result, entry.level, entry.message_key, lang)
        return render_page("photo.html", lang, head=app_head(lang, stylesheets=("results.css",)),
                           themable=True, card=Markup(card))
    if isinstance(entry, StoredDocument):
        return _results_page(request, token, entry, lang)
    # Unknown or expired: back to the upload page, as a lost session was.
    return RedirectResponse(url_with("/", lang=lang), status_code=303)


def _stored_document(token: str) -> StoredDocument | None:
    # The demo's URLs are public and crawled: build it if no one opened /demo since the restart.
    if token == DEMO_TOKEN:
        return _demo_document(DEFAULT_LANG)
    entry = store.get(token)
    return entry if isinstance(entry, StoredDocument) else None


@app.get("/r/{token}/page/{number}.png")
def preview_page(token: str, number: int) -> Response:
    """One page of the document as an image, tamper regions highlighted."""
    document = _stored_document(token)
    if document is None or not 1 <= number <= document.view.page_count:
        return Response(status_code=404)
    try:
        image = page_png(document, number - 1)
    except Exception:
        logger.exception("preview rendering failed")
        return Response(status_code=500)
    # private: the image is one visitor's document, never for a shared cache.
    return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=900"})


@app.get("/r/{token}/original/{number}.png")
def original_page(token: str, number: int) -> Response:
    """The "before" layer of the preview: a changed page as it was first saved."""
    document = _stored_document(token)
    if document is None or document.recovered is None or number - 1 not in document.recovered.pages:
        return Response(status_code=404)
    try:
        image = original_png(document, number - 1)
    except Exception:
        logger.exception("before/after rendering failed")
        return Response(status_code=500)
    return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=900"})


@app.get("/r/{token}/report.json")
def report_download(request: Request, token: str) -> Response:
    """The JSON report — the same serializer the API endpoint returns."""
    document = _stored_document(token)
    if document is None:
        return Response(status_code=404)
    lang = resolve_lang(request)
    text = report_json(build_report(
        document.result,
        filename=document.name,
        analysed_at=document.analysed_at,
        lang=lang,
        summary=summary_for(document, lang),
    ))
    filename = report_filename(document.result)
    return Response(
        text,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            # robots.txt lets crawlers fetch the demo's copy; never index it.
            "X-Robots-Tag": "noindex",
        },
    )


def _feedback_state(document: StoredDocument, ticket: object) -> tuple[StoredDocument | FeedbackState, str | None]:
    """
    Where this visitor's vote is kept, and the ticket to send back.

    An uploaded document carries its own vote. The sample document is shared
    by every visitor, so each voter gets a small entry of their own in the
    store; its token is the ticket the browser returns with the next call.
    """
    if not document.demo:
        return document, None
    if isinstance(ticket, str) and _TOKEN_RE.match(ticket):
        state = store.get(ticket)
        if isinstance(state, FeedbackState):
            return state, ticket
    state = FeedbackState()
    return state, store.put(state)


@app.post("/r/{token}/feedback")
async def feedback(request: Request, token: str) -> JSONResponse:
    """
    Record a thumbs up/down, or the comment that follows a thumbs down.

    Body (JSON): `{"vote": "up" | "down"}` or `{"comment": "..."}`, plus the
    `ticket` of a previous answer when there was one. Stored by
    src/feedback.py: always a log line, plus a database row when configured.
    Never the document.
    """
    document = _stored_document(token)
    if document is None:
        return JSONResponse({"ok": False}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False}, status_code=400)

    vote, comment = body.get("vote"), body.get("comment")
    if vote not in ("up", "down") and not isinstance(comment, str):
        return JSONResponse({"ok": False}, status_code=400)
    state, ticket = _feedback_state(document, body.get("ticket"))
    answer = {"ok": True} if ticket is None else {"ok": True, "ticket": ticket}

    if vote in ("up", "down"):
        result = document.result
        # One opinion = one row: a changed mind updates the stored vote.
        state.feedback_id = save_feedback(
            FeedbackRecord(
                rating=vote,
                band=result.band,
                score=None if result.band == "UNVERIFIABLE" else result.trust_score,
                document_type=result.document_type,
                flag_codes=[flag.code for flag in document.view.all_flags],
                lang=resolve_lang(request),
            ),
            feedback_id=state.feedback_id,
        )
        state.vote = vote
        return JSONResponse(answer)

    add_comment(state.feedback_id, comment[:MAX_COMMENT_CHARS])
    state.comment_sent = True
    return JSONResponse(answer)


# --- Batch --------------------------------------------------------------------


def _stored_batch(token: str) -> StoredBatch | None:
    entry = store.get(token)
    return entry if isinstance(entry, StoredBatch) else None


def _items_in(batch: StoredBatch, lang: str) -> list[BatchItem]:
    """The batch's items with their summary in `lang` (rewritten if needed)."""
    for file in batch.files:
        if file.item.ok and file.summary_lang != lang:
            file.item.summary = generate_rich_summary(file.item.result, lang=lang)
            file.summary_lang = lang
    return [file.item for file in batch.files]


@app.get("/b/{token}", response_class=HTMLResponse)
def batch_page(request: Request, token: str) -> Response:
    """Several files: one row per document, each opening its results page."""
    lang = resolve_lang(request)
    batch = _stored_batch(token)
    if batch is None:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)
    rows = []
    for index, item in enumerate(_items_in(batch, lang)):
        band, score, finding = batch_views.row_cells_html(item, lang)
        rows.append({
            "name": Markup(batch_views.file_name_html(item.name)),
            "band": Markup(band),
            "score": Markup(score),
            "finding": Markup(finding),
            "open_url": url_with(f"/b/{token}/open/{index}", lang=lang) if item.ok else None,
        })
    total = sum(batch_views.COLUMN_WIDTHS)
    return render_page(
        "batch.html",
        lang,
        title=Markup(batch_views.title_html(len(rows), lang)),
        too_many=Markup(batch_views.too_many_html(MAX_BATCH_FILES, lang)) if batch.truncated else None,
        offer_account=Markup(batch_views.offer_account_html(lang)) if batch.offer_account else None,
        headings=[Markup(batch_views.column_heading_html(key, lang)) for key in batch_views.COLUMN_KEYS],
        # Column widths as percentages, the way Streamlit laid them out.
        widths=[f"{100 * weight / total:.4f}%" for weight in batch_views.COLUMN_WIDTHS],
        rows=rows,
        report_url=url_with(f"/b/{token}/report.json", lang=lang),
    )


@app.get("/b/{token}/open/{index}")
def batch_open(request: Request, token: str, index: int) -> Response:
    """Open one row of a batch as a full results page (analysed already)."""
    lang = resolve_lang(request)
    batch = _stored_batch(token)
    if batch is None:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)
    if not 0 <= index < len(batch.files) or not batch.files[index].item.ok:
        return RedirectResponse(url_with(f"/b/{token}", lang=lang), status_code=303)
    file = batch.files[index]
    if file.document_token is None or store.get(file.document_token) is None:
        # Built on first opening: the view model reads the PDF once more
        # (text, revision history), which nine unopened rows never need.
        try:
            document = to_document(file.name, file.data, file.item, file.summary_lang)
        except limited.Stopped:
            return error_page(lang, *_too_complex(lang))
        # size=0: the bytes are already counted with the batch entry.
        file.document_token = store.put(document, size=0)
    return RedirectResponse(url_with(f"/r/{file.document_token}", lang=lang, **{"from": token}), status_code=303)


@app.get("/b/{token}/report.json")
def batch_report(request: Request, token: str) -> Response:
    """The whole batch as one JSON file: every row, analysed or not."""
    batch = _stored_batch(token)
    if batch is None:
        return Response(status_code=404)
    lang = resolve_lang(request)
    when = datetime.now()
    text = report_json(build_batch_report(
        _items_in(batch, lang), lang=lang, analysed_at=when.strftime("%Y-%m-%d %H:%M"),
    ))
    return Response(
        text,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{batch_report_filename(when)}"'},
    )


# --- Accounts, assets and API -------------------------------------------------

# Before the mounts: the last one answers every address left.
app.include_router(account.router)
app.mount("/assets", StaticFiles(directory=WEB_DIR / "static"), name="assets")


async def _api_or_not_found(scope, receive, send) -> None:
    """
    What no route above matched: the JSON API, or a 404 page.

    /api/* belongs to the API application (src/web/api.py), which answers in
    JSON, errors included. Any other address is a person or a crawler on a
    page that does not exist: they get the usual card and an honest 404.
    """
    if scope["type"] != "http" or scope["path"].startswith("/api/"):
        await json_api.api(scope, receive, send)
        return
    await not_found_page(Request(scope, receive))(scope, receive, send)


app.mount("/", _api_or_not_found)
