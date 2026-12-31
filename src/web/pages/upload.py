"""
The upload (POST /analyse): each file checked, counted, analysed and put in the store, then a redirect.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from markupsafe import Markup
from starlette.concurrency import run_in_threadpool

from src.accounts import Account, AccountStore, sign_in_enabled
from src.api_keys import FreeUse, next_free_day
from src.batch import FREE_LIMIT, TOO_COMPLEX, BatchItem
from src.document_type import DECLARABLE_TYPES
from src.history import HistoryStore
from src.i18n import SUPPORTED_LANGS, translator
from src.intake import MAX_BYTES, NOT_A_PDF, TOO_MANY_PAGES, check_pdf, looks_like_pdf, looks_like_photo
from src.report import build_report, report_json
from src.web import account, limited
from src.web.api.limits import analysis_slot, client_key, free_use
from src.web.documents import BatchFile, StoredBatch, analyse_item, thumbnail, to_document
from src.web.pages.scan import _scan_photo
from src.web.rendering import _too_complex, app_head, error_page, render_page, resolve_lang, url_with
from src.web.store import store
from src.web.views import limit

logger = logging.getLogger(__name__)
router = APIRouter()

# Files in one upload; the rest are dropped with a notice on the batch page.
MAX_BATCH_FILES = 10
# How long an upload waits for a free analysis slot before giving up. The
# API refuses at once (a script can retry); a person is better served by a
# short wait than by an error page.
SLOT_WAIT_S = 120
# Where a visitor's analyses of the day are counted, and for whom (`_day_count`).
DayCount = tuple[AccountStore, Account] | tuple[FreeUse, str]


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


def _limit_page(lang: str, names: list[str], signed_in: bool) -> HTMLResponse:
    """The free PDFs of the day are used: none of the files `names` was analysed."""
    wait = next_free_day() - datetime.now(timezone.utc)
    body = limit.limit_html(names, wait, lang, signed_in=signed_in, offer_account=sign_in_enabled())
    return render_page("pricing.html", lang, status=429, head=app_head(lang, stylesheets=("pricing.css",)),
                       themable=True, lang_urls={"fr": "/", "en": "/en"}, body=Markup(body))


def _day_count(request: Request) -> DayCount:
    """The signed-in account's own count, else the one of the internet address, shared with the API."""
    user = account.current_account(request)
    if user:
        return AccountStore.from_env(), user
    return free_use, client_key(request)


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
    if not looks_like_pdf(data):  # said even when nothing is left for today
        return BatchItem(name=name, size_bytes=len(data), pages=0, problem=check_pdf(data)[0]), None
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
            history.keep(who, report_json(report), thumbnail=thumbnail(data, item.result))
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
        if lang == "fr":
            megabytes = megabytes.replace(".", ",")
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
    with analysis_slot(timeout=SLOT_WAIT_S):
        return work(*args)


@router.post("/analyse")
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
