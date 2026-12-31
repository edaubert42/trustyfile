"""
The routes a customer calls: analyse a PDF, read the quota of a key, health.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials
from starlette.concurrency import run_in_threadpool

from src.accounts import Account
from src.analyzer import TrustyFileAnalyzer
from src.api_keys import SHOWN_CHARS
from src.document_type import DECLARABLE_TYPES
from src.intake import MAX_BYTES, MAX_PAGES, looks_like_pdf, page_count
from src.pipeline import temporary_pdf
from src.report import SCHEMA_VERSION, build_report, report_json
from src.web import limited
from src.web.api.auth import _authenticate, _bearer, _quota_headers
from src.web.api.errors import (
    MSG_ACCOUNT_USED, MSG_ANALYSIS_FAILED, MSG_BUSY, MSG_FREE_USED, MSG_KEYS_UNAVAILABLE,
    MSG_NOT_A_PDF, MSG_QUOTA_EXCEEDED, MSG_RATE_LIMITED, MSG_TOO_COMPLEX, MSG_TOO_LARGE,
    MSG_TOO_MANY_PAGES, _error,
)
from src.web.api.limits import _analysis_slots, _limiter, client_key, free_use

logger = logging.getLogger(__name__)
router = APIRouter()

# MAX_BYTES / MAX_PAGES come from src/intake.py — the same numbers the batch
# page enforces and the disclaimer promises ("PDF only, 10 MB, 20 pages").
# The upload is read in slices of this size, so a body far over MAX_BYTES is
# refused after MAX_BYTES plus one slice instead of being buffered whole.
READ_CHUNK = 1 << 20

RETRY_AFTER_BUSY_S = 5


def _run_analysis(data: bytes, *, filename: str, lang: str, external: bool, document_type: str | None) -> str:
    """
    The blocking part, run in a child process: temp file → analyzer → report text.

    The analyzer reads a path, so the bytes are written to a temp file for
    exactly this call; `temporary_pdf` deletes the file even when a module
    raises, which is what makes "not retained" true.
    """
    with temporary_pdf(data) as tmp_path:
        # Same options as the web pages (src/web/documents.py): QR scan on, INSEE/VIES per the
        # caller's choice, IBAN API only when the key is configured.
        iban_key = os.environ.get("IBAN_API_KEY")
        analyzer = TrustyFileAnalyzer(
            enable_external=external,
            enable_qr_scan=True,
            enable_iban_check=bool(iban_key),
            iban_api_key=iban_key,
        )
        result = analyzer.analyze(tmp_path, document_type=document_type)
        report = build_report(
            result,
            filename=filename,
            analysed_at=datetime.now(timezone.utc),
            lang=lang,
        )
        return report_json(report)


@router.get("/api/v1/health", summary="Liveness check")
def health() -> dict:
    """Says the API is up and which report schema it speaks."""
    return {"status": "ok", "schema_version": SCHEMA_VERSION}


@router.post(
    "/api/v1/analyze",
    summary="Analyse one PDF",
    response_description="The analysis report (see src/report.py for the schema).",
    responses={
        401: {"description": "API key invalid, revoked or expired"},
        413: {"description": "File larger than 10 MB"},
        415: {"description": "Not a PDF"},
        422: {"description": "More than 20 pages, too long to analyse, or invalid parameters"},
        429: {"description": "Rate limit, monthly quota or free analyses of the day reached (Retry-After header)"},
        503: {"description": "Every analysis slot busy (Retry-After header)"},
    },
)
async def analyze(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    file: UploadFile = File(..., description="The PDF to analyse — 10 MB and 20 pages at most."),
    lang: Literal["fr", "en"] = Query("fr", description="Language of the sentences and verdict."),
    external: bool = Query(
        True,
        description=(
            "Verify SIRET/VAT against INSEE/VIES (network calls), as the web UI does. "
            "Set false for an offline analysis of the file alone."
        ),
    ),
    # Literal over the tuple: the allowed values come from one place, and
    # anything else is a 422 before the quota is touched.
    document_type: Literal[DECLARABLE_TYPES] | None = Query(  # type: ignore[valid-type]
        None,
        description=(
            "The document's type, when you know it: used instead of the automatic "
            "detection. Omit it to let trustyfile detect the type."
        ),
    ),
) -> Response:
    """
    Analyse the uploaded PDF and return its report.

    The steps: API key, size check, page-count check, quota, then the
    analyzer, then the report. Each refusal is a status code with a JSON
    ``error`` body; success is the report text, byte-identical to the
    results-page download for the same document and language. A refused file
    (413, 415, 422) spends no quota: the unit is taken only once the file is
    known to be analysable.
    """
    # Any Authorization header has to hold a good key: a typo must not pass for the free plan.
    if "authorization" in request.headers:
        auth = _authenticate(credentials)
        if isinstance(auth, JSONResponse):
            return auth
        store, key = auth
        if isinstance(key, Account):
            caller = bucket = f"account:{key.id}"  # a new key does not start a new minute
            quota_message = MSG_ACCOUNT_USED
        else:
            caller = bucket = f"key:{key.id}"
            quota_message = MSG_QUOTA_EXCEEDED
    else:
        store, key = free_use, client_key(request)
        caller, bucket = "free plan", f"free:{key}"  # the address stays out of the logs
        quota_message = MSG_FREE_USED
    if not _limiter.allow(bucket):
        return _error(429, "RATE_LIMITED", MSG_RATE_LIMITED, retry_after=_limiter.retry_after(bucket))

    # Read in slices and stop at the limit: Caddy already caps the body at
    # the edge, but the API must hold the line on its own when run without it.
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(READ_CHUNK):
        total += len(chunk)
        if total > MAX_BYTES:
            return _error(413, "FILE_TOO_LARGE", MSG_TOO_LARGE.format(limit_mb=MAX_BYTES // (1024 * 1024)))
        chunks.append(chunk)
    data = b"".join(chunks)

    if not looks_like_pdf(data):
        return _error(415, "NOT_A_PDF", MSG_NOT_A_PDF)
    try:
        pages = await run_in_threadpool(limited.run, page_count, limited.DISPLAY_LIMIT_S, data)
    except limited.Stopped:
        return _error(422, "TOO_COMPLEX", MSG_TOO_COMPLEX)
    if not pages:  # None (unparsable) or 0 (nothing to analyse)
        return _error(415, "NOT_A_PDF", MSG_NOT_A_PDF)
    if pages > MAX_PAGES:
        return _error(422, "TOO_MANY_PAGES", MSG_TOO_MANY_PAGES.format(count=pages, limit=MAX_PAGES))

    try:
        usage_id, quota = await run_in_threadpool(store.reserve, key)
    except sqlite3.Error:
        logger.exception("API quota reservation failed (%s)", caller)
        return _error(503, "API_KEYS_UNAVAILABLE", MSG_KEYS_UNAVAILABLE, retry_after=60)
    if usage_id is None:
        response = _error(
            429,
            "QUOTA_EXCEEDED",
            quota_message.format(limit=quota.limit, date=quota.resets_at.date().isoformat()),
            retry_after=max(1, math.ceil((quota.resets_at - datetime.now(timezone.utc)).total_seconds())),
        )
        response.headers.update(_quota_headers(quota))
        return response

    # From here a unit is reserved: every exit but success gives it back.
    if not _analysis_slots.acquire(blocking=False):
        await run_in_threadpool(store.release, usage_id)
        return _error(503, "BUSY", MSG_BUSY, retry_after=RETRY_AFTER_BUSY_S)
    started = time.monotonic()
    try:
        text = await run_in_threadpool(
            limited.run,
            _run_analysis,
            limited.ANALYSIS_LIMIT_S,
            data,
            filename=((file.filename or "").strip() or "upload.pdf")[:255],
            lang=lang,
            external=external,
            document_type=document_type,
        )
    except limited.Stopped as exc:
        logger.warning("API analysis stopped: %s (%d bytes, %d pages)", exc, total, pages)
        await run_in_threadpool(store.release, usage_id)
        return _error(422, "TOO_COMPLEX", MSG_TOO_COMPLEX)
    except Exception:
        # Full traceback to the server log; a stable, content-free message
        # to the caller (module internals and file text stay inside).
        logger.exception("API analysis failed (%d bytes, %d pages)", total, pages)
        await run_in_threadpool(store.release, usage_id)
        return _error(500, "ANALYSIS_FAILED", MSG_ANALYSIS_FAILED)
    finally:
        _analysis_slots.release()

    try:
        await run_in_threadpool(store.confirm, usage_id, pages)
    except sqlite3.Error:
        # The customer has their report; the row stays pending and stops
        # counting after PENDING_TTL. One unbilled analysis beats a lost answer.
        logger.exception("API usage confirmation failed (%s)", caller)

    logger.info(
        "API analysis done: %s, %d bytes, %d pages, %.1fs",
        caller, total, pages, time.monotonic() - started,
    )
    return Response(content=text, media_type="application/json", headers=_quota_headers(quota))


@router.get("/api/v1/usage", summary="Your key's quota")
def usage(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Response:
    """
    The calling key's quota, analyses used and reset date. Spends nothing.

    The key of an account has a `daily_quota`, shared with the website; a key made
    on request has a `monthly_quota`.
    """
    auth = _authenticate(credentials)
    if isinstance(auth, JSONResponse):
        return auth
    store, key = auth
    try:
        quota = store.quota(key)
    except sqlite3.Error:
        logger.exception("API quota read failed (%s %d)", type(key).__name__, key.id)
        return _error(503, "API_KEYS_UNAVAILABLE", MSG_KEYS_UNAVAILABLE, retry_after=60)
    if isinstance(key, Account):
        # Without the address of the account: whoever holds the key could read it.
        return JSONResponse(
            {
                "key": credentials.credentials[:SHOWN_CHARS],
                "daily_quota": quota.limit,
                "used": quota.used,
                "remaining": quota.remaining,
                "resets_at": quota.resets_at.isoformat(),
            },
            headers=_quota_headers(quota),
        )
    return JSONResponse(
        {
            "name": key.name,
            "key": key.shown,
            "monthly_quota": quota.limit,
            "used": quota.used,
            "remaining": quota.remaining,
            "resets_at": quota.resets_at.isoformat(),
            "expires_at": key.expires_at.isoformat() if key.expires_at else None,
        },
        headers=_quota_headers(quota),
    )
