"""
The 2D-Doc of a photo, or of the live scanner (POST /scan, static/scan.js).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from src.i18n import translator
from src.web import limited
from src.web.documents import StoredPhoto
from src.web.rendering import resolve_lang, url_with
from src.web.store import store

logger = logging.getLogger(__name__)
router = APIRouter()

# The most a DataMatrix can hold (3116 digits): the live scanner sends nothing longer.
MAX_CODE_BYTES = 3116
# Outcomes that do not stop the live scanner: the next image may be sharper.
KEEP_LOOKING = {"photo_no_code", "photo_sig_unconfirmed"}


def _scan_photo(data: bytes) -> str:
    """Scan one photo for a 2D-Doc and store the outcome. Returns the token.

    Raises limited.Stopped when the scan passed a limit."""
    from src.modules.twod_doc.photo import photo_verdict, scan_photo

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
    from src.modules.twod_doc.photo import check_code, photo_verdict

    result = check_code(code, again)
    level, message_key = photo_verdict(result)
    if message_key in KEEP_LOOKING:
        return None
    return {
        "level": level,
        "title": translator(lang)(f"{message_key}_title"),
        "url": url_with(f"/r/{_store_scan(result, level, message_key)}", lang=lang),
    }


@router.post("/scan")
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
