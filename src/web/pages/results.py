"""
The results of one upload (/r/<token>) or of the sample document (/demo): page, preview images, JSON report.
"""

from __future__ import annotations

import logging
import re

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from markupsafe import Markup
from starlette.concurrency import run_in_threadpool

from src.feedback import MAX_COMMENT_CHARS
from src.i18n import DEFAULT_LANG, translator
from src.preview import first_flagged_page
from src.report import build_report, report_filename, report_json
from src.web.documents import StoredDocument, StoredPhoto, original_png, page_png, summary_for
from src.web.key_facts import key_facts
from src.web.pages.demo import DEMO_TOKEN, _demo_document
from src.web.rendering import app_head, error_page, render_page, resolve_lang, url_with
from src.web.store import store
from src.web.viewmodel import module_checks
from src.web.views import actions, details, findings, properties, verdict
from src.web.views.twod_doc import photo_result_html, twod_pdf_panel_html

logger = logging.getLogger(__name__)
router = APIRouter()

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _stored_document(token: str) -> StoredDocument | None:
    # The demo's URLs are public and crawled: build it if no one opened /demo since the restart.
    if token == DEMO_TOKEN:
        return _demo_document(DEFAULT_LANG)
    entry = store.get(token)
    return entry if isinstance(entry, StoredDocument) else None


def _results_blocks(document: StoredDocument, token: str, lang: str) -> dict:
    """Every HTML block of the results page, built by src/web/views."""
    result, view = document.result, document.view
    summary = summary_for(document, lang)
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
        "all_details": details.all_details_html(result, view, checks, lang),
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


@router.get("/demo", response_class=HTMLResponse)
async def demo_page(request: Request) -> Response:
    """The sample document's results page."""
    lang = resolve_lang(request)
    document = await run_in_threadpool(_demo_document, lang)
    if document is None:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)
    return await run_in_threadpool(_results_page, request, DEMO_TOKEN, document, lang)


@router.get("/r/{token}", response_class=HTMLResponse)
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


@router.get("/r/{token}/page/{number}.png")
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


@router.get("/r/{token}/original/{number}.png")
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


@router.get("/r/{token}/report.json")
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
