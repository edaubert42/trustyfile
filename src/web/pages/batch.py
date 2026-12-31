"""
Several files at once (/b/<token>): one card per document, and one JSON report for all.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from markupsafe import Markup

from src.batch import BatchItem
from src.report import batch_report_filename, build_batch_report, report_json
from src.summary import generate_rich_summary
from src.web import limited
from src.web.documents import StoredBatch, to_document
from src.web.pages.upload import MAX_BATCH_FILES
from src.web.rendering import _too_complex, app_head, error_page, render_page, resolve_lang, url_with
from src.web.store import store
from src.web.views import actions
from src.web.views import batch as batch_views

router = APIRouter()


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


@router.get("/b/{token}", response_class=HTMLResponse)
def batch_page(request: Request, token: str) -> Response:
    """Several files: one card per document, each opening its results page."""
    lang = resolve_lang(request)
    batch = _stored_batch(token)
    if batch is None:
        return RedirectResponse(url_with("/", lang=lang), status_code=303)
    cards = [Markup(batch_views.card_html(item, url_with(f"/b/{token}/open/{index}", lang=lang), lang))
             for index, item in enumerate(_items_in(batch, lang))]
    return render_page(
        "batch.html",
        lang,
        head=app_head(lang, stylesheets=("results.css", "batch.css")),
        themable=True,
        title=Markup(batch_views.title_html(len(cards), lang)),
        too_many=Markup(batch_views.too_many_html(MAX_BATCH_FILES, lang)) if batch.truncated else "",
        offer_account=Markup(batch_views.offer_account_html(lang)) if batch.offer_account else "",
        cards=cards,
        icon_download=Markup(actions.ICON_DOWNLOAD),
        icon_plus=Markup(actions.ICON_PLUS),
        report_url=url_with(f"/b/{token}/report.json", lang=lang),
    )


@router.get("/b/{token}/open/{index}")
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


@router.get("/b/{token}/report.json")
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
