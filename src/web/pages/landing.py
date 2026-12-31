"""
The upload page, in French (/) and in English (/en), and the old addresses that lead to it.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from markupsafe import Markup

from src.document_type import DECLARABLE_TYPES
from src.intake import MAX_BYTES
from src.site.content import CHROME
from src.site.page import head_inner, landing_head_args
from src.web import account
from src.web.pages.demo import DEMO_PDF
from src.web.rendering import STYLE_TAGS, render_page, resolve_lang, stylesheet_tag
from src.web.views.account_results import kept_note_html
from src.web.views.links import GUIDES, TOOLS

router = APIRouter()

LANDING_PATHS = {"fr": "/?lang=fr", "en": "/en"}


def _landing_head(lang: str) -> Markup:
    """<head> of the landing page: the same metadata the crawler copy declares."""
    style = STYLE_TAGS + stylesheet_tag("landing.css") + stylesheet_tag("scan.css")
    return Markup(head_inner(**landing_head_args(lang), style=style))


def _landing(request: Request, path_lang: str | None) -> HTMLResponse:
    lang = resolve_lang(request, path_lang)
    kept_days = account.history_days(request)
    asked_type = request.query_params.get("type", "")
    picked_type = asked_type if asked_type in DECLARABLE_TYPES else ""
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
        landing_faq=CHROME[lang]["landing_faq"],
        demo_available=DEMO_PDF.exists(),
        max_bytes=MAX_BYTES,
        declarable_types=DECLARABLE_TYPES,
        picked_type=picked_type,
        kept_note=None if kept_days is None else Markup(kept_note_html(lang, kept_days)),
    )
    account.show_name(request, page)
    return page


# HEAD as well as GET: link checkers and uptime monitors ask for the headers
# only, and must not be told the home page does not exist.
@router.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def landing_page(request: Request) -> HTMLResponse:
    """The upload page. Language from ?lang=, else the browser, else French."""
    return _landing(request, None)


@router.api_route("/en", methods=["GET", "HEAD"], response_class=HTMLResponse)
def landing_page_en(request: Request) -> HTMLResponse:
    """The upload page in English."""
    return _landing(request, "en")


@router.get("/fr")
@router.get("/fr/")
def to_home_fr() -> RedirectResponse:
    """/fr asks for French: the bare / would follow the browser's language instead."""
    return RedirectResponse("/?lang=fr", status_code=301)


@router.get("/index.html")
@router.get("/r/")
@router.get("/b/")
def to_home() -> RedirectResponse:
    """Old or partial addresses lead to the upload page."""
    return RedirectResponse("/", status_code=301)


@router.get("/en/")
def to_home_en() -> RedirectResponse:
    """One address per page: /en/ is /en."""
    return RedirectResponse("/en", status_code=301)
