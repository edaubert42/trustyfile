"""
The plans and their prices: /tarifs, /en/pricing.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from markupsafe import Markup

from src.site import chrome
from src.site.content import SITE
from src.site.page import faq_ld, head_inner
from src.web.rendering import STYLE_TAGS, render_page, stylesheet_tag
from src.web.views import pricing

router = APIRouter()

PRICING_PATHS = chrome.PRICING_PATHS


def _pricing(lang: str) -> HTMLResponse:
    """The plans and their prices; one address per language, indexed."""
    urls = {code: f"{SITE}{path}" for code, path in PRICING_PATHS.items()}
    title, description = pricing.HEAD[lang]
    pricing_faq = list(pricing.COPY[lang]["faq"])
    head = head_inner(
        lang=lang, title=title, description=description, canonical=urls[lang],
        alternates={**urls, "x-default": urls["fr"]}, json_ld=[faq_ld(pricing_faq)], og_type="website",
        style=STYLE_TAGS + stylesheet_tag("pricing.css"),
    )
    return render_page("pricing.html", lang, head=Markup(head), themable=True,
                       lang_urls=PRICING_PATHS, body=Markup(pricing.pricing_html(lang)))


@router.api_route("/tarifs", methods=["GET", "HEAD"], response_class=HTMLResponse)
def pricing_page() -> HTMLResponse:
    """The pricing page in French."""
    return _pricing("fr")


@router.api_route("/en/pricing", methods=["GET", "HEAD"], response_class=HTMLResponse)
def pricing_page_en() -> HTMLResponse:
    """The pricing page in English."""
    return _pricing("en")
