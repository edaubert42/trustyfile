"""
How a page of the web app is put together: the language of a request, the
<head>, the template around a body, the error card.

Shared by the site's pages (src/web/pages/) and the account pages
(src/web/account.py). The HTML of the blocks comes from src/web/views.
"""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from src.accounts import sign_in_enabled
from src.i18n import DEFAULT_LANG, SUPPORTED_LANGS, parse_accept_language, translator
from src.site import chrome
from src.web.views import errors

WEB_DIR = Path(__file__).resolve().parent

_templates = Environment(
    loader=FileSystemLoader(WEB_DIR / "templates"),
    # Templates escape by default; only the HTML built by src/web/views
    # (which escapes its own inputs) is passed through as Markup.
    autoescape=select_autoescape(["html"]),
)


def _asset_version() -> str:
    """Short hash of the stylesheets and scripts, appended to their URLs so a
    deploy is picked up at once while browsers cache the files for long."""
    digest = hashlib.sha256()
    static = WEB_DIR / "static"
    for path in [*sorted(static.glob("*.css")), static / "app.js", *sorted(static.glob("scan*.js"))]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


ASSET_VERSION = _asset_version()
# The font preload, chrome.css and chrome.js come from base.html (src/site/chrome.py).
STYLE_TAGS = f'    <link rel="stylesheet" href="/assets/app.css?v={ASSET_VERSION}">'


# --- Language and URLs --------------------------------------------------------


def resolve_lang(request: Request, path_lang: str | None = None) -> str:
    """
    Language of a request.

    Order: `?lang=` in the URL (the footer toggle, always wins), then the
    language the path stands for (`/en`), then the browser's Accept-Language
    header, then French.
    """
    asked = request.query_params.get("lang")
    if asked in SUPPORTED_LANGS:
        return asked
    if path_lang:
        return path_lang
    return parse_accept_language(request.headers.get("accept-language", "")) or DEFAULT_LANG


def url_with(path: str, **params: str | int | None) -> str:
    """`path` with a query string, skipping parameters that are None."""
    kept = {key: value for key, value in params.items() if value is not None}
    return f"{path}?{urlencode(kept)}" if kept else path


# --- Rendering ----------------------------------------------------------------


def stylesheet_tag(name: str) -> str:
    """<link> to a page's own stylesheet, after app.css."""
    return f'\n    <link rel="stylesheet" href="/assets/{name}?v={ASSET_VERSION}">'


def app_head(lang: str, description: str | None = None, stylesheets: tuple[str, ...] = (),
             title: str | None = None) -> Markup:
    """<head> of a page that is about one visitor (a document, an account): not indexed.

    `description` adds a meta description, for the one such page a crawler
    reaches through a link (the demo): Bing reports any crawled page without one.
    `stylesheets` links the page's own ones (results.css); `title` replaces the site's.
    """
    t = translator(lang)
    description_tag = (
        f'    <meta name="description" content="{Markup.escape(description)}">\n'
        if description
        else ""
    )
    return Markup(
        '    <meta charset="UTF-8">\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"    <title>{Markup.escape(title or t('page_title'))}</title>\n"
        f"{description_tag}"
        '    <meta name="robots" content="noindex, nofollow">\n'
        '    <meta name="theme-color" content="#07090d">\n'
        '    <link rel="icon" href="/favicon.ico" type="image/x-icon">\n'
        '    <link rel="icon" href="/favicon-48x48.png" type="image/png" sizes="48x48">\n'
        '    <link rel="apple-touch-icon" href="/apple-touch-icon.png">\n'
        f"{STYLE_TAGS}{''.join(map(stylesheet_tag, stylesheets))}\n"
    )


def render_page(template: str, lang: str, *, status: int = 200, head: Markup | None = None,
                analytics: bool = True, **context) -> HTMLResponse:
    """Render a template with what every page needs (language, header, footer).

    `analytics=False` for a page whose address is a secret: the script sends the address.
    """
    html = _templates.get_template(template).render(
        lang=lang,
        other_lang="en" if lang == "fr" else "fr",
        t=translator(lang),
        head=head if head is not None else app_head(lang),
        asset_version=ASSET_VERSION,
        chrome_head=chrome.HEAD_TAGS if analytics else chrome.HEAD_TAGS_NO_ANALYTICS,
        theme_script=chrome.THEME_SCRIPT,
        site_header=partial(chrome.header_html, account=sign_in_enabled()),
        site_footer=chrome.footer_html,
        **context,
    )
    response = HTMLResponse(html, status_code=status)
    # Without ?lang= the language comes from Accept-Language: a cache must not
    # hand one visitor's language to the next.
    response.headers.add_vary_header("Accept-Language")
    return response


def error_page(lang: str, title_key: str, message: str, status: int) -> HTMLResponse:
    """The "Oops..." card, as a whole page."""
    t = translator(lang)
    body = errors.error_card_html(t(title_key), message, lang)
    return render_page("message.html", lang, status=status, body=Markup(body))


def _too_complex(lang: str) -> tuple[str, str, int]:
    """The error card of a document stopped over its time or memory limit."""
    return "too_complex_title", translator(lang)("too_complex_message"), 422


def not_found_page(request: Request) -> HTMLResponse:
    """An address that does not exist: the usual card and an honest 404."""
    lang = resolve_lang(request)
    return error_page(lang, "not_found_title", translator(lang)("not_found_message"), 404)
