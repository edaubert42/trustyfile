"""The header and footer every page of the site shares, as HTML strings.

One source for the web app (src/web/templates/base.html), the generated
guides and tools (src/site/render.py) and the API reference
(src/web/api/): a visitor never wonders whether they left the site, and
the theme toggle and FR · EN sit in the same place everywhere. Styles:
src/web/static/chrome.css; toggle: src/web/static/chrome.js.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.i18n import translator

# The pricing page is served by the app (src/web/views/pricing.py); its
# addresses and last change live here so the header, the app and the
# sitemap agree. Bump the date when the grid or the copy changes.
PRICING_PATHS = {"fr": "/tarifs", "en": "/en/pricing"}
PRICING_MODIFIED = "2026-12-24"
# The legal notice and privacy pages (src/site/legal.py), generated into
# public/legal/ and served by Caddy; the footer links them on every page.
LEGAL_PATHS = {
    "fr": {"legal": "/mentions-legales", "privacy": "/confidentialite"},
    "en": {"legal": "/en/legal-notice", "privacy": "/en/privacy"},
}

# "My account", served by the app (src/web/account.py): the sign-in form, or the account.
ACCOUNT_PATHS = {"fr": "/compte", "en": "/en/account"}

STATIC = Path(__file__).resolve().parent.parent / "web" / "static"

# The theme the visitor chose (the toggle saves it), else the system's;
# before the first paint, so a light-theme visitor sees no dark flash.
THEME_SCRIPT = (
    '    <script>(function(){var r=document.documentElement,s=null;'
    'try{s=localStorage.getItem("tf-theme")}catch(e){}'
    'if(s!=="dark"&&s!=="light")s=matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";'
    'r.dataset.theme=s})();</script>'
)

_MOON = ('<svg class="tf-moon" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
         'stroke-width="1.8" stroke-linecap="round" aria-hidden="true">'
         '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>')
_SUN = ('<svg class="tf-sun" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>')

_PERSON = ('<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" '
           'stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="8" r="4"/>'
           '<path d="M4.5 20.5a7.5 7.5 0 0 1 15 0"/></svg>')

# Signed in, the link shows the name the app left in a cookie (src/web/account.py: show_name).
# Done by the page itself: the generated ones are files, the same for everybody. Right after
# the link, before it is painted, and on its line (start.sh takes the line out).
_NAME_SCRIPT = (
    '<script>(function(a){var m=document.cookie.match(/(?:^|; )__Host-name=([^;]+)/);if(!m)return;'
    'var n=decodeURIComponent(m[1]),i=document.createElement("i");'
    'i.className="tf-avatar";i.textContent=n[0].toUpperCase();a.replaceChild(i,a.firstChild);'
    'a.lastChild.textContent=n;a.setAttribute("aria-label",a.getAttribute("aria-label")+", "+n)'
    '})(document.currentScript.previousElementSibling)</script>'
)


def _version() -> str:
    """Short hash of chrome.css and chrome.js: a change reaches browsers at once."""
    digest = hashlib.sha256()
    for name in ("chrome.css", "chrome.js"):
        digest.update((STATIC / name).read_bytes())
    return digest.hexdigest()[:10]


def _scan_version() -> str:
    """Short hash of the upload and live 2D-Doc scanner assets."""
    digest = hashlib.sha256()
    for name in ("app.js", "scan.css", "scan.js", "scan-worker.js"):
        digest.update((STATIC / name).read_bytes())
    return digest.hexdigest()[:10]


VERSION = _version()
SCAN_VERSION = _scan_version()

# What a page's <head> needs for the shared header and footer.
HEAD_TAGS_NO_ANALYTICS = (
    '    <link rel="preload" href="/assets/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>\n'
    f'    <link rel="stylesheet" href="/assets/chrome.css?v={VERSION}">\n'
    f'    <script defer src="/assets/chrome.js?v={VERSION}"></script>\n'
)
# Analytics on every page, generated ones included (they have no other head hook).
HEAD_TAGS = (
    HEAD_TAGS_NO_ANALYTICS
    + '    <script defer src="https://cloud.umami.is/script.js" data-website-id="50120522-6e98-4433-9238-81c6ba8358c1"></script>'
)


def _guides_url(lang: str) -> str:
    return "/guides/" if lang == "fr" else "/en/guides/"


def header_html(lang: str, *, lang_urls: dict[str, str] | None = None,
                themable: bool = True, languages: bool = True, account: bool = False) -> str:
    """Logo, menu, "My account", theme toggle and FR · EN.

    Args:
        lang: "fr" or "en", the page's language.
        lang_urls: where each language's version of this page lives; None
            keeps the page and switches with ?lang= (the web app's pages).
        themable: show the theme toggle (pages that still hard-code dark
            colours leave it out).
        languages: show FR · EN (the API reference exists in English only).
        account: show "My account", or the name of who is signed in (_NAME_SCRIPT). The app
            shows it when sign-in is on (src/accounts.py: sign_in_enabled);
            the generated pages always hold it, alone on its line, and
            start.sh takes it out when sign-in is off.

    Example:
        >>> 'href="/en/guides/"' in header_html("en")
        True
    """
    t = translator(lang)
    guides = _guides_url(lang)
    toggle = (f'            <button type="button" class="tf-chip tf-theme-toggle" aria-label="{t("theme_toggle")}">\n'
              f"                {_MOON}\n                {_SUN}\n            </button>\n") if themable else ""
    account_link = (f'            <a class="tf-chip tf-account-link" href="{ACCOUNT_PATHS[lang]}" aria-label="{t("nav_account")}">'
                    f"{_PERSON}<span>{t('nav_account')}</span></a>{_NAME_SCRIPT}\n") if account else ""
    switch = ""
    if languages:
        links = []
        for code in ("fr", "en"):
            if code == lang:
                links.append(f'<span aria-current="true">{code.upper()}</span>')
            else:
                href = lang_urls[code] if lang_urls else f"?lang={code}"
                links.append(f'<a href="{href}" hreflang="{code}" lang="{code}">{code.upper()}</a>')
        switch = f'            <span class="tf-chip tf-lang">{" · ".join(links)}</span>\n'
    return f"""    <header class="tf-header">
        <a class="tf-brand" href="{'/' if lang == 'fr' else '/en'}">
            <img src="/logo-76.png" alt="" width="38" height="38"><span>trusty<span class="tf-brand-file">file</span></span>
        </a>
        <nav class="tf-nav" aria-label="{t('nav_label')}">
            <a class="tf-navlink" href="{guides}">{t('footer_guides')}</a>
            <a class="tf-navlink" href="{guides}#outils">{t('footer_tools')}</a>
            <a class="tf-navlink" href="/api/docs">API</a>
            <a class="tf-navlink" href="{PRICING_PATHS[lang]}">{t('nav_pricing')}</a>
            <span class="tf-chips">
{account_link}{toggle}{switch}            </span>
        </nav>
    </header>
"""


def footer_html(lang: str) -> str:
    """The menu again (a phone hides it in the header), contact, legal pages, the API notice."""
    t = translator(lang)
    guides = _guides_url(lang)
    legal = LEGAL_PATHS[lang]
    return f"""    <footer class="tf-footer">
        <a href="{guides}">{t('footer_guides')}</a> · <a href="{guides}#outils">{t('footer_tools')}</a> · <a href="/api/docs">API</a> · <a href="mailto:contact@trustyfile.com">contact@trustyfile.com</a> · <a href="{legal['legal']}">{t('footer_legal')}</a> · <a href="{legal['privacy']}">{t('footer_privacy')}</a><br>
        {t('disclaimer_api')}
    </footer>
"""
