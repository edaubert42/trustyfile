"""Render the legal notice and privacy pages (data: src/site/legal.py)."""

from __future__ import annotations

import html

from src.site.chrome import LEGAL_PATHS
from src.site.content import SITE
from src.site.legal import LegalPage
from src.site.page import footer, head, nav, sections_html, updated_line


def render_legal(lang: str, page: LegalPage) -> str:
    """Render the legal notice or the privacy page (src/site/legal.py)."""
    other_lang = "en" if lang == "fr" else "fr"
    canonical = SITE + LEGAL_PATHS[lang][page.key]
    other = SITE + LEGAL_PATHS[other_lang][page.key]
    alternates = {lang: canonical, other_lang: other,
                  "x-default": canonical if lang == "fr" else other}
    parts = [
        head(lang=lang, title=page.title, description=page.description,
              canonical=canonical, alternates=alternates, json_ld=[], og_type="website"),
        nav(lang, LEGAL_PATHS[other_lang][page.key]),
        f"    <h1>{html.escape(page.heading)}</h1>",
        f"    {updated_line(lang, page.modified)}",
    ]
    parts.extend(sections_html(page.sections))
    parts.append(footer(lang))
    return "\n".join(parts)
