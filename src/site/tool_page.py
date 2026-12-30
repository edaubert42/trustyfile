"""Render a checker tool page."""

from __future__ import annotations

import html
import json

from src.site.assets import CHECKSUM_JS, TOOL_GLUE_JS
from src.site.content import CHROME, SITE, Tool
from src.site.guides import GUIDES
from src.site.page import (
    faq_html,
    faq_ld,
    footer,
    guide_cards,
    head,
    key_points_html,
    nav,
    sections_html,
    tool_cards,
    updated_line,
)
from src.site.tools import TOOLS


def render_tool(lang: str, tool: Tool) -> str:
    """Render one checker page: guide chrome around a client-side form.

    The validator runs in the visitor's browser (CHECKSUM_JS, inlined), so the
    page is fully static and the number typed never reaches a server — which
    is also what the page says, so keep that true.
    """
    chrome = CHROME[lang]
    other_lang = "en" if lang == "fr" else "fr"
    esc = html.escape
    canonical = f"{SITE}{chrome['tools_path']}/{tool.slug}"

    alternates = {lang: canonical}
    if tool.counterpart:
        other_canonical = f"{SITE}{CHROME[other_lang]['tools_path']}/{tool.counterpart}"
        alternates[other_lang] = other_canonical
        alternates["x-default"] = canonical if lang == "fr" else other_canonical
        other_url = f"{CHROME[other_lang]['tools_path']}/{tool.counterpart}"
    else:
        other_url = CHROME[other_lang]["index_path"]

    app_ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": tool.title,
        "url": canonical,
        "description": tool.description,
        "applicationCategory": "UtilityApplication",
        "operatingSystem": "Any",
        "browserRequirements": "Requires JavaScript",
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
        "inLanguage": lang,
        "dateModified": tool.modified,
        "publisher": {
            "@type": "Organization",
            "@id": f"{SITE}/#organization",
            "name": "trustyfile",
            "url": SITE,
        },
    }
    breadcrumb_ld = {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {"@type": "ListItem", "position": 1, "name": "trustyfile", "item": chrome["app_url"]},
            {"@type": "ListItem", "position": 2, "name": chrome["tools_heading"],
             "item": f"{SITE}{chrome['index_path']}#outils"},
            {"@type": "ListItem", "position": 3, "name": tool.title},
        ],
    }

    # Messages for the page script. "</" must not appear inside a <script>
    # block, even a JSON one; json.dumps does not escape it, so do it here.
    i18n = dict(chrome["tool_i18n"], kind=tool.kind)
    i18n_json = json.dumps(i18n, ensure_ascii=False).replace("</", "<\\/")

    parts = [
        head(
            lang=lang,
            title=tool.title,
            description=tool.description,
            canonical=canonical,
            alternates=alternates,
            json_ld=[app_ld, breadcrumb_ld] + ([faq_ld(tool.faq)] if tool.faq else []),
            og_type="website",
        ),
        nav(lang, other_url),
        f"    <h1>{esc(tool.heading)}</h1>",
        f"    {updated_line(lang, tool.modified)}",
        f'    <p class="intro">{tool.intro}</p>',
        '    <form class="tool" id="tf-form" autocomplete="off">',
        # An MRZ is two or three lines (textarea); PDF metadata takes a local
        # file input; every other checker takes a single-line text input.
        (
            f'        <textarea id="tf-input" rows="3" spellcheck="false" placeholder="{esc(tool.placeholder)}" aria-label="{esc(tool.heading)}"></textarea>'
            if tool.kind == "mrz"
            else (
                f'        <input id="tf-input" type="file" accept=".pdf,application/pdf" aria-label="{esc(tool.heading)}">'
                if tool.kind == "pdfmeta"
                else f'        <input id="tf-input" type="text" spellcheck="false" placeholder="{esc(tool.placeholder)}" aria-label="{esc(tool.heading)}">'
            )
        ),
        f'        <button type="submit">{esc(chrome["tool_button"])}</button>',
        "    </form>",
        '    <div id="tf-result" class="result" role="status" aria-live="polite"></div>',
        f'    <p class="privacy">{esc(chrome.get("tool_privacy_" + tool.kind, chrome["tool_privacy"]))}</p>',
    ]
    parts.extend(key_points_html(lang, tool.key_points))
    parts.extend(sections_html(tool.sections))
    if tool.faq:
        parts.extend(faq_html(lang, tool.faq))

    siblings = [t for t in TOOLS[lang] if t.slug != tool.slug]
    if siblings:
        parts.append(f"    <h2>{chrome['related_tools']}</h2>")
        parts.extend(tool_cards(lang, siblings))

    # The guides this tool serves (the IBAN checker -> fake RIB, supplier
    # fraud). A visitor who came for one number often has the whole document
    # in front of them; and these are the tools' only links back to the guides.
    if tool.guides:
        by_slug = {guide.slug: guide for guide in GUIDES[lang]}
        parts.append(f"    <h2>{chrome['related']}</h2>")
        parts.extend(guide_cards(lang, [by_slug[slug] for slug in tool.guides]))

    parts.append(f'    <a class="cta" href="{chrome["app_url"]}">{chrome["cta"]}</a>')
    parts.append(f'    <script type="application/json" id="tf-i18n">{i18n_json}</script>')
    parts.append("    <script>")
    parts.append(CHECKSUM_JS.rstrip("\n"))
    parts.append(TOOL_GLUE_JS.rstrip("\n"))
    parts.append("    </script>")
    parts.append(footer(lang))
    return "\n".join(parts)
