"""The pages that list the others: the guides index, sitemap.xml and llms.txt."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.chrome import PRICING_MODIFIED, PRICING_PATHS
from src.site.content import AUDIENCES, CHROME, SITE, Section
from src.site.guides import GUIDES
from src.site.page import (
    faq_html,
    faq_ld,
    footer,
    guide_cards,
    head,
    nav,
    tool_cards,
)
from src.site.tools import TOOLS


def render_index(lang: str) -> str:
    """Render the guides index: the hub that links to every guide, plus the FAQ."""
    chrome = CHROME[lang]
    other_lang = "en" if lang == "fr" else "fr"
    canonical = f"{SITE}{chrome['index_path']}"
    other_canonical = f"{SITE}{CHROME[other_lang]['index_path']}"

    alternates = {
        lang: canonical,
        other_lang: other_canonical,
        "x-default": canonical if lang == "fr" else other_canonical,
    }

    collection_ld = {
        "@context": "https://schema.org",
        "@type": "CollectionPage",
        "name": chrome["index_heading"],
        "description": chrome["index_description"],
        "url": canonical,
        "inLanguage": lang,
        "hasPart": [
            {
                "@type": "Article",
                "headline": guide.title,
                "description": guide.description,
                "url": f"{SITE}{chrome['guides_path']}/{guide.slug}",
            }
            for guide in GUIDES[lang]
        ],
    }

    parts = [
        head(
            lang=lang,
            title=chrome["index_title"],
            description=chrome["index_description"],
            canonical=canonical,
            alternates=alternates,
            json_ld=[collection_ld, faq_ld(chrome["faq"])],
            og_type="website",
        ),
        nav(lang, CHROME[other_lang]["index_path"]),
        f"    <h1>{html.escape(chrome['index_heading'])}</h1>",
        f'    <p class="intro">{chrome["index_intro"]}</p>',
    ]
    # One section per audience: with ten guides a flat list makes a landlord
    # scan past supplier fraud and an accounts-payable clerk past pay slips.
    for audience in AUDIENCES:
        section = [g for g in GUIDES[lang] if g.audience == audience]
        if not section:
            continue
        parts.append(f'    <h2 id="{audience}">{html.escape(chrome["audience_headings"][audience])}</h2>')
        parts.extend(guide_cards(lang, section))
    # Free checker tools: the hub is the one place that links every tool.
    parts.append(f'    <h2 id="outils">{html.escape(chrome["tools_heading"])}</h2>')
    parts.append(f'    <p>{html.escape(chrome["tools_intro"])}</p>')
    parts.extend(tool_cards(lang, TOOLS[lang]))
    parts.extend(faq_html(lang, chrome["faq"]))
    parts.append(f"    <p>{chrome['index_outro']}</p>")
    parts.append(f'    <a class="cta" href="{chrome["app_url"]}">{chrome["cta"]}</a>')
    parts.append(footer(lang))
    return "\n".join(parts)


@dataclass
class SitemapEntry:
    """One <url> in sitemap.xml, with its hreflang alternates.

    Attributes:
        loc: the URL itself.
        fr: French equivalent, for the xhtml:link annotation.
        en: English equivalent.
        priority: relative importance within this site only. Google largely
            ignores it; kept because other engines still read it.
        lastmod: ISO date of the last substantive change to that URL. Google
            does use this one — provided it is truthful, so it comes from the
            page's own date, not from the build time.
    """

    loc: str
    fr: str
    en: str
    priority: str
    lastmod: str


def sitemap_entries() -> list[SitemapEntry]:
    """Every indexable URL: the app's landing and pricing pages, then the guides.

    hreflang annotations must be reciprocal — each URL lists both languages,
    including itself — or Google discards the whole cluster.
    """
    fr_home, en_home = SITE + "/", SITE + "/en"
    # The landing pages and the hubs list every guide and tool, so they last
    # changed when the newest of those did.
    newest = latest_content_date()
    entries = [
        SitemapEntry(fr_home, fr_home, en_home, "1.0", newest),
        SitemapEntry(en_home, fr_home, en_home, "0.9", newest),
    ]
    fr_pricing, en_pricing = (SITE + PRICING_PATHS[code] for code in ("fr", "en"))
    entries += [
        SitemapEntry(fr_pricing, fr_pricing, en_pricing, "0.6", PRICING_MODIFIED),
        SitemapEntry(en_pricing, fr_pricing, en_pricing, "0.6", PRICING_MODIFIED),
    ]
    for lang in ("fr", "en"):
        other = "en" if lang == "fr" else "fr"
        index = f"{SITE}{CHROME[lang]['index_path']}"
        entries.append(
            SitemapEntry(
                index,
                f"{SITE}{CHROME['fr']['index_path']}",
                f"{SITE}{CHROME['en']['index_path']}",
                "0.8",
                newest,
            )
        )
        for guide in GUIDES[lang]:
            loc = f"{SITE}{CHROME[lang]['guides_path']}/{guide.slug}"
            if guide.counterpart:
                other_loc = f"{SITE}{CHROME[other]['guides_path']}/{guide.counterpart}"
                fr_url, en_url = (loc, other_loc) if lang == "fr" else (other_loc, loc)
            else:
                # No translation yet: the page is its own only alternate.
                fr_url = en_url = loc
            entries.append(SitemapEntry(loc, fr_url, en_url, "0.7", guide.modified))
        for tool in TOOLS[lang]:
            loc = f"{SITE}{CHROME[lang]['tools_path']}/{tool.slug}"
            other_loc = f"{SITE}{CHROME[other]['tools_path']}/{tool.counterpart}"
            fr_url, en_url = (loc, other_loc) if lang == "fr" else (other_loc, loc)
            entries.append(SitemapEntry(loc, fr_url, en_url, "0.7", tool.modified))
    return entries


def latest_content_date() -> str:
    """The most recent `modified` date across every guide and tool.

    ISO dates sort as strings, so max() is enough.
    """
    dates = [g.modified for guides in GUIDES.values() for g in guides]
    dates += [t.modified for tools in TOOLS.values() for t in tools]
    return max(dates)


def render_sitemap() -> str:
    """Render sitemap.xml.

    Generated rather than hand-edited: a guide added to GUIDES but forgotten in
    the sitemap is invisible to search engines, and that mistake is silent.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!-- Generated by scripts/build_guides.py - do not edit by hand. -->',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"',
        '        xmlns:xhtml="http://www.w3.org/1999/xhtml">',
    ]
    for entry in sitemap_entries():
        lines += [
            "  <url>",
            f"    <loc>{entry.loc}</loc>",
            f'    <xhtml:link rel="alternate" hreflang="fr" href="{entry.fr}" />',
            f'    <xhtml:link rel="alternate" hreflang="en" href="{entry.en}" />',
            f'    <xhtml:link rel="alternate" hreflang="x-default" href="{entry.fr}" />',
            f"    <lastmod>{entry.lastmod}</lastmod>",
            "    <changefreq>monthly</changefreq>",
            f"    <priority>{entry.priority}</priority>",
            "  </url>",
        ]
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def _html_to_markdown(fragment: str) -> str:
    """Turn an inline HTML fragment from a guide or tool into clean Markdown."""
    def _link(match: re.Match[str]) -> str:
        href, label = match.group(1), re.sub(r"<[^>]+>", "", match.group(2))
        url = f"{SITE}{href}" if href.startswith("/") else href
        return f"[{html.unescape(label)}]({url})"

    text = re.sub(r'<a\s+[^>]*href="([^"]+)"[^>]*>(.*?)</a>', _link, fragment, flags=re.S)
    text = re.sub(r"</?(?:strong|b)>", "**", text)
    text = re.sub(r"</?(?:em|i)>", "*", text)
    text = re.sub(r"</?code>", "`", text)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def _section_markdown(section: Section) -> list[str]:
    """Render one Section dataclass to Markdown lines for llms-full.txt."""
    lines = [f"#### {section.heading}", ""]
    for paragraph in section.paragraphs:
        lines.append(_html_to_markdown(paragraph))
        lines.append("")
    if section.table:
        headers, rows = section.table
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            cells = [_html_to_markdown(cell).replace("|", "\\|") for cell in row]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    if section.bullets:
        for bullet in section.bullets:
            lines.append(f"- {_html_to_markdown(bullet)}")
        lines.append("")
    return lines


def render_llms_txt() -> str:
    """Render /llms.txt: a Markdown map of the site for AI answer engines.

    The llms.txt convention (llmstxt.org) is a plain Markdown file at the site
    root: an h1, a one-line summary in a blockquote, then h2 sections of
    "- [title](url): description" links. Each bullet stays in one language so
    language-specific retrieval does not score mixed-language passages poorly.
    """
    lines = [
        "# trustyfile",
        "",
        "> Free online PDF document fraud detector: upload a PDF (invoice, pay slip, "
        "bank statement, RIB/IBAN, French tax notice, proof of address, ID) and get a "
        "trust score from 0 to 100 built from 18 technical evidence modules (metadata, "
        "incremental revisions, producer fingerprints, fonts, covered/invisible text, "
        "arithmetic, company identifiers, offline PAdES signatures and French 2D-Doc barcodes).",
        "",
        "Decision-support tool, not a certification authority: a high score means few "
        "signs of tampering, not proof of authenticity; a flattened scan with no usable "
        "signal is marked unverifiable rather than scored well by default. Uploaded "
        "documents are not retained.",
        "",
        "## Application & Pricing",
        "",
        f"- [trustyfile (français)]({SITE}/): analyse gratuite d'un PDF, "
        f"{FREE_PER_DAY} par jour sans inscription, {ACCOUNT_PER_DAY} avec un compte gratuit, résultat en quelques secondes.",
        f"- [trustyfile (English)]({SITE}/en): free PDF analysis, "
        f"{FREE_PER_DAY} a day with no sign-up, {ACCOUNT_PER_DAY} with a free account, results in seconds.",
        f"- [Tarifs trustyfile]({SITE}{PRICING_PATHS['fr']}): offre gratuite ({FREE_PER_DAY} à {ACCOUNT_PER_DAY} PDF/jour), packs et abonnements API.",
        f"- [trustyfile pricing]({SITE}{PRICING_PATHS['en']}): free daily plan ({FREE_PER_DAY} to {ACCOUNT_PER_DAY} PDFs/day), packs and API plans.",
        "",
        "## API & MCP Server",
        "",
        f"- [API documentation (English)]({SITE}/api/docs): `POST /api/v1/analyze` takes one PDF and returns the JSON analysis report (`schema_version` 1); {FREE_PER_DAY} PDF/day without a key, {ACCOUNT_PER_DAY}/day with a free account key.",
        f"- [MCP server for Claude, ChatGPT & coding agents]({SITE}/api/docs): local Node MCP server (`/trustyfile.mcpb` and `/trustyfile-mcp.mjs`) to check local PDFs directly inside assistant conversations.",
        "",
    ]
    headings = {
        "fr": ("Guides (français)", "Outils gratuits (français)"),
        "en": ("Guides (English)", "Free tools (English)"),
    }
    for lang in ("fr", "en"):
        chrome = CHROME[lang]
        guides_heading, tools_heading = headings[lang]
        lines.append(f"## {guides_heading}")
        lines.append("")
        lines.append(f"- [{chrome['index_heading']}]({SITE}{chrome['index_path']})")
        for guide in GUIDES[lang]:
            url = f"{SITE}{chrome['guides_path']}/{guide.slug}"
            lines.append(f"- [{guide.title}]({url}): {guide.description}")
        lines.append("")
        lines.append(f"## {tools_heading}")
        lines.append("")
        for tool in TOOLS[lang]:
            url = f"{SITE}{chrome['tools_path']}/{tool.slug}"
            lines.append(f"- [{tool.title}]({url}): {tool.description}")
        lines.append("")
    lines.append("## Optional")
    lines.append("")
    lines.append(f"- [Full site reference in Markdown (llms-full.txt)]({SITE}/llms-full.txt)")
    lines.append(f"- [Sitemap]({SITE}/sitemap.xml)")
    lines.append("- [Contact](mailto:contact@trustyfile.com)")
    return "\n".join(lines) + "\n"


def render_llms_full_txt() -> str:
    """Render /llms-full.txt: complete Markdown text of every guide and tool (FR + EN)."""
    lines = [
        "# trustyfile — Full Reference (FR & EN)",
        "",
        "> Complete Markdown reference of trustyfile's document verification guides, "
        "browser-side checksum tools, detection methodology and FAQs.",
        "",
        f"Index map: {SITE}/llms.txt",
        f"Application (FR): {SITE}/",
        f"Application (EN): {SITE}/en",
        f"API & MCP documentation: {SITE}/api/docs",
        "",
    ]
    lang_titles = {
        "fr": ("Guides complets (français)", "Outils gratuits (français)", "En bref", "Questions fréquentes"),
        "en": ("Complete Guides (English)", "Free Tools (English)", "In short", "Frequently asked questions"),
    }
    for lang in ("fr", "en"):
        chrome = CHROME[lang]
        guides_title, tools_title, brief_title, faq_title = lang_titles[lang]
        lines += [f"## {guides_title}", ""]
        for guide in GUIDES[lang]:
            url = f"{SITE}{chrome['guides_path']}/{guide.slug}"
            lines += [
                f"### {guide.heading}",
                "",
                f"URL: {url}",
                f"Updated: {guide.modified}",
                "",
                _html_to_markdown(guide.intro),
                "",
            ]
            if guide.key_points:
                lines += [f"#### {brief_title}", ""]
                for point in guide.key_points:
                    lines.append(f"- {point}")
                lines.append("")
            for section in guide.sections:
                lines.extend(_section_markdown(section))
            if guide.faq:
                lines += [f"#### {faq_title}", ""]
                for q, a in guide.faq:
                    lines += [f"- **{q}** {a}"]
                lines.append("")
        lines += [f"## {tools_title}", ""]
        for tool in TOOLS[lang]:
            url = f"{SITE}{chrome['tools_path']}/{tool.slug}"
            lines += [
                f"### {tool.heading} ({tool.title})",
                "",
                f"URL: {url}",
                f"Updated: {tool.modified}",
                "",
                _html_to_markdown(tool.intro),
                "",
            ]
            if tool.key_points:
                lines += [f"#### {brief_title}", ""]
                for point in tool.key_points:
                    lines.append(f"- {point}")
                lines.append("")
            for section in tool.sections:
                lines.extend(_section_markdown(section))
            if tool.faq:
                lines += [f"#### {faq_title}", ""]
                for q, a in tool.faq:
                    lines += [f"- **{q}** {a}"]
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"
