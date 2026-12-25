"""The pages that list the others: the guides index, sitemap.xml and llms.txt."""

from __future__ import annotations

import html
from dataclasses import dataclass

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.chrome import PRICING_MODIFIED, PRICING_PATHS
from src.site.content import AUDIENCES, CHROME, SITE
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


def render_llms_txt() -> str:
    """Render /llms.txt: a Markdown map of the site for AI answer engines.

    The llms.txt convention (llmstxt.org) is a plain Markdown file at the site
    root: an h1, a one-line summary in a blockquote, then h2 sections of
    "- [title](url): description" links. Assistants that browse (ChatGPT,
    Perplexity, Claude — all already in the Caddyfile's crawler list) read it
    to find the pages worth citing, and citations are a growing referral
    source. Everything listed is a public page served identically to every
    visitor, so this adds no content the site does not already show.
    """
    lines = [
        "# trustyfile",
        "",
        "> Vérificateur de documents PDF gratuit : déposez un PDF et obtenez un "
        "score de confiance fondé sur des indices techniques (métadonnées, "
        "révisions, polices, texte masqué, 2D-Doc, identifiants d'entreprise). "
        "Free online PDF document fraud detector: upload a PDF and get a trust "
        "score built from technical evidence.",
        "",
        "trustyfile est un outil d'aide à la décision, pas une autorité de "
        "certification : un score élevé signale peu de traces de manipulation, "
        "il ne prouve pas l'authenticité. Les documents ne sont pas conservés. "
        "Decision support, not certification: a high score means few signs of "
        "tampering, not proof of authenticity. Documents are not retained.",
        "",
        "## Application",
        "",
        f"- [trustyfile (français)]({SITE}/): analyse gratuite d'un PDF, "
        f"{FREE_PER_DAY} par jour sans inscription, {ACCOUNT_PER_DAY} avec un compte gratuit, résultat en quelques secondes.",
        f"- [trustyfile (English)]({SITE}/en): free PDF analysis, "
        f"{FREE_PER_DAY} a day with no sign-up, {ACCOUNT_PER_DAY} with a free account, results in seconds.",
        "",
        "## API",
        "",
        f"- [Documentation de l'API / API docs]({SITE}/api/docs): "
        "POST /api/v1/analyze — un PDF en entrée, le rapport d'analyse JSON en "
        "sortie (le même que le téléchargement de la page de résultats) ; "
        f"{FREE_PER_DAY} PDF par jour sans clé, {ACCOUNT_PER_DAY} avec celle d'un compte gratuit. "
        "One PDF in, the JSON analysis report out — same schema as the "
        f"results-page download; {FREE_PER_DAY} PDF a day without a key, {ACCOUNT_PER_DAY} with the key of a free account.",
        f"- [Serveur MCP / MCP server]({SITE}/api/docs): analyser un PDF de son "
        "ordinateur depuis Claude Desktop, Claude Code ou un autre client MCP, "
        f"sans clé pour {FREE_PER_DAY} PDF par jour. Analyse a PDF saved on your computer from Claude "
        f"Desktop, Claude Code or another MCP client, without a key for {FREE_PER_DAY} PDF a day.",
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
    lines.append(f"- [Sitemap]({SITE}/sitemap.xml)")
    lines.append("- [Contact](mailto:contact@trustyfile.com)")
    return "\n".join(lines) + "\n"
