"""What every generated page shares: head, header, footer and HTML fragments."""

from __future__ import annotations

import html
import json
from datetime import date

from src.site.assets import STYLESHEET
from src.site.chrome import HEAD_TAGS, THEME_SCRIPT, footer_html, header_html
from src.site.content import CHROME, SITE, Guide, Section, Tool


_MONTHS = {
    "fr": [
        "janvier", "février", "mars", "avril", "mai", "juin", "juillet",
        "août", "septembre", "octobre", "novembre", "décembre",
    ],
    "en": [
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December",
    ],
}


def format_date(lang: str, iso_date: str) -> str:
    """Spell out an ISO date the way a reader of that language expects.

    French writes the day first with no leading zero, and "1er" for the
    first; English here follows the same day-month-year order, which is what
    the previous hand-written labels used.

    Example:
        >>> format_date("fr", "2026-09-01")
        '1er septembre 2026'
        >>> format_date("en", "2026-08-13")
        '13 August 2026'
    """
    year, month, day = (int(part) for part in iso_date.split("-"))
    day_text = "1er" if lang == "fr" and day == 1 else str(day)
    return f"{day_text} {_MONTHS[lang][month - 1]} {year}"


_SHORT_MONTHS = {
    "fr": ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."],
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "June", "July", "Aug", "Sept", "Oct", "Nov", "Dec"],
}


def short_date(lang: str, day: date) -> str:
    """Day and month only, for a list of recent things.

    Example:
        >>> short_date("fr", date(2026, 12, 28)), short_date("en", date(2026, 9, 1))
        ('28 déc.', '1 Sept')
    """
    return f'{"1er" if lang == "fr" and day.day == 1 else day.day} {_SHORT_MONTHS[lang][day.month - 1]}'


def updated_line(lang: str, iso_date: str) -> str:
    """The visible "updated on" line, with a machine-readable <time>.

    Example:
        >>> updated_line("fr", "2026-08-13")
        '<p class="updated"><time datetime="2026-08-13">Mis à jour le 13 août 2026</time></p>'
    """
    label = CHROME[lang]["updated"].format(date=format_date(lang, iso_date))
    return f'<p class="updated"><time datetime="{iso_date}">{label}</time></p>'


def guide_cards(lang: str, guides: list["Guide"]) -> list[str]:
    """Link cards for guides — shared by the hub and the tool pages."""
    chrome = CHROME[lang]
    parts: list[str] = []
    for guide in guides:
        parts.append(f'    <a class="card" href="{chrome["guides_path"]}/{guide.slug}">')
        parts.append(f"        <h3>{html.escape(guide.title)}</h3>")
        parts.append(f"        <p>{html.escape(guide.description)}</p>")
        parts.append(f'        <p class="more">{chrome["read_more"]} &rarr;</p>')
        parts.append("    </a>")
    return parts


def tool_cards(lang: str, tools: list["Tool"]) -> list[str]:
    """Link cards for checker tools — shared by the hub, the guides and the tools."""
    chrome = CHROME[lang]
    parts: list[str] = []
    for tool in tools:
        parts.append(f'    <a class="card" href="{chrome["tools_path"]}/{tool.slug}">')
        parts.append(f"        <h3>{html.escape(tool.title)}</h3>")
        parts.append(f"        <p>{html.escape(tool.description)}</p>")
        parts.append(f'        <p class="more">{chrome["open_tool"]} &rarr;</p>')
        parts.append("    </a>")
    return parts


def slugify_heading(heading: str) -> str:
    """Turn a section heading into a stable #anchor.

    Anchors let the table of contents link into the page, and let Google show
    "jump to" links in the results. Accents and punctuation are dropped rather
    than percent-encoded, which keeps the URLs readable.

    Example:
        >>> slugify_heading("1. Regarder qui a produit le fichier")
        'regarder-qui-a-produit-le-fichier'
    """
    import unicodedata

    # NFKD splits "é" into "e" + combining accent; the ASCII encode then drops
    # the accent rather than the whole letter.
    normalised = unicodedata.normalize("NFKD", heading)
    ascii_only = normalised.encode("ascii", "ignore").decode("ascii").lower()
    kept = [c if c.isalnum() else "-" for c in ascii_only]
    slug = "".join(kept)
    # Collapse runs of separators left by punctuation ("2d-doc :" -> "2d-doc-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def head_inner(
    *,
    lang: str,
    title: str,
    description: str,
    canonical: str,
    alternates: dict[str, str],
    json_ld: list[dict],
    og_type: str = "article",
    extra_head: str = "",
    og_description: str | None = None,
    twitter_description: str | None = None,
    style: str | None = None,
) -> str:
    """Build what goes between <head> and </head> on every page of the site.

    Args:
        lang: "fr" or "en".
        title: <title> text, already plain (escaped here).
        description: meta description text; also the Open Graph and Twitter
            description unless the two overrides below are given.
        og_description: shorter copy for link previews (Facebook, LinkedIn,
            Slack...), which truncate harder than a results page.
        twitter_description: same for Twitter/X cards.
        canonical: absolute URL of this page.
        alternates: {hreflang: absolute URL}, including x-default.
        json_ld: structured-data objects, one <script> each.
        og_type: Open Graph type — "article" for guides, "website" for the
            landing pages.
        extra_head: extra lines inserted before </head> (already escaped).
        style: the stylesheet block. Default: the guides' stylesheet,
            inlined. The web app passes a <link> to its own instead.
    """
    if style is None:
        style = f"    <style>\n{STYLESHEET}    </style>"
    chrome = CHROME[lang]
    esc = html.escape
    alt_links = "\n".join(
        f'    <link rel="alternate" hreflang="{code}" href="{url}">'
        for code, url in alternates.items()
    )
    ld_blocks = "\n".join(
        '    <script type="application/ld+json">\n'
        + json.dumps(block, ensure_ascii=False, indent=8)
        + "\n    </script>"
        for block in json_ld
    )
    return f"""    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{esc(title)}</title>
    <meta name="description" content="{esc(description)}">
    <meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1">
    <meta name="theme-color" content="#1a1a2e">
    <link rel="icon" href="/favicon.ico" type="image/x-icon">
    <link rel="icon" href="/favicon-48x48.png" type="image/png" sizes="48x48">
    <link rel="apple-touch-icon" href="/apple-touch-icon.png">
    <link rel="canonical" href="{canonical}">
{alt_links}
    <meta property="og:type" content="{og_type}">
    <meta property="og:title" content="{esc(title)}">
    <meta property="og:description" content="{esc(og_description or description)}">
    <meta property="og:url" content="{canonical}">
    <meta property="og:image" content="{SITE}/og-image.png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:site_name" content="trustyfile">
    <meta property="og:locale" content="{chrome['locale']}">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="{esc(title)}">
    <meta name="twitter:description" content="{esc(twitter_description or description)}">
    <meta name="twitter:image" content="{SITE}/og-image.png">
{style}
{ld_blocks}
{extra_head}"""


def head(*, lang: str, body_attrs: str = "", **kwargs) -> str:
    """A generated page from <!DOCTYPE> to <body> (see head_inner for the arguments)."""
    return (
        f'<!DOCTYPE html>\n<html lang="{lang}" data-theme="dark">\n<head>\n'
        f"{THEME_SCRIPT}\n{HEAD_TAGS}\n{head_inner(lang=lang, **kwargs)}</head>\n<body{body_attrs}>"
    )


def nav(lang: str, other_url: str) -> str:
    """The site's header (logo, menu, theme, FR · EN), then the page column opens."""
    other = "en" if lang == "fr" else "fr"
    return header_html(lang, lang_urls={lang: "", other: other_url}, account=True) + '    <main class="guide">\n'


def footer(lang: str) -> str:
    """Closes the page column, then the site's footer."""
    return "    </main>\n" + footer_html(lang) + "</body>\n</html>\n"


def key_points_html(lang: str, points: list[str]) -> list[str]:
    """The "In short" box shown near the top of a guide or tool page.

    Answer engines cut a page into passages and quote the ones that answer the
    question on their own. Plain text, escaped here so `<` never opens a tag.
    """
    if not points:
        return []
    lines = [
        '    <aside class="key-points">',
        f"        <p>{html.escape(CHROME[lang]['key_points'])}</p>",
        "        <ul>",
    ]
    for point in points:
        lines.append(f"            <li>{html.escape(point)}</li>")
    lines += ["        </ul>", "    </aside>"]
    return lines


def sections_html(sections: list[Section]) -> list[str]:
    """Each section as an anchored <h2>, its paragraphs, optional table and bullets."""
    parts = []
    for section in sections:
        anchor = slugify_heading(section.heading)
        parts.append(f'    <h2 id="{anchor}">{html.escape(section.heading)}</h2>')
        for paragraph in section.paragraphs:
            parts.append(f"    <p>{paragraph}</p>")
        if section.table:
            headers, rows = section.table
            parts.append('    <div class="table-wrap"><table>')
            head_cells = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
            parts.append(f"        <thead><tr>{head_cells}</tr></thead>")
            parts.append("        <tbody>")
            for row in rows:
                row_cells = "".join(f"<td>{cell}</td>" for cell in row)
                parts.append(f"            <tr>{row_cells}</tr>")
            parts.append("        </tbody>")
            parts.append("    </table></div>")
        if section.bullets:
            parts.append("    <ul>")
            for bullet in section.bullets:
                parts.append(f"        <li>{bullet}</li>")
            parts.append("    </ul>")
    return parts


def faq_ld(faq: list[tuple[str, str]]) -> dict:
    """FAQPage structured data for a FAQ rendered on the same page.

    Used by the guides index (CHROME[lang]["faq"]) and by each guide
    (guide.faq). Only valid because the same questions and answers are
    visible on the page to every visitor: structured data describing content
    that is not shown is a Google Search spam-policy violation in its own
    right. Both are generated from the one list passed here.

    Args:
        faq: (question, answer) pairs, plain text.

    Returns:
        A schema.org FAQPage dict, ready for json.dumps.
    """
    return {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": question,
                "acceptedAnswer": {"@type": "Answer", "text": answer},
            }
            for question, answer in faq
        ],
    }


def faq_html(lang: str, faq: list[tuple[str, str]]) -> list[str]:
    """The visible FAQ: a heading and a definition list (same look everywhere).

    Args:
        lang: picks the "Frequently asked questions" heading.
        faq: (question, answer) pairs, plain text, escaped here.
    """
    chrome = CHROME[lang]
    parts = [f"    <h2>{html.escape(chrome['faq_heading'])}</h2>", '    <dl class="faq">']
    for question, answer in faq:
        parts.append(f"        <dt>{html.escape(question)}</dt>")
        parts.append(f"        <dd>{html.escape(answer)}</dd>")
    parts.append("    </dl>")
    return parts


def landing_head_args(lang: str) -> dict:
    """Arguments of `head_inner` for the landing page: title, canonical,
    hreflang alternates, structured data. Used by the web app's landing
    page (src/web/pages/landing.py), which is served to visitors and crawlers alike."""
    chrome = CHROME[lang]
    other_lang = "en" if lang == "fr" else "fr"
    esc = html.escape

    fr_home = f"{SITE}{CHROME['fr']['landing_path']}"
    en_home = f"{SITE}{CHROME['en']['landing_path']}"
    canonical = fr_home if lang == "fr" else en_home
    alternates = {"fr": fr_home, "en": en_home, "x-default": fr_home}
    id_suffix = "" if lang == "fr" else f"-{lang}"

    graph_ld = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "Organization",
                "@id": f"{SITE}/#organization",
                "name": "trustyfile",
                "url": SITE,
                "logo": f"{SITE}/logo-512.png",
                "email": "contact@trustyfile.com",
                "description": chrome["landing_webapp_description"],
                # schema.org's slot for "how this organisation works": the
                # method page, so an engine describing trustyfile can cite it.
                "publishingPrinciples": (
                    f"{SITE}{chrome['guides_path']}/{chrome['method_slug']}"
                ),
            },
            {
                "@type": "WebSite",
                "@id": f"{SITE}/#website{id_suffix}",
                "name": "trustyfile",
                "url": canonical,
                "inLanguage": lang,
                "publisher": {"@id": f"{SITE}/#organization"},
            },
            {
                "@type": "WebApplication",
                "@id": f"{SITE}/#webapp{id_suffix}",
                "name": "trustyfile",
                "url": canonical,
                "description": chrome["landing_webapp_description"],
                "applicationCategory": "SecurityApplication",
                "operatingSystem": "Any",
                "inLanguage": lang,
                "featureList": chrome["landing_feature_list"],
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
                "image": f"{SITE}/og-image.png",
                "publisher": {"@id": f"{SITE}/#organization"},
            },
        ],
    }

    extra_head = "\n".join(
        [
            '    <link rel="icon" href="/favicon-192x192.png" type="image/png" sizes="192x192">',
            '    <link rel="manifest" href="/site.webmanifest">',
            f'    <meta property="og:locale:alternate" content="{CHROME[other_lang]["locale"]}">',
            f'    <meta property="og:image:alt" content="{esc(chrome["landing_og_image_alt"])}">',
            "",
        ]
    )

    return dict(
        lang=lang,
        title=chrome["landing_title"],
        description=chrome["landing_description"],
        canonical=canonical,
        alternates=alternates,
        json_ld=[graph_ld, faq_ld(chrome["landing_faq"])],
        og_type="website",
        extra_head=extra_head,
        og_description=chrome["landing_og_description"],
        twitter_description=chrome["landing_twitter_description"],
    )
