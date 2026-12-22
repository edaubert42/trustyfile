"""Render a guide page."""

from __future__ import annotations

import html

from src.site.content import CHROME, SITE, Guide
from src.site.guides import GUIDES
from src.site.page import (
    faq_html,
    faq_ld,
    footer,
    head,
    nav,
    sections_html,
    slugify_heading,
    tool_cards,
    updated_line,
)
from src.site.tools import TOOLS


def _key_points_html(lang: str, points: list[str]) -> list[str]:
    """The "In short" box shown right under a guide's intro.

    Answer engines (ChatGPT, Claude, Gemini) cut a page into passages and
    quote the ones that answer the question on their own. A short list of
    self-contained sentences near the top is the easiest thing to quote.

    The points are plain text and are escaped: a "<" in "amount < 1000" must
    show as a character, not open a tag. The intro, by contrast, holds links
    and is inserted as HTML.

    Args:
        lang: "fr" or "en", picks the box title.
        points: the guide's key_points; may be empty.

    Returns:
        HTML lines to append to the page, or [] when there are no points
        (the guide then renders exactly as before).

    Example:
        _key_points_html("en", ["Check the Producer field."]) ->
        ['    <aside class="key-points">', '        <p>In short</p>',
         '        <ul>', '            <li>Check the Producer field.</li>',
         '        </ul>', '    </aside>']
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


def render_guide(lang: str, guide: Guide) -> str:
    """Render one guide page to a complete HTML document."""
    chrome = CHROME[lang]
    other_lang = "en" if lang == "fr" else "fr"
    canonical = f"{SITE}{chrome['guides_path']}/{guide.slug}"

    # hreflang set. A guide without a translation still declares itself, which
    # is required: hreflang annotations must be reciprocal and self-referential.
    alternates = {lang: canonical}
    if guide.counterpart:
        other_canonical = (
            f"{SITE}{CHROME[other_lang]['guides_path']}/{guide.counterpart}"
        )
        alternates[other_lang] = other_canonical
        # French is the site's default language, hence x-default.
        alternates["x-default"] = canonical if lang == "fr" else other_canonical
        other_url = f"{CHROME[other_lang]['guides_path']}/{guide.counterpart}"
    else:
        other_url = CHROME[other_lang]["index_path"]

    article_ld = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": guide.title,
        "description": guide.description,
        "inLanguage": lang,
        "datePublished": guide.published,
        "dateModified": guide.modified,
        "mainEntityOfPage": {"@type": "WebPage", "@id": canonical},
        "image": f"{SITE}/og-image.png",
        # "@id" points at the Organization node the landing page declares
        # (landing_head_args): search and answer engines then read every guide
        # as written by that one entity, not by a string that happens to match.
        "author": {
            "@type": "Organization",
            "@id": f"{SITE}/#organization",
            "name": "trustyfile",
            "url": SITE,
        },
        "publisher": {
            "@type": "Organization",
            "@id": f"{SITE}/#organization",
            "name": "trustyfile",
            "url": SITE,
            "logo": {
                "@type": "ImageObject",
                "url": f"{SITE}/favicon-192x192.png",
            },
        },
    }
    breadcrumb_ld = {
        "@context": "https://schema.org",
        "@type": "BreadcrumbList",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": 1,
                "name": "trustyfile",
                "item": chrome["app_url"],
            },
            {
                "@type": "ListItem",
                "position": 2,
                "name": chrome["nav_guides"],
                "item": f"{SITE}{chrome['index_path']}",
            },
            {"@type": "ListItem", "position": 3, "name": guide.title},
        ],
    }

    parts = [
        head(
            lang=lang,
            title=guide.title,
            description=guide.description,
            canonical=canonical,
            alternates=alternates,
            json_ld=[article_ld, breadcrumb_ld]
            + ([faq_ld(guide.faq)] if guide.faq else []),
        ),
        nav(lang, other_url),
        f"    <h1>{html.escape(guide.heading)}</h1>",
        f"    {updated_line(lang, guide.modified)}",
        f'    <p class="intro">{guide.intro}</p>',
    ]
    parts.extend(_key_points_html(lang, guide.key_points))

    # Table of contents. Only worth rendering when there are enough sections
    # for a reader to actually want to skip around.
    if len(guide.sections) >= 4:
        parts.append(f"    <h2>{chrome['toc']}</h2>")
        parts.append('    <ol class="toc">')
        for section in guide.sections:
            anchor = slugify_heading(section.heading)
            parts.append(
                f'        <li><a href="#{anchor}">{html.escape(section.heading)}</a></li>'
            )
        parts.append("    </ol>")

    parts.extend(sections_html(guide.sections))

    # The guide's own FAQ, phrased the way people ask an assistant ("Does a
    # valid IBAN prove...?"). Same component and look as the hub's FAQ.
    if guide.faq:
        parts.extend(faq_html(lang, guide.faq))

    # Checker tools the reader is likely to want next (the fake-RIB guide
    # offers the IBAN checker, the invoice guide the SIRET one). A guide is the
    # page a searcher lands on; the tool is what they came to do. Also the
    # only inbound links the tools get besides the hub and the landing.
    if guide.tools:
        by_slug = {tool.slug: tool for tool in TOOLS[lang]}
        parts.append(f"    <h2>{html.escape(chrome['tools_heading'])}</h2>")
        parts.extend(tool_cards(lang, [by_slug[slug] for slug in guide.tools]))

    # Related guides: every sibling in the same language. Internal links are
    # the main way crawlers discover pages and how link signal flows between
    # them; the sitemap alone is a much weaker channel. h3 (not h2) so the
    # cards do not pollute the article's own outline.
    siblings = [g for g in GUIDES[lang] if g.slug != guide.slug]
    if siblings:
        parts.append(f"    <h2>{chrome['related']}</h2>")
        for other in siblings:
            url = f"{chrome['guides_path']}/{other.slug}"
            parts.append(f'    <a class="card" href="{url}">')
            parts.append(f"        <h3>{html.escape(other.title)}</h3>")
            parts.append(f"        <p>{html.escape(other.description)}</p>")
            parts.append("    </a>")

    parts.append(f'    <a class="cta" href="{chrome["app_url"]}">{chrome["cta"]}</a>')
    parts.append(footer(lang))
    return "\n".join(parts)
