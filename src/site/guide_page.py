"""Render a guide page."""

from __future__ import annotations

import html

from src.i18n import translator
from src.intake import MAX_BYTES
from src.site.assets import SCANNER_STYLESHEET, STYLESHEET
from src.site.chrome import SCAN_VERSION
from src.site.content import CHROME, SITE, Guide
from src.site.guides import GUIDES
from src.site.page import (
    faq_html,
    faq_ld,
    footer,
    head,
    key_points_html,
    nav,
    sections_html,
    slugify_heading,
    tool_cards,
    updated_line,
)
from src.site.tools import TOOLS

_key_points_html = key_points_html
MAX_RELATED_GUIDES = 4


def _scanner_html(lang: str) -> list[str]:
    """Embedded 2D-Doc upload dropzone and live camera scanner (<dialog id="tf-cam">).

    Reuses the landing page's app.js, scan.js and scan.css so scanning a 2D-Doc
    from the camera (POST /scan) or uploading a PDF/photo (POST /analyse) works
    identically right on the 2D-Doc guide page.
    """
    t = translator(lang)
    esc = html.escape
    return [
        f'    <form id="tf-upload" class="guide-scanner" method="post" action="/analyse" '
        f'enctype="multipart/form-data" data-max-bytes="{MAX_BYTES}">',
        f'        <input type="hidden" name="lang" value="{lang}">',
        '        <div class="guide-dz" id="tf-dropzone">',
        f'            <p class="guide-dz-text">{esc(t("drop_pdf_here"))}</p>',
        '            <div class="guide-dz-actions">',
        '                <button type="button" class="tf-dz-scan">'
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3'
        'M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M9 9h2v2H9zM13 9h2M9 13v2M13 13h2v2h-2z"/></svg>'
        f'{esc(t("scan_2d_doc"))}</button>',
        f'                <button type="button" class="guide-dz-browse">{esc(t("browse_file"))}</button>',
        '            </div>',
        '            <input id="tf-file" class="guide-dz-input" type="file" name="files" multiple '
        'accept=".pdf,.jpg,.jpeg,.png,application/pdf,image/jpeg,image/png" '
        f'aria-label="{esc(t("drop_pdf_here"))}">',
        '            <input id="tf-scan" class="guide-dz-input" type="file" name="files" '
        f'accept="image/*" capture="environment" aria-label="{esc(t("scan_2d_doc"))}">',
        '        </div>',
        f'        <noscript><button type="submit" class="guide-dz-browse guide-noscript-submit">'
        f'{esc(t("browse_file"))}</button></noscript>',
        '    </form>',
        f'    <p class="privacy">{esc(t("disclaimer_upload"))}</p>',
        f'    <dialog id="tf-cam" class="tf-cam" data-theme="dark" data-state="looking" '
        f'aria-label="{esc(t("scan_2d_doc"))}" data-aim="{esc(t("scan_aim"))}" '
        f'data-found="{esc(t("scan_found"))}" data-nothing="{esc(t("scan_nothing"))}" '
        f'data-refused="{esc(t("scan_refused"))}">',
        '        <video muted playsinline></video>',
        '        <canvas class="tf-cam-still" hidden></canvas>',
        '        <svg class="tf-cam-frame" aria-hidden="true"><path class="tf-cam-fill"/><path class="tf-cam-brackets"/></svg>',
        '        <div class="tf-cam-top">',
        '            <p class="tf-cam-status" role="status" tabindex="-1" autofocus></p>',
        f'            <p class="tf-cam-hint">{esc(t("scan_hold"))}</p>',
        '        </div>',
        f'        <button type="button" class="tf-cam-close" aria-label="{esc(t("scan_close"))}">'
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" aria-hidden="true">'
        '<path d="M6 6l12 12M18 6 6 18"/></svg></button>',
        '        <div class="tf-cam-bottom">',
        f'            <button type="button" class="tf-cam-photo">{esc(t("scan_photo"))}</button>',
        f'            <p class="tf-cam-note">{esc(t("scan_note"))}</p>',
        '        </div>',
        '    </dialog>',
        f'    <script defer src="/assets/app.js?v={SCAN_VERSION}"></script>',
        f'    <script defer src="/assets/scan.js?v={SCAN_VERSION}"></script>',
    ]


def related_guides_for(lang: str, guide: Guide) -> list[Guide]:
    """Up to 4 topically related guides: explicit `guide.related`, else a rotating slice of the same audience silo."""
    all_guides = GUIDES[lang]
    by_slug = {g.slug: g for g in all_guides}
    if guide.related:
        return [by_slug[slug] for slug in guide.related if slug != guide.slug]
    # Rotate around this guide's position inside its audience so the last guides
    # in an audience receive incoming related-guide cards too, not only the first four.
    pool = [g for g in all_guides if g.audience == guide.audience]
    try:
        pos = next(i for i, g in enumerate(pool) if g.slug == guide.slug)
        same_audience = pool[pos + 1:] + pool[:pos]
    except StopIteration:
        same_audience = [g for g in pool if g.slug != guide.slug]
    if len(same_audience) >= 3:
        return same_audience[:MAX_RELATED_GUIDES]
    chosen_slugs = {g.slug for g in same_audience}
    extras = [
        g for g in all_guides
        if g.slug != guide.slug and g.slug not in chosen_slugs and g.audience == "method"
    ]
    if len(same_audience) + len(extras) < 3:
        extras += [
            g for g in all_guides
            if g.slug != guide.slug and g.slug not in chosen_slugs and g not in extras
        ]
    return (same_audience + extras)[:MAX_RELATED_GUIDES]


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
                "url": f"{SITE}/logo-512.png",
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

    json_ld_blocks = [article_ld, breadcrumb_ld]
    extra_head = ""
    body_attrs = ""
    style = None
    if guide.scanner:
        style = f"    <style>\n{STYLESHEET}{SCANNER_STYLESHEET}    </style>"
        json_ld_blocks.append(
            {
                "@context": "https://schema.org",
                "@type": "WebApplication",
                "name": guide.title,
                "url": canonical,
                "description": guide.description,
                "applicationCategory": "UtilityApplication",
                "operatingSystem": "Any",
                "isAccessibleForFree": True,
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
                "inLanguage": lang,
                "dateModified": guide.modified,
                "publisher": {
                    "@type": "Organization",
                    "@id": f"{SITE}/#organization",
                    "name": "trustyfile",
                    "url": SITE,
                },
            }
        )
        extra_head = (
            '    <script>document.documentElement.classList.add("tf-js");</script>\n'
            f'    <link rel="stylesheet" href="/assets/scan.css?v={SCAN_VERSION}">\n'
        )
        body_attrs = f' data-analyzing="{html.escape(translator(lang)("analyzing"))}"'
    if guide.faq:
        json_ld_blocks.append(faq_ld(guide.faq))

    parts = [
        head(
            lang=lang,
            body_attrs=body_attrs,
            title=guide.title,
            description=guide.description,
            canonical=canonical,
            alternates=alternates,
            json_ld=json_ld_blocks,
            extra_head=extra_head,
            style=style,
        ),
        nav(lang, other_url),
        f"    <h1>{html.escape(guide.heading)}</h1>",
        f"    {updated_line(lang, guide.modified)}",
        f'    <p class="intro">{guide.intro}</p>',
    ]
    if guide.scanner:
        parts.extend(_scanner_html(lang))
    parts.extend(_key_points_html(lang, guide.key_points))
    if guide.document_type:
        check_prefix = "/?type=" if lang == "fr" else "/en?type="
        check_url = f"{check_prefix}{html.escape(guide.document_type)}"
        parts.append(
            f'    <p class="inline-cta">{html.escape(chrome["guide_check_prompt"])} '
            f'<a href="{check_url}">{html.escape(chrome["guide_check_cta"])} &rarr;</a></p>'
        )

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

    # Related guides: topically clustered siblings (explicit `guide.related` or
    # same `audience` silo, capped at 4) so link signal stays focused within a
    # subject cluster rather than diluting equally across every guide on the site.
    siblings = related_guides_for(lang, guide)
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
