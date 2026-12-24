"""
HTML of a 2D-Doc: one card in the colour of the verdict, then every other
signed field by theme. Shared by the PDF results page and the photo page.

The look is the result screen of the 2D-Doc Scan phone app; the styles are in
static/results.css (.tf-2d-*).

Everything is escaped: barcode fields are attacker-controlled text.
"""

from __future__ import annotations

import logging

from src.i18n import translator
from src.modules.twod_doc import TwoDocData, document_type_name
from src.modules.twod_doc_crypto import SignatureCheck, signature_verdict
from src.web.views.common import esc
from src.web.views.twod_summary import Row, summarize

logger = logging.getLogger(__name__)

_MARKS = {"ok": "✓", "alert": "!", "neutral": "?"}


def _hero_size(value: str) -> str:
    """The shorter the value, the larger: up to 13 characters it stays on one line."""
    return "s" if len(value) <= 8 else "m" if len(value) <= 13 else "l"


def _pair_html(row: Row) -> str:
    wide = " tf-2d-wide" if len(row[1]) > 14 or "\n" in row[1] else ""
    return f'<div class="tf-2d-pair{wide}"><dt>{esc(row[0])}</dt><dd>{esc(row[1])}</dd></div>'


def _document_html(code: TwoDocData, lang: str) -> tuple[str, str]:
    """What the code says: (inside of the card, sections under it)."""
    t = translator(lang)
    summary = summarize(code, lang)
    kind = esc(document_type_name(code.header, lang))
    card = f'<div class="tf-2d-holder">{esc(summary.holder) if summary.holder else kind}</div>'
    if summary.holder:
        card += f'<div class="tf-2d-type">{kind}</div>'
    if summary.hero:
        label, value = summary.hero
        card += (f'<dl class="tf-2d-hero"><dt>{esc(label)}</dt>'
                 f'<dd class="tf-2d-hero-{_hero_size(value)}">{esc(value)}</dd></dl>')
    if summary.highlights:
        card += f'<dl class="tf-2d-more">{"".join(map(_pair_html, summary.highlights))}</dl>'
    sections = "".join(
        f'<div class="tf-2d-section"><div class="tf-2d-theme" role="heading" aria-level="3">{t(f"twod_theme_{theme}")}</div><dl>'
        + "".join(f"<div><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>" for label, value in rows)
        + "</dl></div>"
        for theme, rows in summary.sections
    )
    return card, sections


def _code_html(code: TwoDocData | None, check: SignatureCheck | None, level: str, key: str,
               lang: str, heading: int) -> str:
    """
    One card, the advice under it, then the other fields.

    Args:
        code, check: The decoded 2D-Doc and its signature; None when the photo
            shows no readable code (the card then holds the verdict alone).
        level, key: The verdict: colour, and translation key of its message
            (title: key + "_title", advice: key + "_advice").
        heading: Level of the title in the page's outline.
    """
    t = translator(lang)
    message = t("photo_signed_by").format(issuer=check.issuer) if level == "ok" and check.issuer else t(key)
    document = sections = ""
    if code is not None:
        try:
            document, sections = _document_html(code, lang)
        except Exception:  # an odd signed field must not break the page
            logger.exception("2D-Doc fields could not be displayed")
            document = f'<div class="tf-2d-type">{esc(t("photo_fields_error"))}</div>'
        sections = f'<p class="tf-2d-advice">{esc(t(f"{key}_advice"))}</p>{sections}'
    # A test code is no conclusion either, but it has its own colour.
    colour = "test" if key == "photo_sig_test_cert" else level
    return (
        f'<div class="tf-2d" data-level="{colour}"><div class="tf-2d-card" data-theme="dark">'
        f'<div class="tf-2d-verdict"><span class="tf-2d-mark" aria-hidden="true">{_MARKS[level]}</span>'
        f'<div><div class="tf-2d-title" role="heading" aria-level="{heading}">{esc(t(f"{key}_title"))}</div>'
        f'<div class="tf-2d-message">{esc(message)}</div></div></div>'
        f'{document}</div>{sections}</div>'
    )


def photo_result_html(result, level: str, key: str, lang: str) -> str:
    """
    The page of a scanned photo.

    Args:
        result: PhotoScanResult from twod_doc_photo.
        level, key: photo_verdict(result).
        lang: "fr" or "en".
    """
    home = "/" if lang == "fr" else "/en"
    # The landing page opens its scanner on #scan (scan.js).
    link, label = (f"{home}#scan", "scan_again") if result.twod_doc else (home, "back_to_home")
    return (f'<div id="photo-result">{_code_html(result.twod_doc, result.signature, level, key, lang, heading=1)}'
            f'<div class="tf-2d-foot"><a class="tf-2d-again" href="{link}">{esc(translator(lang)(label))}</a></div></div>')


def twod_pdf_panel_html(codes: list[TwoDocData], checks: list[SignatureCheck], lang: str) -> str:
    """
    The 2D-Docs of an analysed PDF: one card per code, each with its own
    verdict, so that no code rides on another one's proof.

    Args:
        codes: Parsed 2D-Docs found on the pages (scan_pdf_for_2d_doc).
        checks: Signature check of each of them (same order).
        lang: "fr" or "en".

    Returns:
        A <section>, or "" when there is no code.
    """
    if not codes:
        return ""
    cards = "".join(_code_html(code, check, *signature_verdict(check.status), lang, heading=2)
                    for code, check in zip(codes, checks, strict=True))
    return f'<section><p class="tf-sec-label">{translator(lang)("check_twod_doc")}</p>{cards}</section>'
