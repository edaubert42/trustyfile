"""Top of the results page: print header, verdict, score and key facts."""

from __future__ import annotations

from src.evidence import GENUINE_CODES
from src.i18n import translator
from src.models import AnalysisResult, AnalysisSummary, Flag
from src.summary import is_password_protected, next_step_key
from src.web.key_facts import Fact
from src.web.viewmodel import DocumentView
from src.web.views.common import esc


def print_header_html(file_name: str, file_hash: str, analysed_at: str,
                      lang: str) -> str:
    """
    Report header that only shows on paper ("Save as PDF").

    On screen the same facts sit in the page; a printed one has no URL bar
    and no date, so they come first there.
    """
    t = translator(lang)
    return f"""
            <div class="tf-print-only tf-print-keep" style="border-bottom:2px solid #000; padding-bottom:6px; margin-bottom:14px;">
                <div style="font-size:1.1rem; font-weight:bold;">{t("print_report_title")}</div>
                <div style="font-size:0.8rem;">{t("print_file")} {esc(file_name)}</div>
                <div style="font-size:0.8rem;">SHA-256 <code>{esc(file_hash)}</code></div>
                <div style="font-size:0.8rem;">{t("print_date")} {analysed_at} &middot; {t("print_generated_by")} https://www.trustyfile.com</div>
            </div>
            """


# Band -> (tone of the page: results.css, sign in the mark).
BAND_TONE = {
    "SUSPICIOUS": ("alert", "!"),
    "REVIEW": ("warn", "!"),
    "GENUINE": ("ok", "✓"),
    "UNVERIFIABLE": ("na", "?"),
}


def headline(result: AnalysisResult, flags: list[Flag], summary: AnalysisSummary, t) -> tuple[str, str]:
    """
    The verdict and the line under it, on the results page and on the page of several files.

    On a SUSPICIOUS result the headline is the advice itself ("Do not rely
    on this document."): the verdict sentence names one theme and can
    disagree with the first reason listed below.
    """
    advice = t(next_step_key(result.band, result.document_type))
    if result.band == "SUSPICIOUS":
        # "Do not rely on this document. Ask the issuer for the original."
        title, _, sub = advice.partition(". ")
        return title + ("." if sub else ""), sub
    if result.band == "GENUINE":
        codes = {flag.code for flag in flags}
        if "TWOD_DOC_SIGNATURE_VALID" in codes:
            return summary.verdict, t("hero_code_valid")
        # Not a word when points were found: they are listed below.
        return summary.verdict, "" if codes - GENUINE_CODES else f'{t("no_issues")}.'
    # An unreadable file has a verdict of two sentences, the second is advice.
    title, _, more = summary.verdict.partition(". ")
    # "Ask the issuer for the original" would not help with a password.
    return title + ("." if more else ""), more if is_password_protected(flags) else advice


# Kept whole at the end of a long file name: its last characters and extension.
_NAME_END = 12


def name_html(name: str) -> str:
    """A file name on one line, cut in the middle by the browser (whole on hover)."""
    start, end = name[:-_NAME_END], name[-_NAME_END:]
    return f'<span class="tf-name" title="{esc(name)}"><span>{esc(start)}</span><span>{esc(end)}</span></span>'


def _file_line(name: str, document_type: str, t) -> str:
    """The type of the document when it is known, and its name."""
    pill = f'<span class="tf-pill">{t(f"doctype_{document_type}")}</span>' if document_type != "unknown" else ""
    return f'<p class="tf-verdict-file">{pill}{name_html(name)}</p>'


def hero_html(result: AnalysisResult, view: DocumentView, summary: AnalysisSummary,
              facts: list[Fact], lang: str, demo: bool = False) -> str:
    """
    Top of the page: the mark, the verdict, the score, the file and the key facts.

    UNVERIFIABLE carries score 0 internally (the coverage gate fails closed):
    the page says that there is no score, never a "0" that reads as
    "maximally fraudulent".

    Args:
        result: The analysis (score, band, document type).
        view: The per-document data computed once after the analysis.
        summary: Its generated summary (the verdict sentence).
        facts: key_facts() of the document.
        lang: "fr" or "en".
        demo: True for the sample document, which says so.

    Returns:
        The block as an HTML string.
    """
    t = translator(lang)
    title, sub = headline(result, view.all_flags, summary, t)
    # A browser may cut a line at a hyphen.
    title = esc(title).replace("peut-être", '<span class="tf-nowrap">peut-être</span>')
    if result.band == "UNVERIFIABLE":
        score = f'<p class="tf-verdict-none">{t("hero_no_score")}</p>'
    else:
        score = (f'<p class="tf-verdict-score"><b>{result.trust_score}</b>&nbsp;/ 100</p>'
                 f'<p class="tf-verdict-note">{t("hero_score")}</p>')
    file_line = (f'<p class="tf-verdict-note"><span class="tf-pill">{t("demo_pill")}</span> {t("demo_meta")}</p>' if demo
                 else _file_line(view.file_name, result.document_type, t))
    tiles = "".join(
        f'<div class="tf-fact"><dt>{esc(fact.label)}</dt>'
        f'<dd class="tf-fact-value{" tf-fact-long" if len(fact.value) >= 15 else ""}">{esc(fact.value)}</dd>'
        + (f'<dd>{esc(fact.note)}</dd>' if fact.note else "") + "</div>"
        for fact in facts
    )
    return f"""
            <div class="tf-verdict">
                <span class="tf-verdict-mark" aria-hidden="true">{BAND_TONE[result.band][1]}</span>
                <h1>{title}</h1>
                {f'<p class="tf-verdict-sub">{esc(sub)}</p>' if sub else ""}
                {score}
                {file_line}
                <dl class="tf-facts">{tiles}</dl>
            </div>
            """
