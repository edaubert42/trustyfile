"""Top of the results column: print header and the score card."""

from __future__ import annotations

from src.i18n import translator
from src.models import AnalysisResult, AnalysisSummary
from src.summary import next_step_key
from src.web.views.common import esc


def print_header_html(file_name: str, file_hash: str, analysed_at: str,
                      lang: str) -> str:
    """
    Report header that only shows on paper ("Save as PDF").

    On screen the same facts sit in the file properties block; a printed page
    has no URL bar and no file name bar, so they come first there.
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


# Band -> (pill class, score colour, card tint). CSS variables from app.css.
_BAND_STYLE = {
    "SUSPICIOUS": ("p-bad", "var(--red)", "var(--sus-bg)"),
    "REVIEW": ("p-warn", "var(--amber)", "var(--amber-bg)"),
    "GENUINE": ("p-ok", "var(--ok)", "var(--ok-bg)"),
    "UNVERIFIABLE": ("p-na", "var(--muted)", "var(--chip)"),
}


def score_card_html(result: AnalysisResult, summary: AnalysisSummary,
                    lang: str) -> str:
    """
    The score card: risk pill, score /100, headline and one line of advice.

    On a SUSPICIOUS result the headline is the advice itself ("Do not rely
    on this document."): the verdict sentence names one theme and can
    disagree with the first reason listed below. Other bands keep the
    verdict as headline. UNVERIFIABLE carries score 0 internally (the
    coverage gate fails closed), so it shows "—", never a "0" that reads
    as "maximally fraudulent".

    Args:
        result: The analysis (score, band, document type).
        summary: Its generated summary (the verdict sentence).
        lang: "fr" or "en".

    Returns:
        The card as an HTML string.
    """
    t = translator(lang)
    pill_class, color, tint = _BAND_STYLE.get(result.band, _BAND_STYLE["REVIEW"])
    pill = t("trusted") if result.trust_score >= 95 else t(f"risk_{result.risk_level}")
    if result.band == "UNVERIFIABLE":
        score_html = f'<span class="tf-score-num" style="color:{color}">{t("score_not_available")}</span>'
    else:
        score_html = (f'<span class="tf-score-num" style="color:{color}">{result.trust_score}</span>'
                      '<span class="tf-mono tf-muted"> /100</span>')

    advice = t(next_step_key(result.band, result.document_type))
    if result.band == "SUSPICIOUS":
        # "Do not rely on this document. Ask the issuer for the original."
        headline, _, sub = advice.partition(". ")
        headline += "." if sub else ""
    elif result.band == "GENUINE":
        # The caveat closes the page: nothing more under a good verdict.
        headline, sub = summary.verdict, ""
    else:
        headline, sub = summary.verdict, advice
    sub_html = f'<p class="tf-score-sub">{esc(sub)}</p>' if sub else ""
    return f"""
            <div class="tf-card tf-score" style="background:linear-gradient(160deg, {tint}, var(--card) 70%)">
                <div class="tf-score-top">
                    <span class="tf-pill {pill_class}">{esc(pill)}</span>
                    <span>{score_html}</span>
                </div>
                <h1 class="tf-score-head">{esc(headline)}</h1>
                {sub_html}
            </div>
            """
