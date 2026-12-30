"""Batch page: one card per uploaded document."""

from __future__ import annotations

from src.accounts import ACCOUNT_PER_DAY
from src.batch import BatchItem
from src.i18n import translator
from src.scoring import collect_all_flags
from src.site.chrome import ACCOUNT_PATHS
from src.summary import get_flag_sentence, top_reasons
from src.web.views.common import esc
from src.web.views.findings import title_and_description
from src.web.views.verdict import BAND_TONE, headline, name_html


def title_html(count: int, lang: str) -> str:
    """Page title ("Batch of 3 documents") and the one-line introduction."""
    t = translator(lang)
    return f'<h1>{esc(t("batch_title").format(n=count))}</h1><p>{esc(t("batch_intro"))}</p>'


def too_many_html(max_files: int, lang: str) -> str:
    """Warning shown when more files were dropped than the batch accepts."""
    t = translator(lang)
    return f'<p class="tf-batch-warning">{esc(t("batch_too_many").format(max=max_files))}</p>'


def offer_account_html(lang: str) -> str:
    """How to go on today, when files were over the limit of a visitor without an account."""
    t = translator(lang)
    return (
        f'<p class="tf-batch-offer">{esc(t("batch_offer_account").format(n=ACCOUNT_PER_DAY))} '
        f'<a href="{ACCOUNT_PATHS[lang]}">{esc(t("batch_offer_account_link"))}</a></p>'
    )


def _verdict(item: BatchItem, lang: str) -> tuple[str, str]:
    """The headline of the document's results page, and its most severe finding (else the line under that headline)."""
    result = item.result
    flags = collect_all_flags(result.modules)
    title, advice = headline(result, flags, item.summary, translator(lang))
    reasons = top_reasons(flags, limit=1, band=result.band, holding=result.holding_codes)
    if not reasons:
        return title, advice
    return title, title_and_description(get_flag_sentence(reasons[0], lang), lang)[0]


def card_html(item: BatchItem, open_url: str, lang: str) -> str:
    """
    One document: its verdict in the words of the results page, the main finding, the score.

    Args:
        item: The document's batch record, analysed or refused.
        open_url: The address of its results page; not used for a refused document.
        lang: "fr" or "en".

    Returns:
        A list item. An analysed document is one link to its results page; a
        refused one is grey and says why.
    """
    t = translator(lang)
    if item.ok:
        tone, sign = BAND_TONE[item.result.band]
        title, detail = _verdict(item, lang)
    else:
        tone, sign = "na", "–"
        title, detail = t("batch_refused"), t(f"batch_problem_{item.problem}")
    score = ""
    if item.ok and item.result.band != "UNVERIFIABLE":
        score = f'<span class="tf-batch-score"><b>{item.result.trust_score}</b>&nbsp;/ 100</span>'
    more = f'<span class="tf-batch-open">{esc(t("batch_open"))}</span>' if item.ok else ""
    body = (
        f'<span class="tf-batch-mark" aria-hidden="true">{sign}</span>'
        f'<span class="tf-batch-text"><span class="tf-batch-file">{name_html(item.name)}</span>'
        f'<strong>{esc(title)}</strong>'
        + (f"<span>{esc(detail)}</span>" if detail else "")
        + f"</span>{score}{more}"
    )
    card = (f'<a class="tf-batch-card" href="{esc(open_url)}">{body}</a>' if item.ok
            else f'<div class="tf-batch-card">{body}</div>')
    return f'<li data-tone="{tone}">{card}</li>'
