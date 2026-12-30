"""The fold at the bottom of the results page: what the rest of the page does not say.

Kept short on purpose. The reasons, the history and the file are above it, and
the raw data of each finding is in the JSON report.
"""

from __future__ import annotations

from datetime import date

from src.evidence import GENUINE_CODES
from src.i18n import translator
from src.models import AnalysisResult
from src.summary import SCAN_RESTATING_CODES, get_flag_sentence
from src.web.viewmodel import DocumentView
from src.web.views.common import esc
from src.web.views.links import guide_url_for_flag, tool_url_for_flag

_STATUS_COLOR = {"bad": "var(--red)", "warn": "var(--amber)", "ok": "var(--ok)", "na": "var(--muted)"}


def _dot(status: str) -> str:
    return f'<span class="tf-dot" style="background:{_STATUS_COLOR[status]}"></span>'


def _section(title: str, body: str) -> str:
    """A titled part of the fold, "" without a body."""
    return f'<section><h2 class="tf-sec-label">{esc(title)}</h2>{body}</section>' if body else ""


def _rows(rows: list[tuple[str, str]]) -> str:
    """(label, value) pairs, both HTML, as a list of definitions; "" without a row."""
    items = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in rows)
    return f'<dl class="tf-pairs">{items}</dl>' if rows else ""


def _checks_by_status(checks: list[tuple[str, str, int]], t) -> list[tuple[str, str]]:
    """
    One (count, names) pair of HTML per status, worst first.

    Example (en):
        [('● 1 alert', 'Overlay'), ('● 2 OK', 'Images · Fonts')]
    """
    pairs = []
    for status in _STATUS_COLOR:
        names = [t(f"check_{name}") for name, its_status, _ in checks if its_status == status]
        if names:
            key = f"count_{status}" if status != "bad" else "count_bad_one" if len(names) == 1 else "count_bad_many"
            count = f'<span class="tf-dots-item">{_dot(status)}{t(key).format(n=len(names))}</span>'
            pairs.append((count, esc(" · ".join(names))))
    return pairs


def other_points_html(view: DocumentView, band: str, lang: str) -> str:
    """The findings the page does not give as reasons, one line each, most severe first."""
    t = translator(lang)
    # On an unverifiable scan, the reasons already say it is one (findings.reasons_html).
    scan_said = band == "UNVERIFIABLE" and any(f.code == "COVERAGE_NO_TEXT_LAYER" for f in view.all_flags)
    # By sentence: one reason may stand for several findings (see top_reasons).
    said = {get_flag_sentence(flag, lang) for flag in view.reasons}
    items = ""
    for flag in view.all_flags:
        sentence = get_flag_sentence(flag, lang)
        if sentence in said or (scan_said and flag.code in SCAN_RESTATING_CODES):
            continue
        if flag.code in GENUINE_CODES:
            status, meaning = "ok", t("check_ok")
        else:
            status = "bad" if flag.severity in ("critical", "high") else "warn"
            meaning = t(f"severity_{flag.severity}")
        items += (f'<li>{_dot(status)}<span><span class="tf-sr">{meaning} : </span>'
                  f'{esc(sentence)}</span></li>')
    return f'<ul class="tf-points">{items}</ul>' if items else ""


def _day(value: str) -> str:
    """An ISO date as printed on an identity document, or the text itself when it is not one."""
    try:
        return date.fromisoformat(value).strftime("%d/%m/%Y")
    except ValueError:
        return value


def verified_rows(result: AnalysisResult, lang: str) -> list[tuple[str, str]]:
    """
    What was checked outside the page: companies in the official register,
    IBANs at the bank, and what the MRZ of an identity document says.

    Returns:
        (label, value) pairs of HTML, empty when nothing was checked.

    Example (fr):
        [("Société", "ACME SAS, SIRET 12345678200010, Active")]
    """
    t = translator(lang)
    modules = {module.module: module.details for module in result.modules}
    external, identity = modules.get("external", {}), modules.get("identity", {})
    rows: list[tuple[str, list[str]]] = []

    for company in external.get("verified_companies") or []:
        number = f"SIRET {company['siret']}" if company.get("siret") else f"SIREN {company.get('siren') or ''}"
        status = company.get("status")
        rows.append((t("label_company"), [company.get("name") or "", number,
                                          t(f"status_{status}") if status in ("active", "closed") else ""]))
    for account in external.get("verified_ibans") or []:
        iban = (account.get("iban") or "").replace(" ", "")
        spaced = " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
        rows.append((t("bank_account"), [account.get("bank_name") or "", spaced,
                                         t("status_valid") if account.get("valid") else t("status_invalid")]))
    if identity.get("mrz_found"):
        rows += [(t("mrz_name"), [identity.get("name") or ""]),
                 (t("mrz_dob"), [_day(identity.get("date_of_birth") or "")]),
                 (t("mrz_doc_number"), [identity.get("doc_number") or ""]),
                 (t("mrz_expiry"), [_day(identity.get("expiry_date") or "")])]
    # A register or a document writes these values: escaped here, all of them.
    return [(esc(label), esc(", ".join(filter(None, parts)))) for label, parts in rows if any(parts)]


def _links_html(view: DocumentView, document_type: str, lang: str) -> str:
    """The checker and the guide of the most severe finding that has one."""
    t = translator(lang)
    codes = [flag.code for flag in view.all_flags]
    tool = next(filter(None, (tool_url_for_flag(code, lang) for code in codes)), None)
    guide = next(filter(None, (guide_url_for_flag(code, lang, document_type) for code in codes)), None)
    links = "".join(f'<a href="{url}" target="_blank" rel="noopener">{esc(text)} &rarr;</a>'
                    for url, text in ((tool, t("flag_check_tool")), (guide, t("flag_read_guide"))) if url)
    return f'<p class="tf-more-links">{links}</p>' if links else ""


def all_details_html(result: AnalysisResult, view: DocumentView,
                     checks: list[tuple[str, str, int]], lang: str) -> str:
    """
    The fold: the checks by result, then what is not said higher on the page.

    Closed, its title counts the checks that ran, then those of each status; open, the same counts
    are followed by the names of the checks.

    Args:
        result: The analysis.
        view: The per-document data computed once after the analysis.
        checks: viewmodel.module_checks() of the result.
        lang: "fr" or "en".

    Returns:
        The fold as an HTML string.
    """
    t = translator(lang)
    by_status = _checks_by_status(checks, t)
    # "Not applicable" checks did not run: they are counted apart.
    run = sum(status != "na" for _, status, _ in checks)
    return (
        '<details class="tf-all-details">'
        f'<summary><span class="tf-fold-title">{t("n_checks_done").format(n=run)}</span>'
        + "".join(count for count, _ in by_status)
        + '<svg class="tf-fold-chev" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>'
        '</summary><div class="tf-foldbody">'
        + _rows(by_status)
        + _section(t("detail_points_title"), other_points_html(view, result.band, lang))
        + _section(t("detail_file_title"), _rows(verified_rows(result, lang)))
        + _links_html(view, result.document_type, lang)
        + '</div></details>'
    )
