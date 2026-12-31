"""
The four facts under the verdict of the results page.

A document has many facts and a reader wants the few that explain the
verdict: a value that was changed and what it was before, the total that does
not add up, the code that proves the content. The rest of the row is filled
with what describes the file (its dates, its software). A fact the analysis
does not have is left out, never guessed. What a proof of authenticity
outweighs (scoring.outweighed_codes) is not shown either: the verdict does
not count it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from src.dates import days_between, seconds_between
from src.i18n import translator
from src.models import AnalysisResult, Flag
from src.modules.shared.iban import visible_ibans
from src.modules.shared.span_conflict import amount_token
from src.scoring.authenticity import ISSUER_SIGNED_CODES, outweighed_codes
from src.web.viewmodel import DocumentView, doubtful_properties, software_rows
from src.web.views.common import short_software

MAX_FACTS = 4
MAX_CHANGED_VALUES = 2
MAX_VALUE_CHARS = 40  # a changed value can be a whole line

_DATE_RE = re.compile(r"(?<!\d)\d{1,2}([/.-])\d{1,2}\1(?:\d{4}|\d{2})(?!\d)")


@dataclass(frozen=True)
class Fact:
    """One tile: what it is, its value, and a few words about it (may be empty)."""

    label: str
    value: str
    note: str = ""


def _kind_key(value: str) -> str:
    """
    Translation key of what a changed value is.

    Example:
        >>> _kind_key("2 025,00 €"), _kind_key("14/11/2026"), _kind_key("Martin")
        ('fact_amount', 'fact_date', 'fact_value')
    """
    if visible_ibans(value):
        return "fact_iban"
    if _DATE_RE.search(value):  # before the amounts: "14.11.26" reads as one too
        return "fact_date"
    return "fact_amount" if amount_token(value) else "fact_value"


def _changed_values(reasons: list[Flag]) -> Iterator[tuple[str, str]]:
    """(value on the page, value it replaced) of each reason that knows both."""
    seen = set()
    for flag in reasons:
        details = flag.details or {}
        for new_key, old_key in (("replacement", "covered"), ("new_value", "old_value")):
            new, old = details.get(new_key), details.get(old_key)
            if isinstance(new, str) and isinstance(old, str) and new.strip() and old.strip() and new not in seen:
                seen.add(new)
                yield new.strip(), old.strip()


def _short(value: str) -> str:
    return value if len(value) <= MAX_VALUE_CHARS else value[:MAX_VALUE_CHARS - 1] + "…"


def _money(value: float, lang: str) -> str:
    """Two decimals, no currency: the check that found the figure does not know it."""
    text = f"{value:,.2f}"
    return text.replace(",", "\u00a0").replace(".", ",") if lang == "fr" else text


def key_facts(result: AnalysisResult, view: DocumentView, lang: str) -> list[Fact]:
    """
    The facts to show first about a document, at most MAX_FACTS.

    Each candidate has a rank (0 = explains the verdict); the best ones are
    kept and shown in the order they are written here.

    Args:
        result: The analysis (band).
        view: The per-document data computed once after the analysis.
        lang: "fr" or "en".

    Example (fr), an invoice whose total was changed:
        [Fact("Montant", "2 025,00 €", "Avant : 1 025,00 €"),
         Fact("Révisions", "3", "Après la création"),
         Fact("Modifié le", "02/12/2026", "18 jours après la création"),
         Fact("Enregistré avec", "iLovePDF", "Éditeur en ligne")]
    """
    t = translator(lang)
    day_format = "%d/%m/%Y" if lang == "fr" else "%Y-%m-%d"
    outweighed = outweighed_codes(view.all_flags)
    flags = {flag.code: flag for flag in view.all_flags if flag.code not in outweighed}
    signed = bool(ISSUER_SIGNED_CODES & flags.keys())
    created, modified = view.metadata.creation_date, view.metadata.mod_date
    doubts = {key: t(reason).format(**args) for key, (reason, args) in doubtful_properties(view, outweighed).items()}
    # These two doubts come from the metadata, not from a finding: they are
    # dropped with what outweighs them. Signing itself saves the file again.
    if signed or "META_DOCUMENT_MODIFIED" in outweighed:
        doubts.pop("label_modification_date", None)
    if signed:
        doubts.pop("label_stated_date", None)
    file_age = seconds_between(modified, created)  # from the creation to the last save
    ranked: list[tuple[int, Fact]] = []

    def add(rank: int, label: str, value: str, note: str = "") -> None:
        ranked.append((rank, Fact(t(label), value, note)))

    for new, old in list(_changed_values(view.reasons))[:MAX_CHANGED_VALUES]:
        add(0, _kind_key(new), _short(new), t("fact_before").format(value=_short(old)))
    sums = flags.get("ARITH_VISIBLE_TOTALS_MISMATCH")
    if sums and sums.details:
        add(0, "fact_total_shown", _money(sums.details["gross"], lang), t("fact_total_shown_note"))
        if sums.details["vat"]:         # without it, the total worked out is only the net
            add(0, "fact_total_computed", _money(sums.details["expected"], lang), t("fact_total_computed_note"))
    if "TWOD_DOC_SIGNATURE_VALID" in flags:
        add(1, "check_twod_doc", t("fact_code_valid"), t("fact_code_valid_note"))
    scan = flags.get("COVERAGE_NO_TEXT_LAYER")
    if scan and result.band == "UNVERIFIABLE":
        details = scan.details or {}
        if not details.get("scan", True):
            add(1, "fact_content", t("fact_content_little_text"))
        else:
            hidden_text = details.get("ocr_layer")
            add(1, "fact_content", t("fact_content_image"),
                t("fact_content_hidden_text" if hidden_text else "fact_content_no_text"))

    if view.stated_date:
        same_day = days_between(view.stated_date, created) == 0
        note = doubts.get("label_stated_date") or (t("fact_same_day") if same_day else "")
        add(3 if "label_stated_date" in doubts else 4, "label_stated_date", view.stated_date.strftime(day_format), note)
    if created:
        add(7, "label_creation_date", created.strftime(day_format), t("fact_time").format(time=created.strftime("%H:%M")))

    revisions = view.history["version_count"] - 1
    if revisions > 0 and not signed:  # a signature is saved as a revision
        add(2, "fact_revisions", str(revisions), t("fact_after_creation"))
    if "label_modification_date" in doubts:
        add(3, "label_modification_date", modified.strftime(day_format), doubts["label_modification_date"])
    elif result.band == "GENUINE" and revisions == 0 and file_age is not None and file_age < 60:
        # Only under a good verdict: elsewhere "none" would only be what the file claims.
        add(6, "fact_changes", t("fact_changes_none"), t("fact_since_creation"))

    software = [(label, short_software(name)) for label, name in software_rows(view)]
    doubtful_software = next(((label, name) for label, name in software if label in doubts), None)
    if doubtful_software:
        add(2, *doubtful_software, doubts[doubtful_software[0]])
    elif software:
        add(5, *software[0], software[1][1] if len(software) > 1 else "")
    add(8, "label_pages", str(view.page_count))

    best = sorted(range(len(ranked)), key=lambda index: ranked[index][0])[:MAX_FACTS]
    return [ranked[index][1] for index in sorted(best)]
