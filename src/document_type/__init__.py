"""
Document Type Classifier for trustyfile.

Detects the type of document (invoice, scientific paper, identity card, etc.)
by counting keyword matches in the extracted text. No ML — just keyword frequency.

Why keyword matching?
- Fast (no model to load, no inference time)
- Explainable (easy to debug which keywords triggered)
- Works offline, no dependencies
- Good enough for the 8 categories we care about

Usage:
    from src.document_type import detect_document_type
    doc_type = detect_document_type(pdf_data)
    # Returns e.g. "invoice", "scientific", "unknown"
"""

import logging
from types import SimpleNamespace

from src.document_type.headings import (
    INVOICE_FOR_SURE, _ATTESTATION_HEADING, _ATTESTATION_LINE, _INVOICE_HEADING, _STATES,
    _has_invoice_identity, _is_statement,
)
from src.document_type.titles import TITLE_BONUS, _title_types
from src.document_type.words import PATTERNS, _GENTLE, _KEYWORD_RES, _plain
from src.models import DocumentType

logger = logging.getLogger(__name__)

# Types an uploader may pick instead of the detection (upload form, API).
# Issued genres only: these get the strict rules (scoring.ISSUED_DOCUMENT_TYPES),
# so declaring one never buys the leniency of "scientific", "technical" or
# "legal_notice", which a forger would pick if offered. The order is the one
# of the upload form's dropdown.
DECLARABLE_TYPES: tuple[DocumentType, ...] = (
    "invoice", "payslip", "tax_document", "identity", "attestation", "bank_statement",
)


def named_type(page: str) -> DocumentType | None:
    """The type a page gives itself at its top, when its words agree; None in a doubt.

    Examples:
        >>> named_type("Avis d'impôt 2025 Impôt sur le revenu Revenu fiscal de référence")
        'tax_document'
        >>> named_type("DGFIP Direction générale des finances Cotisation") is None   # no title
        True
    """
    page = page.replace("’", "'")    # "AVIS D’IMPÔT": the titles are written with "'"
    kind = detect_document_type(SimpleNamespace(text_by_page=[page]))
    return kind if _title_types(page) == {kind} else None


def _winner(scores: dict[str, int], titled: set[str]) -> str | None:
    """The type with the best score; None below 3 points or in a tie that the title does not break.

    2 is too low: generic words like "introduction" + "results" are in any document. A tie is
    ambiguous: no type, rather than the first of the dict, since some types get gentle rules.

    Examples:
        >>> _winner({"invoice": 4, "attestation": 2}, set())
        'invoice'
        >>> _winner({"tax_document": 4, "attestation": 4}, {"attestation"})   # "ATTESTATION DE RÉGULARITÉ FISCALE"
        'attestation'
        >>> _winner({"invoice": 4, "attestation": 4}, set()) is None
        True
    """
    best = max(scores.values())
    winners = [t for t, s in scores.items() if s == best]
    if len(winners) > 1:
        winners = [t for t in winners if t in titled and t not in _GENTLE]
    return winners[0] if best >= 3 and len(winners) == 1 else None


def detect_document_type(pdf_data) -> DocumentType:
    """
    Classify a document by counting keyword matches in its text content.

    The function joins all pages into one lowercase string, then counts
    how many distinct keywords from each category are present.

    The category with the highest keyword count is returned.
    If the winner has fewer than 3 matches, returns "unknown".
    A tie for the best score also returns "unknown", unless the title names one of them.

    Three papers are known by their layout first, since they print the words of others: an
    invoice by its numbered heading, a bank statement and an attestation (_is_statement,
    _ATTESTATION_LINE).

    Args:
        pdf_data: PDFData object from the extractor (has .text_by_page list)

    Returns:
        DocumentType string, e.g. "invoice", "scientific", "unknown"

    Example:
        A document containing "facture", "total ttc", "tva", "iban"
        would score invoice=4, all others=0 → returns "invoice"
    """
    # Combine all pages into one lowercase string for easy searching
    full_text = " ".join(pdf_data.text_by_page).lower()

    if not full_text.strip():
        logger.debug("Document has no text — returning 'unknown'")
        return "unknown"

    # Score each document type by counting keyword hits
    plain_text, first_page = _plain(full_text), _plain(pdf_data.text_by_page[0])
    titled = _title_types(pdf_data.text_by_page[0])
    scores: dict[str, int] = {}
    for doc_type, keyword_res in _KEYWORD_RES.items():
        # Each distinct keyword counts once, as a whole word (_keyword_regex)
        searched = full_text if doc_type in _GENTLE else plain_text
        hit_count = sum(1 for kw_re in keyword_res if kw_re.search(searched))
        # Pattern signals count the same way: +1 per pattern found
        for pattern in PATTERNS.get(doc_type, []):
            if pattern.search(full_text):
                hit_count += 1
        if doc_type in titled:
            hit_count += TITLE_BONUS
        scores[doc_type] = hit_count

    # A page headed "invoice no. ..." with the words of one stays an invoice whatever is
    # written at its foot: legal terms added there must not switch the rules off.
    if _INVOICE_HEADING.search(pdf_data.text_by_page[0]) and scores["invoice"] >= INVOICE_FOR_SURE:
        return "invoice"
    # An invoice or a payslip that says its name keeps its own checks, whatever line is added to it.
    if not titled & {"invoice", "payslip"}:
        if _is_statement(first_page, plain_text):
            return "bank_statement"
        if (not titled & _GENTLE and _ATTESTATION_LINE.search(first_page)
                and _STATES.search(pdf_data.text_by_page[0])):
            return "attestation"

    logger.debug(f"Document type scores: {scores}")
    kind = _winner(scores, titled)
    # An invoice must say what it is (word or number), see _has_invoice_identity. Without it, the
    # SIRET, the VAT number and the amounts are those of another paper: an Urssaf notice, a certificate.
    if kind == "invoice" and not _has_invoice_identity(full_text):
        kind = _winner({t: s for t, s in scores.items() if t != "invoice" and t not in _GENTLE}, titled)
    # A payslip also prints the social contributions of an Urssaf notice.
    if kind == "tax_document" and kind not in titled and scores["payslip"] >= 3:
        kind = "payslip"

    # A rent receipt has few words, but its heading names it. Not a bank details slip:
    # banks and their customers save it again with any program.
    if kind is None and _ATTESTATION_HEADING.search(pdf_data.text_by_page[0]):
        return "attestation"
    return kind or "unknown"  # type: ignore[return-value]
