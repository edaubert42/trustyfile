"""
Arithmetic consistency detector (module: arithmetic).

Catches e-invoices whose numbers contradict each other — a forger who edited one
value (the total) but not the dependent ones. Two checks on the embedded
Factur-X / ZUGFeRD / XRechnung XML:

  X-internal  the XML's own identity     basis + tax ≈ grand
  X-cross     visible-vs-machine          the prominent visible total ∈ {grand, due, basis}

Both are SOFT in v1 (deterministic, but withheld from HARD until the multi-total
mapping is corpus-proven — see the design spec, docs/superpowers/specs/
2026-07-09-arithmetic-consistency-design.md). The printed sums (HT + VAT = TTC)
are checked by invoice/checks.py, which stays silent when a charge or an unexplained
amount may explain the gap. The visible net can still be the goods total before
a charge or a deposit: sums that the XML states too are never a finding. Never
raises: any failure skips that check and lowers confidence.

One file per subject; this one runs the checks.
"""
import logging
import re

from src.models import Flag, ModuleResult
from src.modules.arithmetic.bank_statement import check_bank_statement
from src.modules.arithmetic.einvoice_iban import _xml_ibans, check_iban
from src.modules.arithmetic.einvoice_totals import (
    _hides_a_credit_note, _xml_says_the_same, check_document_type, check_due, cross_check,
    internal_check,
)
from src.modules.arithmetic.einvoice_xml import _extract_einvoice_xml, xml_totals
from src.modules.invoice.checks import check_invoice_sums
from src.modules.invoice.columns import check_invoice_columns
from src.modules.shared.iban import visible_ibans
from src.modules.shared.visible_total import read_visible_total

logger = logging.getLogger(__name__)


def analyze_arithmetic(pdf_data) -> ModuleResult:
    """Run the visible totals-block check and the e-invoice XML checks.

    SOFT-only in v1. Never raises: a failure in one check does not sink the
    others, and when nothing is checkable the module returns a clean,
    reduced-confidence result (score 100 = silence, not suspicion).
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="arithmetic", flags=[], score=100, confidence=0.5)

    flags: list[Flag] = []
    text = "\n".join(getattr(pdf_data, "text_by_page", []) or [])
    confidence = 1.0
    checked_anything = False
    xml_present = False

    # Bank statements: the pages are read again only when a "debit" is printed.
    if re.search(r"d[ée]bit", text, re.I):
        statement_flags = check_bank_statement(pdf_data.file_path)
        checked_anything = checked_anything or bool(statement_flags)
        flags.extend(statement_flags)

    # Check X + Check I — embedded e-invoice XML (read once, reused).
    try:
        xml_bytes = _extract_einvoice_xml(pdf_data.file_path)
        xml_present = bool(xml_bytes)
        totals = xml_totals(xml_bytes)
        fi = fc = visible_grand = None
        doubt = False
        if totals is not None:
            checked_anything = True
            # The prominent visible grand total feeds this cross-check only, so
            # the page is not read again for files without an e-invoice XML
            # (the visible-text identity check was removed, see visible_total.py).
            try:
                visible_grand, doubt = read_visible_total(
                    pdf_data.file_path, text,
                    lambda value: cross_check(value, totals) is not None, totals["sums"])
            except Exception as exc:
                logger.warning("arithmetic: visible-total extraction failed: %s", exc)
                doubt = True  # a total nobody read is not a verified one
                confidence = min(confidence, 0.5)
            fi = internal_check(totals)
            if fi is not None:
                flags.append(fi)
            fc = cross_check(visible_grand, totals) or check_due(text, totals)
            if fc is not None:
                flags.append(fc)
            if ft := check_document_type(text, totals, visible_grand):
                flags.append(ft)
            doubt = doubt or _hides_a_credit_note(text, totals, visible_grand)
        fib = check_iban(text, xml_bytes)
        if fib is not None:
            checked_anything = True
            flags.append(fib)

        # The sums printed on the page. One wrong figure breaks several checks:
        # when the total already contradicts the XML, one finding says it.
        if fi is None and fc is None:
            pages = (pdf_data.file_path, pdf_data.page_count)
            sums = [flag for flag in check_invoice_sums(*pages) or check_invoice_columns(*pages)
                    if not _xml_says_the_same(flag, totals)]
            checked_anything = checked_anything or bool(sums)
            flags.extend(sums)

        # Positive signal (GENUINE direction in the evidence ledger): the
        # machine-readable XML agrees with what the human sees. Requires
        # (a) an internally consistent XML, (b) no failed check of this module
        # and no doubt about the visible total or the kind of document, and
        # (c) at least ONE successful CROSS-LAYER match — visible total in
        # the XML totals set, or XML payee IBAN(s) on the page. XML alone
        # proves nothing about the visible layer, so it earns nothing.
        if totals is not None and not doubt and not flags:
            cross_matched = visible_grand is not None
            # No failed check: every account of the XML is then printed.
            iban_matched = bool(visible_ibans(text) and _xml_ibans(xml_bytes))
            if cross_matched or iban_matched:
                checked_anything = True
                flags.append(Flag(
                    severity="medium",  # 0.7 nats, genuine direction (GENUINE_CODES)
                    code="ARITH_XML_CONSISTENT",
                    message=("The embedded e-invoice data matches the visible "
                             "document"
                             + (" (grand total verified)" if cross_matched else "")
                             + (" (payment IBAN verified)" if iban_matched else "")
                             + " — machine-verified integrity evidence."),
                    details={"total_verified": cross_matched,
                             "iban_verified": iban_matched},
                ))
    except Exception as exc:
        logger.warning("arithmetic: e-invoice XML check failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        confidence = min(confidence, 0.5)

    # Nothing checkable (no anchors, no XML) → low-confidence clean result.
    if not checked_anything:
        confidence = min(confidence, 0.3)

    score = 100
    for f in flags:
        if f.code == "ARITH_XML_CONSISTENT":
            continue  # positive signal — never reduces the module score
        score -= {"low": 5, "medium": 15, "high": 30, "critical": 50}.get(f.severity, 0)
    return ModuleResult(module="arithmetic", flags=flags, score=max(0, score),
                        confidence=confidence,
                        # Read by scoring.proven_modification_codes: attaching
                        # the XML legitimately re-saves the PDF later.
                        details={"einvoice_xml": xml_present})
