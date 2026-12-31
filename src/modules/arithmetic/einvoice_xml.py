"""
The e-invoice XML of a PDF (CII or UBL): finding it, reading its totals and whether it is a credit note.
"""

import logging

import fitz
# SECURITY: the XML we parse comes from an untrusted, potentially adversarial
# uploaded document. Python's stdlib xml.etree is vulnerable to XXE (external
# entity → local-file exfiltration / SSRF, which would also break this project's
# "never contact a service / never leak the document" guarantee) and to
# billion-laughs entity-expansion DoS. defusedxml.fromstring forbids entity
# definitions and external references, defeating both. Never parse this XML with
# a non-defused parser.
from defusedxml.ElementTree import fromstring as _xml_fromstring

from src.modules.shared.pdf_objects import attachment_info
from src.modules.structure.attachments import is_einvoice_attachment

logger = logging.getLogger(__name__)

# The document-level monetary summation is the element directly containing a
# GrandTotalAmount. Selecting by that child (rather than by container tag name)
# is version-agnostic: ZUGFeRD 2.x / Factur-X call it
# 'SpecifiedTradeSettlementHeaderMonetarySummation', ZUGFeRD 1.0 calls it
# 'SpecifiedTradeSettlementMonetarySummation' (and reuses that same name at line
# level) — but only the DOCUMENT summation carries GrandTotalAmount, so this
# never picks a per-line summation (which has only LineTotalAmount).
_GRAND_TAG = "GrandTotalAmount"
_XML_FIELDS = {
    "basis": "TaxBasisTotalAmount",
    "grand": "GrandTotalAmount",
    "due": "DuePayableAmount",
}


def _local(tag: str) -> str:
    """Strip the XML namespace: '{ns}Foo' -> 'Foo'."""
    return tag.rsplit("}", 1)[-1]


# UBL (OASIS) — the OTHER EN 16931 syntax (Peppol). Recognized by ROOT element
# local name; CII documents root at CrossIndustryInvoice instead.
_UBL_ROOTS = ("Invoice", "CreditNote")
_CII_ROOT = "CrossIndustryInvoice"

# CII keeps one root for every document type; the header's TypeCode tells them
# apart (UNTDID 1001: 380 = invoice, 381 = credit note). The header element is
# HeaderExchangedDocument in ZUGFeRD 1.0, ExchangedDocument since.
_CII_HEADERS = ("ExchangedDocument", "HeaderExchangedDocument")
# Every UNTDID 1001 code that names a credit note: self-billed (261), factored
# (396, 502), consolidated (262)... print their totals negative like a 381.
_CREDIT_NOTE_CODES = frozenset({
    "81", "83", "261", "262", "296", "308", "381", "396", "420", "458", "502", "503", "532",
})


def _xml_root(xml_bytes: bytes | None):
    """Defused-parsed root element, or None on empty/malformed/blocked input.

    Single parse point shared by xml_totals and _xml_ibans so the
    CII-vs-UBL dispatch happens on the actual document structure, never on
    the attachment's filename. Never raises.
    """
    if not xml_bytes:
        return None
    try:
        return _xml_fromstring(xml_bytes)
    except Exception:
        # Malformed XML, or a blocked XXE/entity-bomb payload → skip the check
        # (no crash, no flag) — same policy as the CII path.
        return None


def _is_credit_note(root) -> bool:
    """True when the e-invoice XML declares itself a credit note.

    Only a TypeCode directly under the document header counts: taxes and
    payment means carry a TypeCode of their own ("VAT", "58").
    """
    if _local(root.tag) == "CreditNote":
        return True
    # UBL also allows a credit note under the Invoice root.
    if any(_local(child.tag) == "InvoiceTypeCode"
           and (child.text or "").strip() in _CREDIT_NOTE_CODES for child in root):
        return True
    return any(
        _local(child.tag) == "TypeCode" and (child.text or "").strip() in _CREDIT_NOTE_CODES
        for header in root.iter() if _local(header.tag) in _CII_HEADERS
        for child in header
    )


def _extract_einvoice_xml(file_path: str) -> bytes | None:
    """Return the embedded Factur-X/ZUGFeRD/XRechnung XML bytes, or None.

    Never raises: an unreadable / non-PDF / attachment-less file yields None.
    """
    doc = None
    try:
        doc = fitz.open(file_path)
        for i in range(doc.embfile_count()):
            try:
                name = attachment_info(doc, i).get("filename", "")
            except Exception:
                continue
            if is_einvoice_attachment(name):
                return doc.embfile_get(i)
            # Fallback: a generically-named .xml attachment still counts if its
            # ROOT element is an e-invoice (CII or UBL) — recognition by
            # structure, not filename.
            if name.lower().endswith(".xml"):
                try:
                    data = doc.embfile_get(i)
                except Exception:
                    continue
                root = _xml_root(data)
                if root is not None and _local(root.tag) in (_CII_ROOT, *_UBL_ROOTS):
                    return data
    except Exception as exc:
        logger.warning("arithmetic: e-invoice XML extraction failed for %s: %s",
                       file_path, exc)
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return None


def xml_totals(xml_bytes: bytes | None) -> dict | None:
    """Parse the document-level monetary summation into
    {basis, tax, grand, due, totals, sums, credit_note} (floats; `totals` = the
    membership set for the cross-check; `sums` = every amount of the block, the
    VAT and the discounts included; `credit_note` = bool). None if the XML is
    malformed or has no summation block.

    Understands both EN 16931 syntaxes: CII (Factur-X/ZUGFeRD/XRechnung) and
    UBL (Peppol).

    Reads by LOCAL tag name inside the summation container, so per-line
    `BasisAmount`/`LineTotalAmount` (which repeat) are never mistaken for the
    document totals. Never raises.
    """
    root = _xml_root(xml_bytes)
    if root is None:
        return None

    if _local(root.tag) in _UBL_ROOTS:
        return _ubl_totals(root)

    summation = next(
        (el for el in root.iter()
         if any(_local(c.tag) == _GRAND_TAG for c in el)),
        None,
    )
    if summation is None:
        return None

    out: dict = {}
    for key, tag in _XML_FIELDS.items():
        child = next((c for c in summation if _local(c.tag) == tag), None)
        if child is not None and child.text:
            try:
                out[key] = float(child.text.strip())
            except ValueError:
                pass
    if "grand" not in out:
        return None  # without a grand total there is nothing to check
    currency = next((el.text.strip() for el in root.iter()
                     if _local(el.tag) == "InvoiceCurrencyCode" and el.text), None)
    _add_document_tax(out, [c for c in summation if _local(c.tag) == "TaxTotalAmount"], currency)
    out.setdefault("due", out["grand"])
    # Membership set for the cross-check: every legitimate "total" a document
    # might display prominently (grand, amount-due, net basis).
    out["totals"] = {round(out[k], 2) for k in ("grand", "due", "basis") if k in out}
    out["sums"] = _child_amounts(summation)
    out["credit_note"] = _is_credit_note(root)
    return out


def _child_amounts(block) -> set[float]:
    """Every amount directly inside an XML block, unreadable ones skipped."""
    amounts = set()
    for child in block:
        try:
            amounts.add(round(float((child.text or "").strip()), 2))
        except ValueError:
            pass
    return amounts


def _add_document_tax(out: dict, tax_totals: list, currency: str | None) -> None:
    """Set out["tax"], the VAT of the document, from its tax totals.

    A second tax total repeats the VAT in the accounting currency (BT-111): it is
    left out. When no currency tells them apart, the one that leads from the net
    to the total is the VAT, or their sum when there is one per rate. When none
    does, the closest one is kept and internal_check speaks. No readable tax total
    means no VAT (EN 16931, rule BR-CO-15).

    Example:
        net 100, total 120, tax totals 20 and 15 without a currency -> 20
        net 100, total 240, tax totals 20 and 15 without a currency -> 35, flagged
    """
    amounts = [amount for el in tax_totals if not (currency and el.get("currencyID", currency) != currency)
               for amount in _child_amounts([el])]
    out["tax"] = min((*amounts, sum(amounts)),
                     key=lambda tax: abs(out.get("basis", 0) + tax - out["grand"]))


def _ubl_totals(root) -> dict | None:
    """UBL LegalMonetaryTotal → the same {basis, tax, grand, due, totals, sums,
    credit_note} dict the CII path produces, so every downstream check works
    unchanged.

    Mapping (EN 16931 business terms):
      TaxExclusiveAmount → basis   (BT-109)
      TaxInclusiveAmount → grand   (BT-112, required — None without it)
      PayableAmount      → due     (BT-115)
      TaxTotal/TaxAmount → tax     (BT-110; document level = DIRECT child of
                                    the root — line-level TaxTotal lives under
                                    InvoiceLine and must not pollute the sum)
    """
    lmt = next((el for el in root.iter()
                if _local(el.tag) == "LegalMonetaryTotal"), None)
    if lmt is None:
        return None

    out: dict = {}
    for key, tag in (("basis", "TaxExclusiveAmount"),
                     ("grand", "TaxInclusiveAmount"),
                     ("due", "PayableAmount")):
        child = next((c for c in lmt if _local(c.tag) == tag), None)
        if child is not None and child.text:
            try:
                out[key] = float(child.text.strip())
            except ValueError:
                pass

    if "grand" not in out:
        return None  # without a grand total there is nothing to check
    # Document-level tax: the TaxTotal elements that are DIRECT children of the root.
    taxes = [amount for total in root if _local(total.tag) == "TaxTotal"
             for amount in total if _local(amount.tag) == "TaxAmount"]
    _add_document_tax(out, taxes, next((c.get("currencyID") for c in lmt if c.get("currencyID")), None))
    out.setdefault("due", out["grand"])
    out["totals"] = {round(out[k], 2) for k in ("grand", "due", "basis") if k in out}
    out["sums"] = _child_amounts(lmt) | _child_amounts(taxes)
    out["credit_note"] = _is_credit_note(root)
    return out
