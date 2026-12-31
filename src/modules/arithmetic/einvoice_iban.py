"""
The bank accounts of the e-invoice XML against those of the page.
"""

import re

from src.models import Flag
from src.modules.arithmetic.einvoice_xml import _UBL_ROOTS, _local, _xml_root
from src.modules.content import french_issuer
from src.modules.shared.iban import validate_iban_checksum, visible_ibans

# Payment-redirection is the most common invoice fraud: swap the visible bank
# account so payment goes to the fraudster. The embedded e-invoice XML carries
# the payee account (IBANID), and accounting software pays that one. So a page
# that prints accounts must print EVERY account of the XML: one shared account
# is not enough, the other may have been written before it. The page may print
# more accounts than the XML.
def _xml_ibans(xml_bytes: bytes | None) -> set[str]:
    """Checksum-valid PAYEE IBANs from the embedded XML, normalized to electronic
    form (no spaces, upper-case).

    Scoped to IBANID under `PayeePartyCreditorFinancialAccount` — the account the
    invoice is asking to be PAID TO. A `PayerPartyDebtorFinancialAccount` (the
    customer account debited under a SEPA direct-debit mandate) is a DIFFERENT
    account and is deliberately ignored: comparing it to the visible creditor
    IBAN would falsely flag legitimate direct-debit invoices. The tag name is
    stable across ZUGFeRD 1.0/2.x, Factur-X, XRechnung (all UN/CEFACT CII), so
    `_local` namespace-stripping keeps this version-agnostic.

    The mod-97 filter drops non-IBAN payloads that share the IBANID tag (e.g. a
    'FRDEBIT' SEPA-mandate id) and the length guard keeps a blank/placeholder
    IBANID from reaching the validator. Never raises: malformed/blocked XML,
    missing accounts, or bad IBANID text → empty set."""
    root = _xml_root(xml_bytes)
    if root is None:
        return set()

    out: set[str] = set()
    if _local(root.tag) in _UBL_ROOTS:
        # UBL: cac:PaymentMeans/cac:PayeeFinancialAccount/cbc:ID — the account
        # the invoice asks to be PAID TO (same semantics as the CII
        # PayeePartyCreditorFinancialAccount below).
        for acct in root.iter():
            if _local(acct.tag) != "PayeeFinancialAccount":
                continue
            for el in acct:
                if _local(el.tag) == "ID" and el.text:
                    cand = "".join(el.text.split()).upper()
                    if 15 <= len(cand) <= 34 and validate_iban_checksum(cand):
                        out.add(cand)
        return out

    for acct in root.iter():
        if _local(acct.tag) != "PayeePartyCreditorFinancialAccount":
            continue
        for el in acct.iter():
            if _local(el.tag) == "IBANID" and el.text:
                cand = "".join(el.text.split()).upper()
                if 15 <= len(cand) <= 34 and validate_iban_checksum(cand):
                    out.add(cand)
    return out


def _hidden_ibans(text: str, xml_ibans: set[str]) -> list[str]:
    """The accounts of the XML that the page does not print.

    Only the national part is looked for, in the text without its spaces and
    line breaks: an account cut over two lines, or written as a RIB, is printed.

    Example:
        >>> _hidden_ibans("RIB : 30006 00001 12345678901 89", {"FR7630006000011234567890189"})
        []
    """
    page = re.sub(r"[\W_]", "", text).upper()
    return sorted(iban for iban in xml_ibans if iban[4:] not in page)


def _is_french_seller(root) -> bool:
    """True when the XML gives the seller a French address and a French VAT number.

    Both, because a foreign company that sells in France has a French VAT number too.
    """
    seller = next((el for el in root.iter()
                   if _local(el.tag) in ("SellerTradeParty", "AccountingSupplierParty")), None)
    if seller is None:
        return False
    texts = [(_local(el.tag), "".join((el.text or "").split()).upper()) for el in seller.iter()]
    return (any(tag in ("CountryID", "IdentificationCode") and text == "FR" for tag, text in texts)
            and any(re.fullmatch(r"FR[0-9A-Z]{2}\d{9}", text) for _, text in texts))


def _check_hidden_foreign_iban(text: str, hidden: list[str], root) -> Flag | None:
    """The page prints no account, and the XML sends a French seller's money abroad.

    Same rule as content.check_foreign_iban for an account on the page, and as
    mild: honest companies bank abroad too. The XML names the seller, but few
    pages print both numbers that french_issuer wants.
    """
    abroad = [iban for iban in hidden if iban[:2] not in ("FR", "MC")]
    if not abroad or not (_is_french_seller(root) or french_issuer(text)):
        return None
    return Flag(
        severity="medium", code="ARITH_XML_HIDDEN_IBAN",     # asks for a check: scoring.CONTRADICTION_CODES
        message=("The embedded e-invoice data has a French company paid on a foreign account "
                 f"that the page does not show: {', '.join(abroad)}"),
        details={"iban": abroad[0], "country": abroad[0][:2]})


def check_iban(text: str, xml_bytes: bytes | None) -> Flag | None:
    """Check I — a page that prints an account must print every payee IBAN of the XML.

    An account counts as printed as an IBAN, or written another way (RIB, dots,
    two lines) when it is one of the XML's.
    `details["hidden_ibans"]` is set when only some accounts of the XML are
    missing: the page is then not the one that was redirected. A page that
    prints no account has nothing to compare: see _check_hidden_foreign_iban.
    """
    xml_ibans = _xml_ibans(xml_bytes)
    visible = visible_ibans(text)
    hidden = _hidden_ibans(text, xml_ibans)
    if not hidden or not text.strip():          # no text: a scan, its account cannot be read
        return None
    if not visible and len(hidden) == len(xml_ibans):
        return _check_hidden_foreign_iban(text, hidden, _xml_root(xml_bytes))
    details = {"visible_ibans": sorted(visible), "xml_ibans": sorted(xml_ibans)}
    message = ("The bank account (IBAN) shown on the page does not match the "
               "payment account in the document's embedded e-invoice data: "
               f"visible {sorted(visible)} vs machine-readable {sorted(xml_ibans)}. "
               "This is the signature of a payment-redirection edit.")
    if len(hidden) < len(xml_ibans):
        details["hidden_ibans"] = hidden
        message = ("The embedded e-invoice data names a payment account that the page "
                   f"does not show: {hidden}, next to the one it shows. Accounting "
                   "software pays the account of the data.")
    return Flag(
        # CRITICAL, not high: a lone high-severity flag scores 92/GENUINE under
        # the -4.0-nat prior, so this — the signature of a payment-redirection
        # edit — was reported as a legitimate document. This is a CONTRADICTION
        # between two layers of the same file, not a heuristic. Still SOFT:
        # legitimate factoring/assignment-of-receivables invoices can show a
        # third party's account, so it must land in REVIEW ("verify this")
        # rather than veto the document outright.
        severity="critical", code="ARITH_IBAN_MISMATCH", message=message, details=details)
