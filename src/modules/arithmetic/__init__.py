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
"""
import logging
import re

import fitz
# SECURITY: the XML we parse comes from an untrusted, potentially adversarial
# uploaded document. Python's stdlib xml.etree is vulnerable to XXE (external
# entity → local-file exfiltration / SSRF, which would also break this project's
# "never contact a service / never leak the document" guarantee) and to
# billion-laughs entity-expansion DoS. defusedxml.fromstring forbids entity
# definitions and external references, defeating both. Never parse this XML with
# a non-defused parser.
from defusedxml.ElementTree import fromstring as _xml_fromstring

from src.models import Flag, ModuleResult
# DRY: the e-invoice-attachment recogniser proven in the structure module, and
# the local mod-97 IBAN validator proven in the content module.
from src.modules.content import french_issuer
from src.modules.invoice.columns import check_invoice_columns
from src.modules.invoice.checks import check_invoice_sums
from src.modules.shared.pdf_objects import attachment_info
from src.modules.structure.attachments import is_einvoice_attachment
from src.modules.shared.iban import validate_iban_checksum, visible_ibans
from src.modules.arithmetic.bank_statement import check_bank_statement
from src.modules.shared.visible_total import read_visible_total

logger = logging.getLogger(__name__)

# Rounding slack for every equality: printed HT/VAT/TTC are cent-rounded, so the
# identity should hold to the cent with ±1–2c for per-line-vs-total VAT rounding.
# A single calibrated constant; widened only if a LEGIT invoice needs it.
TOLERANCE = 0.02


# =============================================================================
# Check X — embedded e-invoice XML
# =============================================================================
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


def internal_check(totals: dict | None) -> Flag | None:
    """X-internal — verify the XML's OWN identity basis + tax ≈ grand.

    Skips (returns None) unless basis, tax and grand are all present. Flags
    ARITH_XML_INTERNAL_INCONSISTENT when the identity is violated beyond
    TOLERANCE.
    """
    if not totals or any(k not in totals for k in ("basis", "tax", "grand")):
        return None
    delta = (totals["basis"] + totals["tax"]) - totals["grand"]
    if abs(delta) <= TOLERANCE:
        return None
    return Flag(
        severity="high",
        code="ARITH_XML_INTERNAL_INCONSISTENT",
        message=(f"The embedded e-invoice XML does not add up: basis "
                 f"{totals['basis']:,.2f} + tax {totals['tax']:,.2f} = "
                 f"{totals['basis'] + totals['tax']:,.2f}, but its grand total "
                 f"is {totals['grand']:,.2f} (a discrepancy of {delta:+,.2f})."),
        details={"basis": totals["basis"], "tax": totals["tax"],
                 "grand": totals["grand"], "delta": round(delta, 2)},
    )


def cross_check(visible_total: float | None, totals: dict | None) -> Flag | None:
    """X-cross — the visible total must equal at least ONE legitimate XML total.

    Skips (None) unless both a visible total and an XML total set are available.
    Flags ARITH_XML_VISIBLE_MISMATCH only when the visible total matches NONE of
    the XML totals within TOLERANCE — the deposit/DuePayable guard: a prepaid
    invoice legitimately displays the amount due (≠ grand total), and that value
    is in the set, so it clears.

    Signs count, except on a credit note: its XML states the amount credited as
    a positive number, while the page usually prints it with a minus sign.
    """
    if visible_total is None or not totals or not totals.get("totals"):
        return None
    if any(abs(visible_total - t) <= TOLERANCE for t in totals["totals"]):
        return None
    if totals.get("credit_note") and any(
            abs(abs(visible_total) - abs(t)) <= TOLERANCE for t in totals["totals"]):
        return None
    return Flag(
        # CRITICAL, not high — see ARITH_IBAN_MISMATCH. The printed total
        # matching NO total in the file's own machine-readable XML is a
        # cross-layer contradiction; the deposit/DuePayable guard above already
        # clears the legitimate "amount due ≠ grand total" case.
        severity="critical",
        code="ARITH_XML_VISIBLE_MISMATCH",
        message=(f"The total printed on the page ({visible_total:,.2f}) does not "
                 f"match any total in the embedded e-invoice XML "
                 f"({', '.join(f'{t:,.2f}' for t in sorted(totals['totals']))}). "
                 "The visible and machine-readable amounts disagree."),
        details={"visible": round(visible_total, 2),
                 "xml_totals": sorted(totals["totals"])},
    )


_CURRENCY = r"(?:€|\$|£|(?:EUR|euros?|CHF|USD|GBP)(?![a-z]))"
# An amount due is rounded to 5 centimes, to the euro or to the krona, not more.
_MAX_ROUNDING = 1.0


def _prints(amount: float, text: str) -> bool:
    """True when the text holds this amount, whatever separates its thousands.

    Zero cents may be left out next to a currency or a dash.

    Example:
        >>> [_prints(4800, text) for text in ("4 800,00", "EUR 4'800", "4.800 €", "4800,-")]
        [True, True, True, True]
        >>> [_prints(4800, text) for text in ("réf. 4800", "14 800,00", "48,00")]
        [False, False, False]
    """
    whole, cents = f"{abs(amount):,.2f}".split(".")
    number = whole.replace(",", r"[\s.,'’]?")
    forms = rf"{number}[.,]{cents}(?!\d)"
    if cents == "00":
        forms += rf"|{number}(?:[.,][-–—]|\s?{_CURRENCY})|{_CURRENCY}\s?{number}(?![.,]?\d)"
    return bool(re.search(rf"(?<!\d)(?<!\d[.,])(?:{forms})", text, re.I))     # "Net ....4 800,00" is printed


def check_due(text: str, totals: dict) -> Flag | None:
    """The XML asks for more than its own total, and the page does not say so.

    Honest invoices add an earlier balance: they print the amount to pay. A page
    that prints neither the total nor the net of the XML is not compared: it
    cannot be read, or the XML is that of another invoice.
    """
    due, grand = totals["due"], totals["grand"]
    if due <= max(grand, 0) + _MAX_ROUNDING or _prints(due, text):
        return None
    if not any(_prints(totals[key], text) for key in ("grand", "basis") if key in totals):
        return None
    return Flag(
        severity="critical", code="ARITH_XML_VISIBLE_MISMATCH",      # soft, see cross_check
        message=(f"The embedded e-invoice XML asks for {due:,.2f}, more than its own total "
                 f"({grand:,.2f}), and the page does not show that amount."),
        details={"due": due, "grand": grand})


# "Avoir" is a credit note, unless a word next to it makes it the verb "to have":
# "sans avoir", "merci d'avoir", "avoir lieu", "avoir réglé", "avoir 30 jours".
_VERB_BEFORE = "".join(rf"(?<!\b{word})" for word in (
    "sans |après |apres |pour |afin d.|réserve d.|droit d.|merci d.|merci de l.|remercie d.|remercions d.|nous |vous |"
    "doit |doivent |devez |devons |peut |peuvent |pouvez |pourrait |devrait |faut |saurait |déclare |reconnaît |"
    "reconnait |pensez |souhaite |souhaitez |souhaitent |souhaitons |voulez |désirez ").split("|"))
_VERB_AFTER = (r"(?![ \t]+(?:(?:lieu|acc[èe]s|besoin|confiance|recours|bien|d[ée]j[àa]|toujours|plusieurs|une?|des|les?|la|l['’]\w+"
               r"|votre|vos|notre|nos|plus|davantage|de (?:plus|amples|nouvelles|vos|nos)|d['’](?:amples|autres|informations)"
               r"|(?!du\b)[^\W\d]+(?:ée?s?|is?|us?|it))\b|\d+ (?:jours|mois|ans)\b))")
# How a page says that it is no invoice to pay. "Crédit" alone is also a bank or a card.
_CREDIT_NOTE_WORDS = re.compile(
    r"^\W*(?-i:Avoir|AVOIR)s?\b(?![ \t]+(?:lieu|acc[èe]s|confiance)\b)"
    rf"|{_VERB_BEFORE}\bavoirs?\b{_VERB_AFTER}"
    r"|\bnotes? (?:de )?cr[ée]dit|\bnotas? (?:di|de) cr[ée]dito"
    r"|\b[ck]redit[ -]?(?:not|memo|invoice|advice|fa[ck]t)|\bcr[ée]dit[ée]e?s?\b|\bcredited\b|\brefund|\brembours"
    r"|\bfactur\w* (?:de cr[ée]dit|rectifi|correcti|annul)|\bannul\w*(?: et remplace)?(?: de)?(?: la| votre| notre)? facture"
    r"|gutschrift|\bstorn|korrektur|erstattung", re.I | re.M)
_INVOICE_TITLE = re.compile(
    r"^\W*(?:tax |commercial )?(?:facture|invoice|rechnung)\b(?: [àa] (?:payer|r[ée]gler))?[ \t]*(?:$|[:#]|n[°ºor.]|num|\S*\d)", re.I | re.M)


def _hides_a_credit_note(text: str, totals: dict, visible_total: float | None) -> bool:
    """True when the XML is a credit note and nothing on the page says so, not even a minus sign."""
    return bool(totals["credit_note"] and (visible_total or 0) >= 0 and not _CREDIT_NOTE_WORDS.search(text))


def check_document_type(text: str, totals: dict, visible_total: float | None) -> Flag | None:
    """The XML declares a credit note, the page is an invoice with a positive total.

    Example:
        TypeCode 381, page "FACTURE N° F-118 ... Total TTC 1 200,00"
        -> Flag(high, ARITH_XML_DOC_TYPE_MISMATCH)
    """
    if (visible_total is None or not _INVOICE_TITLE.search(text)
            or not _hides_a_credit_note(text, totals, visible_total)):
        return None
    return Flag(
        severity="high", code="ARITH_XML_DOC_TYPE_MISMATCH",     # asks for a check: scoring.CONTRADICTION_CODES
        message=("The embedded e-invoice XML declares a credit note, but the page is an invoice "
                 f"with a total of {visible_total:,.2f} to pay."),
        details={"visible": visible_total})


def _xml_says_the_same(flag: Flag, totals: dict | None) -> bool:
    """True when the XML states every sum of a finding of check_invoice_sums.

    A charge or a discount then separates them, that the page words in a way we
    do not read: the XML gives its true basis, and internal_check adds it up.
    """
    printed = [flag.details[key] for key in ("lines", "net", "vat", "gross") if key in flag.details]
    return totals is not None and all(
        any(abs(value - abs(known)) < 0.005 for known in totals["sums"]) for value in printed)


# =============================================================================
# Check I — IBAN cross-check (visible payment account vs embedded XML)
# =============================================================================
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


# =============================================================================
# PUBLIC ENTRY POINT
# =============================================================================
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
