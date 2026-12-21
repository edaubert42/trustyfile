"""
Arithmetic consistency detector (module: arithmetic).

Catches e-invoices whose numbers contradict each other — a forger who edited one
value (the total) but not the dependent ones. Two checks on the embedded
Factur-X / ZUGFeRD / XRechnung XML:

  X-internal  the XML's own identity     basis + tax ≈ grand
  X-cross     visible-vs-machine          the prominent visible total ∈ {grand, due, basis}

Both are SOFT in v1 (deterministic, but withheld from HARD until the multi-total
mapping is corpus-proven — see the design spec, docs/superpowers/specs/
2026-07-09-arithmetic-consistency-design.md). On such an invoice the visible
identity (HT + VAT = TTC) is not checked: the visible net can be the goods total
before a charge or a deposit, and only the XML carries the true basis. Without
XML there is nothing better, so invoice_sums.py checks the printed sums, and
skips the invoice as soon as a charge or an unexplained amount shows up. Never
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
# DRY: the visual-row reader proven in the payslip module, the FR/anglo money
# parser proven in the overlay module, the e-invoice-attachment recogniser
# proven in the structure module, and the local mod-97 IBAN validator proven in
# the content module.
from src.modules.invoice_sums import check_invoice_sums
from src.modules.overlay import CURRENCY_WORDS
from src.modules.payslip import visual_lines
from src.modules.span_conflict import money_value
from src.modules.structure import is_einvoice_attachment
from src.modules.content import IBAN_LENGTHS, validate_iban_checksum
from src.modules.bank_statement import check_bank_statement

logger = logging.getLogger(__name__)

# Rounding slack for every equality: printed HT/VAT/TTC are cent-rounded, so the
# identity should hold to the cent with ±1–2c for per-line-vs-total VAT rounding.
# A single calibrated constant; widened only if a LEGIT invoice needs it.
TOLERANCE = 0.02

# --- Grand-total anchors (lower-cased; matched as substrings of a text line) ----
# We deliberately do NOT re-derive the totals-block identity (HT + VAT = TTC) from
# the visible text: that check false-positives on legitimate invoices carrying a
# document-level charge (shipping/handling) or deduction (prepaid deposit,
# "net a payer") between the subtotal and the total, because the visible
# "subtotal/net" is the pre-charge goods total, not the taxable base. Only the
# XML carries the true post-charge TaxBasisTotalAmount, so the internal identity
# is checked THERE (charge-robust). Here we extract just the prominent visible
# total, used ONLY for the XML cross-check (set membership, which tolerates the
# deposit case). See the design spec's "Deferred" note (VAT-rate consistency is
# the charge-immune way to revive a visible-text check later).
_GRAND_ANCHORS = (
    "total ttc", "montant ttc", "total \u00e0 payer", "total a payer", "net \u00e0 payer",
    "net a payer", "amount due", "grand total", "gesamtbetrag", "bruttobetrag",
    "total", "montant total",
)

# A line that carries one of these NET/subtotal markers is NOT the grand total,
# even if it also contains the greedy bare "total" anchor ("Total HT",
# "Sous-total", "Nettobetrag"). Disqualifying them keeps the grand-total
# extraction from collapsing to "ambiguous" on every invoice that shows a
# subtotal line alongside the total.
_NOT_GRAND_MARKERS = (
    "total ht", "montant ht", "sous-total", "sous total", "subtotal",
    "net amount", "nettobetrag", "zwischensumme",
    # German document-level charge / allowance sums ("Gesamtbetrag der
    # Zuschläge"): they start with the grand-total word but are not the total.
    "zuschläge", "abschläge",
)


def _label_re(label: str) -> re.Pattern:
    """Pattern finding `label` whatever the space between its words.

    Some generators space words so widely that a visual row reads
    "Gesamtbetrag   der   Zuschläge": a plain substring test would miss it.

    Example:
        >>> bool(_label_re("total ttc").search("TOTAL   TTC   120,00"))
        True
    """
    return re.compile(r"\s+".join(re.escape(w) for w in label.split()), re.I)


_GRAND_RES = tuple(_label_re(a) for a in _GRAND_ANCHORS)
# The two anchors that say nothing about WHICH total. They are trusted only
# when the label says no more than that: "Total remise" (the
# discounts) and "TVA totale" (the VAT sum) are not the grand total.
_BARE_ANCHORS = ("total", "montant total")
_BARE_RES = tuple(_label_re(a) for a in _BARE_ANCHORS)
_SPECIFIC_RES = tuple(_label_re(a) for a in _GRAND_ANCHORS if a not in _BARE_ANCHORS)
# Words a bare anchor may carry and still name the grand total ("Total général
# TTC", "Total de la facture"). Any other word means another total.
_TAX_INCLUDED_WORDS = frozenset({
    "ttc", "with", "incl", "inc", "inkl", "including", "included",
    "compris", "comprise", "comprises", "inclus", "incluse", "incluses",
})
# These name another sum (the VAT, the net) unless the label also says "tax
# included": "Total net TTC" is the grand total, "Total net" is not.
_TAX_OR_NET_WORDS = frozenset({"tax", "taxes", "vat", "tva", "mwst", "net"})
_TOTAL_LABEL_WORDS = CURRENCY_WORDS | _TAX_INCLUDED_WORDS | _TAX_OR_NET_WORDS | {
    "en", "de", "la", "général", "general", "amount", "facture", "invoice",
    "toutes", "due", "dû", "à", "a", "régler", "regler", "payable",
}
# "T.T.C." is "TTC", not three one-letter words.
_DOTTED_TTC_RE = re.compile(r"\bT\.\s?T\.\s?C\b", re.I)
_NOT_GRAND_RES = tuple(_label_re(m) for m in _NOT_GRAND_MARKERS)
# Sums the bare "total" anchor also matches, each with the words that turn it
# back into the grand total: "Total TVA" / "Total TVA comprise", "Total remise" /
# "Total remise déduite". Read as a second total, they would make every invoice
# that prints them ambiguous, forged ones included.
_OTHER_SUMS = (
    (frozenset({"tva", "vat", "mwst", "tax", "taxes", "ht"}), _TAX_INCLUDED_WORDS),
    (frozenset({"remise", "remises", "rabais", "ristourne", "ristournes", "escompte",
                "escomptes", "discount", "discounts"}),
     frozenset({"déduit", "déduite", "déduites", "après", "after", "less"})),
)
# Written after an amount, these qualify it: "Total 3 000,00 EUR HT". Any other
# word is the next label.
_AFTER_AMOUNT_WORDS = CURRENCY_WORDS | {"ht", "ttc"}

# A monetary amount inside a line ("1 200,00", "104.90", "1.200,00"). Same
# anchored shape as overlay._AMOUNT_RE (rejects date fragments via the trailing
# lookahead), tolerant of NBSP/narrow-NBSP thousands separators. A rate
# ("TVA 20,00 %") is not an amount.
_LINE_AMOUNT_RE = re.compile("(?<!\\d)\\d[\\d\\s.,]*[.,]\\d{2}(?![.,]?\\d|\\s*%)")


# What payslip.visual_lines puts between two columns of the same visual row.
_COLUMN_GAP = "   "
# A minus sign glued to the amount: "-120,00", "-€120.00" (hyphen, true minus,
# en dash). A detached one ("Total TTC - 120,00") is a separator, not a sign.
_MINUS_BEFORE_RE = re.compile("[-\u2212\u2013][\u20ac$\u00a3]?$")
# Same, written after the amount as some German software does: "120,00-".
_MINUS_AFTER_RE = re.compile("[-\u2212\u2013](?!\\s?\\d)")


def _signed_amount(cell: str) -> float | None:
    """First amount of one table cell, with its minus sign, or None.

    Example:
        >>> _signed_amount("-233,47 €"), _signed_amount("8,79-")
        (-233.47, -8.79)
    """
    m = _LINE_AMOUNT_RE.search(cell)
    value = money_value(m.group(0)) if m else None
    if value is None:
        return None
    negative = (_MINUS_BEFORE_RE.search(cell[:m.start()])
                or _MINUS_AFTER_RE.match(cell, m.end()))
    return round(-value if negative else value, 2)


def _amount_after_label(remainder: str) -> float | None:
    """The one amount belonging to a label, given the rest of its row, or None.

    A visual row can run through several table columns, so the row is read cell
    by cell and dropped (None) whenever the amount could be something else.

    Examples:
        >>> _amount_after_label(" :   3 600,00 EUR")
        3600.0
        >>> _amount_after_label("   3 600,00   dont TVA   600,00")  # next label: stop
        3600.0
        >>> _amount_after_label("   100,00   20,00   120,00") is None  # net, VAT, gross
        True
        >>> _amount_after_label("   3   600,00") is None  # 3 600,00, or 3 items?
        True
    """
    cells = remainder.split(_COLUMN_GAP)
    values = set()
    for i, cell in enumerate(cells):
        words = re.findall(r"[^\W\d_]+", cell)
        # The first cell is the end of the label itself ("Total TTC en euros").
        if i > 0 and any(w.casefold() not in CURRENCY_WORDS for w in words):
            break  # another column's label: what follows belongs to it
        value = _signed_amount(cell)
        if value is None:
            continue
        if (i > 0 and re.match(r"\d{3}(?!\d)", cell)
                and re.search(r"(?<!\d)\d{1,3}$", cells[i - 1])):
            return None  # maybe one number cut at its thousands separator
        values.add(value)
    return values.pop() if len(values) == 1 else None


def _is_plain_total_label(row: str) -> bool:
    """True when a table row's label can be trusted to name the grand total.

    Examples:
        >>> _is_plain_total_label("Total   3 600,00 EUR")
        True
        >>> _is_plain_total_label("Total général T.T.C.   3 600,00")
        True
        >>> _is_plain_total_label("Total remise TTC   50,00")
        False
        >>> _is_plain_total_label("TVA totale   600,00")
        False
    """
    row = _DOTTED_TTC_RE.sub("TTC", row)
    if _names_amount_to_pay(row):
        return True
    for match in (a.search(row) for a in _BARE_RES):
        if not match:
            continue
        # Only the anchor's own table cell is its label.
        before = row[:match.start()].split(_COLUMN_GAP)[-1]
        after = row[match.end():].split(_COLUMN_GAP)[0]
        words = {w.casefold() for w in re.findall(r"[^\W\d_]+", f"{before} {after}")}
        if not words <= _TOTAL_LABEL_WORDS:
            continue  # "Total remise", "TVA totale": another total
        if words & _TAX_OR_NET_WORDS and not words & _TAX_INCLUDED_WORDS:
            continue  # "Total facture TVA", "Total net"
        return True
    return False


def _label_segments(row: str) -> list[str]:
    """Cut a line into one piece per label and its amount.

    One line can carry several totals side by side. Read as a whole, only one
    of them would count, and a net total or a discount would hide the grand
    total. A new piece starts at the first word after an amount.

    Examples:
        >>> _label_segments("Total HT : 3 000,00   Total TTC : 3 600,00")
        ['Total HT : 3 000,00', 'Total TTC : 3 600,00']
        >>> _label_segments("Gesamtbetrag   der   Abschläge   12,00 EUR")
        ['Gesamtbetrag   der   Abschläge   12,00 EUR']
    """
    amount_ends = [m.end() for m in _LINE_AMOUNT_RE.finditer(row)]
    pieces, start, read = [], 0, 0         # `read`: amounts already in a piece
    for word in re.finditer(r"[^\W\d_]+", row):
        if word.group().casefold() in _AFTER_AMOUNT_WORDS:
            continue
        if read < len(amount_ends) and amount_ends[read] <= word.start():
            pieces.append(row[start:word.start()].strip())
            start = word.start()
            while read < len(amount_ends) and amount_ends[read] <= start:
                read += 1
    return [*pieces, row[start:].strip()]


def _names_amount_to_pay(row: str) -> bool:
    """True when the label says WHICH total it is: "Total TTC", "Net à payer"."""
    return any(a.search(_DOTTED_TTC_RE.sub("TTC", row)) for a in _SPECIFIC_RES)


def _names_another_sum(piece: str) -> bool:
    """True for the label of a net, VAT, discount or allowance sum.

    Examples:
        >>> _names_another_sum("Montant total de la TVA : 600,00")
        True
        >>> _names_another_sum("Total TVA comprise : 3 600,00")
        False
        >>> _names_another_sum("Total remise déduite : 3 600,00")
        False
    """
    if any(m.search(piece) for m in _NOT_GRAND_RES):
        return True
    if _names_amount_to_pay(piece):
        return False
    words = {w.casefold() for w in re.findall(r"[^\W\d_]+", _DOTTED_TTC_RE.sub("TTC", piece))}
    return any(words & names and not words & exceptions for names, exceptions in _OTHER_SUMS)


def _grand_total_candidates(text: str, accepts=None) -> set:
    """Distinct amounts carrying a grand-total label (the value sits to the right
    of its label). `accepts` = a stricter test the label must also pass
    (_is_plain_total_label, _names_amount_to_pay)."""
    out = set()
    for piece in (p for line in (text or "").splitlines() for p in _label_segments(line)):
        ends = [m.end() for m in (a.search(piece) for a in _GRAND_RES) if m]
        if not ends or _names_another_sum(piece) or (accepts and not accepts(piece)):
            continue
        value = _amount_after_label(piece[max(ends):])
        if value is not None:
            out.add(value)
    return out


def find_visible_grand_total(text: str):
    """The unambiguous visible grand total (TTC / amount due), or None.

    None when no grand-total label is found OR when grand-labeled lines disagree
    (ambiguous) -- in both cases the XML cross-check must stay silent rather than
    guess. Used only to feed the cross-check.

    Examples:
        >>> find_visible_grand_total("Total HT 100,00\\nTVA 20,00\\nTotal TTC 120,00")
        120.0
    """
    cands = _grand_total_candidates(text)
    return next(iter(cands)) if len(cands) == 1 else None


def read_visible_total(file_path: str, text: str,
                       totals: dict | None = None) -> tuple[float | None, bool]:
    """The visible grand total to compare with the XML, and whether to doubt it.

    Invoices often print "TOTAL TTC :" and its value in two table columns.
    PyMuPDF's plain text puts each cell on its own line, so the label has no
    amount next to it; the visual rows put the two back together. Both readings
    are used: the plain text also reads files whose rows cannot be rebuilt
    (rotated pages, for instance).

    A page can print several totals, one of them forged, or one of them an
    honest section sum. Against the XML (`totals`), three outcomes:

      every total agrees          -> (total, False): confirmed
      the only total disagrees    -> (total, False): contradicted
      some agree, some do not     -> (None, True): doubt, nothing is concluded

    In a doubt, one case is still a contradiction: the plain text shows a label
    that can only be the amount to pay ("Total TTC"), and it disagrees.

    Returns:
        (total, doubt). `total` is None when nothing was read or in a doubt.
        `doubt` = the page contradicts itself: no other match, the IBAN's for
        instance, may then count in the document's favour.

    Example:
        Cells "TOTAL TTC :" (x=300) and "3 600,00 EUR" (x=480) on the same
        baseline -> (3600.0, False), where the plain text alone reads nothing.
    """
    def contradicts(value: float) -> bool:
        return cross_check(value, totals) is not None

    rows = "\n".join(visual_lines(file_path) or [])
    inline = _grand_total_candidates(text)
    every = inline | _grand_total_candidates(rows)
    # The totals to trust: those whose label names the grand total, else any
    # inline one ("Total commande : 120,00").
    named = (_grand_total_candidates(text, _is_plain_total_label)
             | _grand_total_candidates(rows, _is_plain_total_label)) or inline

    wrong = {value for value in every if contradicts(value)}
    if not wrong:
        return next(iter(named), None), False
    if wrong == every and len(named) == 1:
        return next(iter(named)), False
    to_pay = _grand_total_candidates(text, _names_amount_to_pay)
    if len(to_pay) == 1 and inline <= wrong:
        return next(iter(to_pay)), False
    return None, True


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
    "tax": "TaxTotalAmount",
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
                name = doc.embfile_info(i).get("filename", "")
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
    {basis, tax, grand, due, totals, credit_note} (floats; `totals` = the
    membership set for the cross-check; `credit_note` = bool). None if the XML is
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
    out.setdefault("due", out["grand"])
    # Membership set for the cross-check: every legitimate "total" a document
    # might display prominently (grand, amount-due, net basis).
    out["totals"] = {round(out[k], 2) for k in ("grand", "due", "basis") if k in out}
    out["credit_note"] = _is_credit_note(root)
    return out


def _ubl_totals(root) -> dict | None:
    """UBL LegalMonetaryTotal → the same {basis, tax, grand, due, totals,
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

    # Document-level tax: TaxTotal elements that are DIRECT children of the
    # root. UBL allows a second TaxTotal in the accounting currency (BT-111);
    # summing currencies would corrupt the identity, so when several document
    # TaxTotals exist we keep only amounts in the LegalMonetaryTotal currency.
    lmt_currency = next((c.get("currencyID") for c in lmt if c.get("currencyID")), None)
    tax_amounts: list[float] = []
    for tt in root:
        if _local(tt.tag) != "TaxTotal":
            continue
        ta = next((c for c in tt if _local(c.tag) == "TaxAmount"), None)
        if ta is None or not ta.text:
            continue
        if lmt_currency and ta.get("currencyID") and ta.get("currencyID") != lmt_currency:
            continue  # accounting-currency duplicate (BT-111), not the doc tax
        try:
            tax_amounts.append(float(ta.text.strip()))
        except ValueError:
            pass

    # FP-safety guard: when currencyID is absent/ambiguous, the dedup above
    # cannot tell a genuine BT-111 duplicate from a second, independent
    # document-level TaxTotal -- more than one can survive. Summing them
    # would fabricate an inflated tax and trip a false
    # ARITH_XML_INTERNAL_INCONSISTENT on a legit invoice. Only commit `tax`
    # when the surviving amounts are unambiguous: exactly one TaxTotal, or
    # several that all agree on the same amount (harmless duplicates).
    # Otherwise leave `tax` unset so internal_check silently skips --
    # cross_check (grand/due/basis) is computed separately and unaffected.
    distinct_amounts = {round(a, 2) for a in tax_amounts}
    if len(distinct_amounts) == 1:
        out["tax"] = tax_amounts[0]

    if "grand" not in out:
        return None  # without a grand total there is nothing to check
    out.setdefault("due", out["grand"])
    out["totals"] = {round(out[k], 2) for k in ("grand", "due", "basis") if k in out}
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


# =============================================================================
# Check I — IBAN cross-check (visible payment account vs embedded XML)
# =============================================================================
# Payment-redirection is the most common invoice fraud: swap the visible bank
# account so payment goes to the fraudster. The embedded e-invoice XML carries
# the real payee account (IBANID); if the human-visible IBAN shares NOTHING with
# the machine-readable one, the visible layer was almost certainly redirected.
# Compared by SET DISJOINTNESS (not inequality): a legit multi-account invoice
# still shows the XML account among its visible IBANs, so it overlaps and clears.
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


# An IBAN in running text: 2 letters + 2 check digits + 11–30 alphanumerics,
# optionally grouped with single regular (U+0020) or no-break (U+00A0) spaces —
# the two separators PDF text extraction actually emits. Purpose-built for the
# cross-check rather than reusing content.extract_iban, which misses IBANs with
# LETTERS in the national part (e.g. UK, some FR) unless directly labelled
# "IBAN:" — a gap that would falsely read a legit matching account as absent.
# The mod-97 check filters the broad match down to genuine IBANs.
_IBAN_TEXT_RE = re.compile(r"\b([A-Z]{2}\d{2}(?:[  ]?[A-Z0-9]){11,30})\b", re.I)


# ISO 13616 registry, shared with content.extract_iban.
_IBAN_LENGTHS = IBAN_LENGTHS


def _visible_ibans(text: str) -> set[str]:
    """Checksum-valid IBANs found in the visible text, normalized to electronic
    form. Requiring mod-97 validity keeps the broad regex from admitting random
    alphanumeric runs; a fraudster's *invalid* replacement IBAN is caught by the
    standalone IBAN-checksum check, not here.

    The regex's greedy repetition can run past the IBAN's true end into
    adjoining prose that happens to be alphanumeric under re.I (e.g. a same-line
    "...013000 merci" reads as "...013000MERCI" once whitespace is stripped, and
    that no longer checksum-validates). A brute-force retry across every trim
    length (34 down to 15) used to "fix" this — but that is up to ~20 mod-97
    attempts per regex match, and coincidental collisions are common enough on
    ordinary reference numbers / VAT / SIRET strings to fabricate fake IBANs out
    of plain prose (2026-07-12 review regression: "AB123456789012345 pour votre
    commande" fabricated a fake "AB123456789012345POURVO"), producing false
    ARITH_IBAN_MISMATCH flags on legitimate invoices.

    Instead, each candidate is truncated to its OWN country's CANONICAL ISO
    13616 length (_IBAN_LENGTHS) and checksum-validated EXACTLY ONCE. This
    still recovers the true IBAN when the regex over-captured trailing prose
    (truncating to the known-correct length, not searching for whichever
    length happens to validate), while a country absent from the registry, or
    a capture shorter than its canonical length, is skipped outright — never
    treated as an IBAN (fail-safe)."""
    out: set[str] = set()
    for m in _IBAN_TEXT_RE.finditer(text or ""):
        cand = "".join(m.group(1).split()).upper()
        expected_len = _IBAN_LENGTHS.get(cand[:2])
        if expected_len is None or len(cand) < expected_len:
            continue  # unknown country, or too short to be that country's IBAN
        cand = cand[:expected_len]
        if validate_iban_checksum(cand):
            out.add(cand)
    return out


def check_iban(text: str, xml_bytes: bytes | None) -> Flag | None:
    """Check I — the visible payment IBAN(s) must overlap the XML payee IBAN(s).

    Runs only when both the visible text and the XML carry at least one IBAN.
    Flags ARITH_IBAN_MISMATCH only when the two sets are fully DISJOINT — none of
    the accounts shown to the human appear in the machine-readable payment data.
    """
    xml_ibans = _xml_ibans(xml_bytes)
    if not xml_ibans:
        return None
    visible = _visible_ibans(text)
    if not visible:
        return None
    if not visible.isdisjoint(xml_ibans):
        return None                          # the real account still appears → clear
    return Flag(
        # CRITICAL, not high: a lone high-severity flag scores 92/GENUINE under
        # the -4.0-nat prior, so this — the signature of a payment-redirection
        # edit — was reported as a legitimate document. This is a CONTRADICTION
        # between two layers of the same file (fully disjoint IBAN sets), not a
        # heuristic. Still SOFT: legitimate factoring/assignment-of-receivables
        # invoices can show a third party's account, so it must land in REVIEW
        # ("verify this") rather than veto the document outright.
        severity="critical",
        code="ARITH_IBAN_MISMATCH",
        message=("The bank account (IBAN) shown on the page does not match the "
                 "payment account in the document's embedded e-invoice data: "
                 f"visible {sorted(visible)} vs machine-readable {sorted(xml_ibans)}. "
                 "This is the signature of a payment-redirection edit."),
        details={"visible_ibans": sorted(visible), "xml_ibans": sorted(xml_ibans)},
    )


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
            # (the visible-text identity check was removed, see _GRAND_ANCHORS).
            try:
                visible_grand, doubt = read_visible_total(
                    pdf_data.file_path, text, totals)
            except Exception as exc:
                logger.warning("arithmetic: visible-total extraction failed: %s", exc)
                confidence = min(confidence, 0.5)
            fi = internal_check(totals)
            if fi is not None:
                flags.append(fi)
            fc = cross_check(visible_grand, totals)
            if fc is not None:
                flags.append(fc)
        fib = check_iban(text, xml_bytes)
        if fib is not None:
            checked_anything = True
            flags.append(fib)

        # Positive signal (GENUINE direction in the evidence ledger): the
        # machine-readable XML agrees with what the human sees. Requires
        # (a) an internally consistent XML, (b) no failed check and no doubt
        # about the visible total, and
        # (c) at least ONE successful CROSS-LAYER match — visible total in
        # the XML totals set, or visible IBAN ∩ XML payee IBAN. XML alone
        # proves nothing about the visible layer, so it earns nothing.
        if totals is not None and not doubt and fi is None and fc is None and fib is None:
            cross_matched = visible_grand is not None
            visible_i = _visible_ibans(text)
            xml_i = _xml_ibans(xml_bytes)
            iban_matched = bool(visible_i and xml_i
                                and not visible_i.isdisjoint(xml_i))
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

    # Bank statements: the pages are read again only when a "debit" is printed.
    if re.search(r"d[ée]bit", text, re.I):
        statement_flags = check_bank_statement(pdf_data.file_path)
        checked_anything = checked_anything or bool(statement_flags)
        flags.extend(statement_flags)

    # The sums printed on the page, when no XML says better.
    if not xml_present:
        sums = check_invoice_sums(pdf_data.file_path, pdf_data.page_count)
        checked_anything = checked_anything or bool(sums)
        flags.extend(sums)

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
