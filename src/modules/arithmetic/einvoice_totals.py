"""
The totals of the e-invoice XML against themselves and against the page, and the kind of document it declares.
"""

import re

from src.models import Flag

# Rounding slack for every equality: printed HT/VAT/TTC are cent-rounded, so the
# identity should hold to the cent with ±1–2c for per-line-vs-total VAT rounding.
# A single calibrated constant; widened only if a LEGIT invoice needs it.
TOLERANCE = 0.02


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
