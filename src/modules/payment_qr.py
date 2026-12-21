"""
The payment QR code of an invoice, checked against the page (issue #131).

European invoices often print a QR code that a banking app reads to prepare the
transfer (standard EPC069-12, "Girocode"). Its content is plain text, one field
per line:

    BCD                              always
    002                              version, 001 or 002
    1                                character set
    SCT                              always: SEPA credit transfer
    BNPAFRPPXXX                      BIC, may be empty
    ATELIER NOVALIS SAS              who is paid
    FR7630006000011234567890189      the account
    EUR1200.00                       the amount, may be empty

Whoever changes the account or the total printed on the page seldom makes a new
QR code: the two then contradict each other.

Only a clear contradiction counts: the account or the amount of the code is
printed NOWHERE in the document. An invoice may honestly print several accounts,
or a total next to the smaller amount left to pay, which the code asks for.
"""

import re
from decimal import Decimal
from typing import NamedTuple

from src.models import Flag
from src.modules.iban import IBAN_LENGTHS, validate_iban_checksum, visible_ibans, without_ibans

_AMOUNT_FIELD = re.compile(r"EUR(\d{1,9})(?:\.(\d{1,2}))?")
_PRINTED_AMOUNT = re.compile(r"\d[.,]\d{2}(?!\d)")
# The left part of a longer number, "4 " or "1 234 ". Not a year ("2026 "), nor the
# end of a date, a time or another amount ("15/10/26 ", "12:30 ", "2,50 ").
_LEADING_GROUPS = re.compile(r"(?<!\d)(?<!\d[/.,:-])\d{1,3}(?:[ .,'’]\d{3})* $")


_MONTH = (r"(?:janvier|janv|january|jan|f[ée]vrier|f[ée]vr?|february|feb|mars|march|mar|avril|avr|april|apr|mai|(?-i:May|MAY(?! BE\b))|may(?=,? \d{4}\b)"      # not the verb: "20 may be paid"
          r"|juin|june?|juillet|juil|july?|ao[ûu]t|august|aug|septembre|september|sept?|octobre|october|oct"
          r"|novembre|november|nov|d[ée]cembre|d[ée]c|december|dec)\b\.?")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_YEAR = r"(?:19|20)\d\d(?![.,]?\d|[.,] ?[-–—]| ?(?:€|EUR|TTC|HT|net))"
# Numbers that are certainly no money: dates, rates, delays. Never the end of an
# amount: "850,12 mars" is 850,12, "59€90 mois" is 59,90.
_NOT_MONEY = re.compile(
    rf"(?<!\d)(?<!\d[.,€])(?<!\s€)(?<!^€)(?:{_DAY}[/.-]\d{{1,2}}[/.-]\d{{2,4}}\b|{_DAY}/(?:0?[1-9]|1[0-2])\b(?!/)|\d{{4}}-\d\d-\d\d\b"
    rf"|{_DAY}(?:er|st|nd|rd|th)? ?(?:of )?\b{_MONTH}(?:,? {_YEAR})?"
    r"|\d+(?:[.,]\d+)? ?%|\d+ ?(?:jours?|days?|mois|months?)\b)"
    rf"|\b{_MONTH} (?:{_DAY}(?:st|nd|rd|th)?,? )?{_YEAR}"
    r"|(?<!montant )(?<!total )\bnet \d\d(?= *$)", re.I | re.M)
# Words a sum follows directly: "Net à payer 50", "Amount due: 50".
_MONEY_LABEL = (r"\b(?:total(?: net)?|ttc|ht|payer|r[ée]gler|pay|d(?:û|ue|ûe)|montant(?: net)?|amount|somme|sum"
                r"|prix|price|solde|balance|reste)[ :=.]+(?:de )?")


class Transfer(NamedTuple):
    """What a payment QR code asks the bank to do. `amount` None = left open."""
    iban: str
    amount: Decimal | None


def parse_payment_qr(payload: str) -> Transfer | None:
    """Read an EPC069-12 payload, None when it is not one or its IBAN is not valid.

    Example:
        >>> parse_payment_qr("BCD\\n002\\n1\\nSCT\\n\\nNOVALIS\\nFR76 3000 6000 0112 3456 7890 189\\nEUR12.5")
        Transfer(iban='FR7630006000011234567890189', amount=Decimal('12.50'))
        >>> parse_payment_qr("https://example.com") is None
        True
    """
    fields = [line.strip() for line in payload.strip().splitlines()]
    if len(fields) < 7 or fields[0] != "BCD" or fields[1] not in ("001", "002") or fields[3] != "SCT":
        return None
    iban = re.sub(r"\s", "", fields[6]).upper()
    if (not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", iban, re.ASCII)
            or IBAN_LENGTHS.get(iban[:2]) != len(iban) or not validate_iban_checksum(iban)):
        return None
    amount = _AMOUNT_FIELD.fullmatch(fields[7]) if len(fields) > 7 else None
    return Transfer(iban, Decimal(f"{amount[1]}.{(amount[2] or '').ljust(2, '0')}") if amount else None)


def _is_printed(amount: Decimal, text: str) -> bool:
    """True when the amount is in the text, however it is written.

    In doubt, True: a number of 100 or more counts wherever it stands, unless it
    is part of a date, a rate, a delay or an IBAN. An invoice number equal to the
    sum hides a mismatch, which is better than a false alarm.

    Example:
        >>> _is_printed(Decimal("1200.00"), "Total TTC 1 200,00 €"), _is_printed(Decimal("1200.00"), "1200 EUR")
        (True, True)
        >>> _is_printed(Decimal("200.00"), "Total TTC 4 200,00 €")
        False
        >>> _is_printed(Decimal("150.00"), "15/10/2026 150,00 €")
        True
    """
    text = _NOT_MONEY.sub(";", re.sub(r"[^\S\n]", " ", text))      # no-break, thin... spaces
    units, cents = f"{amount:,.2f}".split(".")
    # Only a group of three digits can go on with a number started on its left.
    may_continue = len(units.split(",")[0]) == 3
    units = "[ .,'’]?".join(units.split(","))

    def found(ways: list[str]) -> bool:
        """One of `ways`, not as the end of a longer number ("200,00" in "4 200,00")."""
        return any(
            not (may_continue and _LEADING_GROUPS.search(text[max(0, match.start() - 20):match.start()]))
            for match in re.finditer(rf"(?<!\d)(?<!\d[/.,:'’-])(?:{'|'.join(ways)})", text, re.M | re.I))

    ways = [rf"{units} ?[.,€] ?{cents}(?!\d)"]
    if cents != "00":
        if cents[1] == "0":
            ways.append(rf"{units}[.,]{cents[0]}(?![.,]?\d)")       # "62,5 €"
        return found(ways)
    ways.append(rf"{units}[.,] ?[-–—]")             # "1200,-"
    money = r"(?:€|EUR\b|euros?\b|TTC\b|HT\b|net\b)"
    whole = rf"{units}(?![.,-]?\d|[ .,'’]\d{{3}}(?!\d)|(?!{money})[a-z])"
    if amount >= 100:
        return found([*ways, whole])
    # A small number can be a quantity: something must say it is money.
    return bool(re.search(_MONEY_LABEL + whole, text, re.I)) or found([
        *ways, rf"{whole} ?{money}", rf"(?:(?<=€)|(?<=€ )|(?<=EUR )){whole}",
        rf"(?:^|(?<=[:=.])|(?<=[:=.] )){whole}(?=[ .]*$)"])             # alone in its table cell


def check_payment_qr(payloads: list[tuple[int, str]], text: str) -> list[Flag]:
    """Flags for payment QR codes that contradict the page, one per kind at most:
    an edited page contradicts every copy of its code.

    Args:
        payloads: (page number, content) of every QR code of the document.
        text: The text of the whole document.

    Example:
        A code paying FR76 3000 6000... on a page that only prints
        FR03 3000 4028... -> one VISUAL_QR_EPC_IBAN_MISMATCH flag
    """
    flags: dict[str, Flag] = {}
    printed = visible_ibans(text)
    compact = re.sub(r"\s", "", text).upper()
    for page, payload in payloads:
        transfer = parse_payment_qr(payload)
        if transfer is None:
            continue
        if printed and transfer.iban not in compact:
            flag = Flag(
                # Critical but SOFT, like ARITH_IBAN_MISMATCH: alone it lands in
                # REVIEW ("verify this account"), never in a fraud band.
                severity="critical",
                code="VISUAL_QR_EPC_IBAN_MISMATCH",
                message=(f"The payment QR code pays the account {transfer.iban}, but the page "
                         f"shows {', '.join(sorted(printed))}"),
                details={"page": page, "qr_iban": transfer.iban, "iban": min(printed)},
            )
            flags.setdefault(flag.code, flag)
        if (transfer.amount and _PRINTED_AMOUNT.search(text)
                and not _is_printed(transfer.amount, without_ibans(text))):
            flag = Flag(
                severity="critical",
                code="VISUAL_QR_EPC_AMOUNT_MISMATCH",
                message=(f"The payment QR code asks for {transfer.amount} EUR, an amount "
                         "printed nowhere in the document"),
                details={"page": page, "qr_amount": float(transfer.amount)},
            )
            flags.setdefault(flag.code, flag)
    return list(flags.values())
