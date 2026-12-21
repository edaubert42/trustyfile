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
from src.modules.iban import IBAN_LENGTHS, validate_iban_checksum, visible_ibans

_AMOUNT_FIELD = re.compile(r"EUR(\d{1,9})(?:\.(\d{1,2}))?")
_PRINTED_AMOUNT = re.compile(r"\d[.,]\d{2}(?!\d)")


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

    Example:
        >>> _is_printed(Decimal("1200.00"), "Total TTC 1 200,00 €"), _is_printed(Decimal("1200.00"), "1200 EUR")
        (True, True)
        >>> _is_printed(Decimal("200.00"), "Total TTC 4 200,00 €")
        False
    """
    units, cents = f"{amount:,.2f}".split(".")
    units = r"[ \u00a0\u202f.,'’]?".join(units.split(","))
    ways = [rf"{units}\s?[.,€]\s?{cents}(?!\d)"]
    if cents == "00":           # "1 200 €", or alone in its table cell
        ways.append(rf"{units}(?=\s*(?:€|EUR|euros?\b)|[ ]*$)")
    # Not the end of a longer number: "200,00" is not printed in "4 200,00".
    return bool(re.search(rf"(?<![\d.,'’])(?<!\d[ \u00a0\u202f])(?:{'|'.join(ways)})", text, re.M | re.I))


def check_payment_qr(payloads: list[tuple[int, str]], text: str) -> list[Flag]:
    """Flags for payment QR codes that contradict the page.

    Args:
        payloads: (page number, content) of every QR code of the document.
        text: The text of the whole document.

    Example:
        A code paying FR76 3000 6000... on a page that only prints
        FR03 3000 4028... -> one VISUAL_QR_EPC_IBAN_MISMATCH flag
    """
    flags = []
    printed = visible_ibans(text)
    compact = re.sub(r"\s", "", text).upper()
    for page, payload in payloads:
        transfer = parse_payment_qr(payload)
        if transfer is None:
            continue
        if printed and transfer.iban not in compact:
            flags.append(Flag(
                # Critical but SOFT, like ARITH_IBAN_MISMATCH: alone it lands in
                # REVIEW ("verify this account"), never in a fraud band.
                severity="critical",
                code="VISUAL_QR_EPC_IBAN_MISMATCH",
                message=(f"The payment QR code pays the account {transfer.iban}, but the page "
                         f"shows {', '.join(sorted(printed))}"),
                details={"page": page, "qr_iban": transfer.iban, "iban": min(printed)},
            ))
        if (transfer.amount and _PRINTED_AMOUNT.search(text)
                and not _is_printed(transfer.amount, text)):
            flags.append(Flag(
                severity="critical",
                code="VISUAL_QR_EPC_AMOUNT_MISMATCH",
                message=(f"The payment QR code asks for {transfer.amount} EUR, an amount "
                         "printed nowhere in the document"),
                details={"page": page, "qr_amount": float(transfer.amount)},
            ))
    return flags
