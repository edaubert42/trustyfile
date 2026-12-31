"""The values written in a text: IBANs, full dates and amounts, where each one starts and ends."""

import re

from src.modules.shared.iban import iban_spans

MONTH = (r"(?:janvier|janv|january|jan|f[ée]vrier|f[ée]vr?|february|feb|mars|march|mar|avril|avr|april|apr|mai|(?-i:May|MAY(?! BE\b))|may(?=,? \d{4}\b)"      # not the verb: "20 may be paid"
          r"|juin|june?|juillet|juil|july?|ao[ûu]t|august|aug|septembre|september|sept?|octobre|october|oct"
          r"|novembre|november|nov|d[ée]cembre|d[ée]c|december|dec)\b\.?")

# A full date ("14/03/1992", "14/03/ 1998", "2026-10-14", "14 mars 2026") or an
# amount, with cents or in euros ("1 200,00", "-1,200.00", "1'200.00", "850 EUR").
# Not a piece of a longer number: a phone number "01.23.45.67.89" holds neither.
_DATE_OR_AMOUNT_RE = re.compile(
    r"(?<![\d.,/-])(?P<date>\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}|\d{4}-\d{2}-\d{2}"
    rf"|\d{{1,2}}(?:er|st|nd|rd|th)?\s(?:of\s)?{MONTH},?\s(?:19|20)\d\d"
    rf"|\b{MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?,?\s(?:19|20)\d\d)(?![.,/-]?\d)"
    r"|(?<![\d.,])(?P<amount>[-−]?(?:\d{1,3}(?:[\s.,'’]\d{3}){1,4}|\d+)"
    r"(?:[.,]\d{2}(?![.,]?\d)|(?=\s?(?:€|EUR\b|euros?\b))))", re.I)

# Currency words are allowed inside a "value" change ("200,00 EUR").
CURRENCY_WORDS = frozenset({"eur", "euro", "euros", "usd", "gbp", "chf"})


def value_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, kind) of each IBAN, full date and amount, in order.

    Example:
        >>> value_spans("Total:1 200,00 EUR le 14/10/2026")
        [(6, 14, '<amount>'), (22, 32, '<date>')]
    """
    spans = [(start, end, "<iban>") for start, end in iban_spans(text)]
    for start, end, _ in spans:
        text = text[:start] + "x" * (end - start) + text[end:]    # its digits are no amount
    spans += [(*m.span(), f"<{m.lastgroup}>") for m in _DATE_OR_AMOUNT_RE.finditer(text)]
    return sorted(spans)
