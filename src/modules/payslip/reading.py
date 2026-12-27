"""Reading a payslip: one value per label, on the label's own row, or nothing.

Anything unclear is None, never guessed: a wrong guess would be a false positive
on an honest applicant.
"""
import re

from src.modules.page_rows import PERCENT_RE, line_amounts, line_percents, normalize
from src.modules.payslip.labels import (
    ADJUSTMENT_WORDS, MEAL_VOUCHER_RE, PAS_LABELS, TAXABLE_NET_LABELS, YEAR_TO_DATE_WORDS,
)

# Printed amounts are rounded to the cent; the PAS is rounded once more from
# base x rate. Two cents absorb both roundings; anything above is a real gap.
TOLERANCE = 0.02

# Words allowed between a label and its amount on the same row. Anything
# else ("Congés pris", a second column's label...) means the row mixes two
# columns, and the amount may belong to the other one: the value is rejected.
_FILLER_WORDS = frozenset({
    "en", "euros", "euro", "eur", "sur", "le", "revenu", "du", "mois", "au",
    "salarie", "base", "taux", "montant", "personnalise", "non", "neutre",
    "applique", "a", "de", "la", "source",
})


def has_adjustment(full_text_norm: str) -> bool:
    """True if something is taken from the net after tax (advance, vouchers...).

    Example:
        >>> has_adjustment("tickets-restaurant   60,00")
        True
    """
    return (any(word in full_text_norm for word in ADJUSTMENT_WORDS)
            or MEAL_VOUCHER_RE.search(full_text_norm) is not None)


def _after_label(line: str, labels: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str | None:
    """What follows the label on this line (normalized), or None if no label.

    Example:
        >>> _after_label("Net payé en euros  2 232,00", ("net paye",))
        ' en euros  2 232,00'
    """
    norm = normalize(line)
    if any(word in norm for word in exclude):
        return None
    for label in labels:
        position = norm.find(label)
        if position >= 0:
            return norm[position + len(label):]
    return None


def only_filler_words(remainder: str, extra: frozenset[str] = frozenset()) -> bool:
    """True if the text after a label holds nothing but numbers and fillers.

    extra: words allowed for this label only.

    Example:
        >>> only_filler_words(" en euros 2 232,00")
        True
        >>> only_filler_words(" conges pris 3,00")   # another column's label
        False
    """
    without_numbers = PERCENT_RE.sub(" ", remainder)
    words = re.findall(r"[a-z]+", without_numbers)
    return all(word in _FILLER_WORDS or word in extra for word in words)


def label_remainders(lines: list[str], labels: tuple[str, ...], exclude: tuple[str, ...] = ()) -> list[str]:
    """For every line carrying one of `labels`, the text after the label."""
    found = []
    for line in lines:
        remainder = _after_label(line, labels, exclude)
        if remainder is not None:
            found.append(remainder)
    return found


def single_value(remainders: list[str], extra: frozenset[str] = frozenset()) -> float | None:
    """The one amount these label lines agree on, else None (ambiguous).

    Each line must carry exactly ONE amount after its label (a second one
    may be a yearly cumulative column, and we cannot tell which is which)
    and nothing but filler words. Several lines are fine if they all print
    the same value (summary box + table). extra: see only_filler_words.

    Example:
        >>> single_value([" 2 232,00", " en euros 2 232,00"])
        2232.0
        >>> single_value([" 2 232,00 26 784,00"]) is None   # cumul column
        True
    """
    values = set()
    for remainder in remainders:
        amounts = line_amounts(remainder)
        if len(amounts) != 1 or not only_filler_words(remainder, extra):
            return None
        values.add(abs(amounts[0]))
    if len(values) != 1:
        return None
    return values.pop()


def month_taxable_net(lines: list[str]) -> float | None:
    """The taxable net of the month, year-to-date lines left aside."""
    return single_value(label_remainders(lines, TAXABLE_NET_LABELS, exclude=YEAR_TO_DATE_WORDS))


def _names_only_a_rate(remainder: str) -> bool:
    """True for "Taux de prélèvement à la source : 7,00 %", printed apart from the tax itself.

    What follows on the same row is another box, with its own label.

    Example:
        >>> _names_only_a_rate(" : 7,00 %   montant net social   2 199,74")
        True
        >>> _names_only_a_rate("   7,00 %   161,96")
        False
    """
    other_label = next((word.start() for word in re.finditer(r"[a-z]+", remainder) if word[0] not in _FILLER_WORDS), None)
    own_box = remainder[:other_label]
    return not line_amounts(own_box) and bool(line_percents(own_box))


def read_pas_line(lines: list[str]) -> dict | None:
    """Read the withholding-tax line: base, rate and amount.

    The line prints the base, the rate, and the amount withheld (base x
    rate). The base is recognised by its VALUE, not its column: by law it
    is the taxable net ("net imposable"), printed elsewhere on the payslip.
    Column order is not trusted because a line can also be
    "rate | amount | year-to-date cumul", with no base at all: reading the
    cumul as a base would invent a mismatch on an honest payslip.

    Returns:
        {"base", "rate", "amount", "consistent"} when the line has one rate
        and two amounts, one of which equals the taxable net;
        {"amount"} alone when it has a single amount and no rate;
        None when there is no PAS line or it cannot be read for sure.

    Example:
        >>> read_pas_line(["Net imposable 2 612,35",
        ...                "Impôt sur le revenu prélevé à la source 2 612,35 7,00 % 182,86"])
        {'base': 2612.35, 'rate': 7.0, 'amount': 182.86, 'consistent': True}
    """
    # "Cumul prélèvement à la source" is the year so far, never this month's tax.
    pas_rows = [row for row in label_remainders(lines, PAS_LABELS, exclude=YEAR_TO_DATE_WORDS)
                if not _names_only_a_rate(row)]
    if len(pas_rows) != 1 or not only_filler_words(pas_rows[0]):
        return None
    line = pas_rows[0]
    amounts = [abs(a) for a in line_amounts(line)]
    rates = line_percents(line)

    if len(amounts) == 1 and not rates:
        return {"amount": amounts[0]}
    if len(amounts) not in (1, 2) or len(rates) != 1:
        return None

    taxable_net = month_taxable_net(lines)
    if taxable_net is None:
        return None
    if len(amounts) == 1:
        # "Impôt sur le revenu (7,00 %)   182,86": the base is not on the line. The
        # amount is known when it is that rate of the taxable net, else we cannot tell.
        due = abs(taxable_net * rates[0] / 100 - amounts[0]) <= TOLERANCE
        return {"amount": amounts[0]} if due else None
    first, second = amounts
    if abs(first - taxable_net) <= TOLERANCE:
        base, amount = first, second
    elif abs(second - taxable_net) <= TOLERANCE:
        base, amount = second, first
    else:
        return None  # no printed base on this line (or a reduced one): cannot check

    rate = rates[0]
    consistent = abs(base * rate / 100 - amount) <= TOLERANCE
    return {"base": base, "rate": rate, "amount": amount, "consistent": consistent}
