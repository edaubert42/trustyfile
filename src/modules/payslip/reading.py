"""Reading a payslip: one value per label, on the label's own row, or nothing.

Anything unclear is None, never guessed: a wrong guess would be a false positive
on an honest applicant.
"""
import re

from src.modules.shared.page_rows import PERCENT_RE, line_amounts, line_percents, normalize
from src.modules.payslip.labels import (
    ADJUSTMENT_WORDS, BEFORE_TAX_LABELS, MEAL_VOUCHER_RE, PAS_LABELS, RATE_LABEL, SHORT_CONTRACT, SHORT_CONTRACT_CUT,
    TAXABLE_NET_LABELS, YEAR_TO_DATE_WORDS,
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

# "1 234.56", "5.0000": a point for the cents of an amount or the decimals of a rate.
# "le 28.03" is matched first, whole, to be left alone: it is a day and a month.
_POINT_NUMBER = re.compile(
    r"(?P<day>\b(?:le|au|du|virement)\b\s*:?\s*(?:0[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])(?![.,]?\d))"
    r"|(?<![\d.,])(?P<units>\d{1,3}(?:[ \u00a0\u202f]\d{3}){1,4}|\d+)\.(?P<decimals>\d{2}|\d{4})(?![.,]?\d)",
    re.IGNORECASE,
)
# Hours, days and rates may have a point on any payslip: only these tell how it counts.
_LARGE = 1000

# A rate without its "%": four decimals, which no amount has.
_TABLE_RATE = re.compile(r"(?<![\d.,])(\d{1,2},\d{4})(?![.,]?\d)")


# A number that may be a rate, and nothing to multiply next to it.
_BARE_RATE = re.compile(r"(?<![\d.,])\d{1,2},\d{2,4}(?!\s*[-+%\d])")
_MAX_LABEL = 200                # characters: a hostile row is slow to search


def with_decimal_comma(lines: list[str]) -> list[str]:
    """The same rows with "1 234,56" for "1 234.56", when the payslip counts with a point.

    A payslip whose large amounts have a comma is left as it is.

    Example:
        >>> with_decimal_comma(["Net payé   1 234.56"])
        ['Net payé   1 234,56']
        >>> with_decimal_comma(["Net payé le 28.03   1 234.56"])
        ['Net payé le 28.03   1 234,56']
    """
    converted = [_POINT_NUMBER.sub(lambda m: m["day"] or f"{m['units']},{m['decimals']}", line) for line in lines]
    with_comma, all_of_them = (
        sum(abs(amount) >= _LARGE for line in rows for amount in line_amounts(line)) for rows in (lines, converted))
    return converted if all_of_them - with_comma > with_comma else lines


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


# "-85,40", "- 85,40", "85,40-"; not the dash of "avant impôt sur le revenu -   1 870,00"
_BELOW_ZERO = re.compile(r"[-−–] ?\d|,\d\d ?[-−–]")


def net_before_tax(lines: list[str]) -> float | None:
    """The net before tax. None when unclear, or below zero after a long sick leave: no check holds then.

    Example:
        >>> net_before_tax(["Net à payer avant impôt   1 870,00"])
        1870.0
        >>> net_before_tax(["Net à payer avant impôt   -85,40"]) is None
        True
    """
    rows = label_remainders(lines, BEFORE_TAX_LABELS)
    return None if any(_BELOW_ZERO.search(row) for row in rows) else single_value(rows)


def tax_has_a_sign(lines: list[str]) -> bool:
    """Whether "+" or "-" is printed on the tax or its base: the tax may be given back this month."""
    return any(re.search("[-+−–]", row)
               for row in label_remainders(lines, PAS_LABELS + TAXABLE_NET_LABELS, exclude=YEAR_TO_DATE_WORDS))


def _is_due(base: float, rate: float, amount: float, short_contract: bool) -> bool:
    """The tax is base x rate, or the rate of the reduced base on a short contract.

    Example:
        >>> _is_due(1930.0, 3.5, 41.37, True)       # (1 930,00 - 748,00) x 3,5 %
        True
    """
    least, most = ((base - cut) * rate / 100 for cut in reversed(SHORT_CONTRACT_CUT))
    return (abs(base * rate / 100 - amount) <= TOLERANCE
            or short_contract and least - TOLERANCE <= amount <= most + TOLERANCE)


def _is_rate_box(row: str) -> bool:
    """True for a rate in its own box, without "%": the tax is on another row.

    Example:
        >>> _is_rate_box("taux de prelevement a la source   5,00   montant net social   2 199,74")
        True
        >>> _is_rate_box("taux de prelevement a la source   5,00   100,00")
        False
    """
    rate = _BARE_RATE.search(row)
    label = re.split(r"\d", row[:rate.start()])[-1] if rate else ""
    return RATE_LABEL.search(label[-_MAX_LABEL:]) is not None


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


def _read_table_row(row: str, short_contract: bool = False) -> dict | None:
    """The tax of a table row "base | rate | tax" that prints no "%", else None.

    Four decimals make a rate. What stands before it is the base, and "rate | tax"
    gives the tax alone. "tax | rate | year so far" is left out: the first amount is
    smaller than the last, or negative when the tax is given back.
    With two decimals nothing tells the rate from an amount: the row is read only
    when the product is right.

    Example:
        >>> _read_table_row("   2 000,00   - 5,0000   100,00")
        {'base': 2000.0, 'rate': 5.0, 'amount': 100.0, 'consistent': True}
        >>> _read_table_row("   2 000,00   5,00   170,00") is None
        True
    """
    amounts = line_amounts(row)
    if "+" in row or len(amounts) > 1 and amounts[0] < 0:
        return None  # tax given back
    amounts = [abs(amount) for amount in amounts]
    rate_box = _TABLE_RATE.search(row)
    if rate_box:
        rate = float(rate_box[1].replace(",", "."))
        before = len(line_amounts(row[:rate_box.start()]))
        if not rate and amounts and amounts[-1]:
            return None  # no tax this month: the amount is the year so far
        if len(amounts) == 1 and before == 0:
            return {"amount": amounts[0]}
        if len(amounts) != 2 or before != 1:
            return None
        base, amount = amounts
    elif len(amounts) == 3:
        base, rate, amount = amounts
    else:
        return None
    consistent = _is_due(base, rate, amount, short_contract and bool(rate_box))
    if base <= amount or not rate_box and not consistent:
        return None
    return {"base": base, "rate": rate, "amount": amount, "consistent": consistent}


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
        {"amount"} alone when it has a single amount and no rate, or no base;
        None when there is no PAS line or it cannot be read for sure.

    Example:
        >>> read_pas_line(["Net imposable 2 612,35",
        ...                "Impôt sur le revenu prélevé à la source 2 612,35 7,00 % 182,86"])
        {'base': 2612.35, 'rate': 7.0, 'amount': 182.86, 'consistent': True}
    """
    # "Cumul prélèvement à la source" is the year so far, never this month's tax.
    pas_rows = [row for row in label_remainders([line for line in lines if not _is_rate_box(normalize(line))],
                                                PAS_LABELS, exclude=YEAR_TO_DATE_WORDS)
                if not _names_only_a_rate(row)]
    if len(pas_rows) != 1 or not only_filler_words(pas_rows[0], frozenset({"pas"})):
        return None
    line = pas_rows[0]
    amounts = [abs(a) for a in line_amounts(line)]
    rates = line_percents(line)
    short_contract = any(SHORT_CONTRACT.search(normalize(row)) for row in lines)

    if not rates and (len(amounts) > 1 or _TABLE_RATE.search(line)):
        return _read_table_row(line, short_contract)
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
    consistent = _is_due(base, rate, amount, short_contract)
    return {"base": base, "rate": rate, "amount": amount, "consistent": consistent}
