"""What a payslip prints that explains why gross - contributions is not the net before tax.

An allowance paid under the total, meal vouchers, a CSG row counted apart: an honest
payslip has a reason for the gap. When in doubt there is one: a wrong accusation
costs an honest applicant more than a missed forgery.
"""
import math
import re

from src.modules.shared.page_rows import line_amounts, normalize
from src.modules.payslip.labels import (
    ADDITION_WORDS, ADJUSTMENT_WORDS, BEFORE_TAX_LABELS, BOTH_TOTALS_LABELS, CHILDMINDER_WORDS, CONTRIBUTION_DETAILS,
    CONTRIBUTION_LABELS, EMPLOYER_TRANSPORT_TAX, GROSS_LABELS, MEAL_VOUCHER_RE, NET_PAID_LABELS, TAXABLE_NET_LABELS, YEAR_TO_DATE_WORDS,
)
from src.modules.payslip.reading import label_remainders, only_filler_words, single_value

# Of the rows that may explain a gap: how many, the last amounts read on each, and the
# sums of those below the total. With more rows or sums some would match any gap:
# nothing is said. Real payslips have about ten rows, four of them below the total.
MAX_PARTS, MAX_CELLS, MAX_SUMS = 15, 4, 20_000

# A single amount on their row, and neither an allowance nor a deduction.
OTHER_FIGURES = GROSS_LABELS + BEFORE_TAX_LABELS + NET_PAID_LABELS + TAXABLE_NET_LABELS


def contribution_totals(lines: list[str]) -> list[float]:
    """The employee's contributions; both totals when one row prints them side by side.

    Example:
        >>> contribution_totals(["Total des cotisations et contributions   600,00   900,00"])
        [600.0, 900.0]
    """
    employee = single_value(label_remainders(lines, CONTRIBUTION_LABELS))
    if employee is not None:
        return [employee]
    rows = label_remainders(lines, BOTH_TOTALS_LABELS, exclude=(*YEAR_TO_DATE_WORDS, "salari", "patron", "employeur"))
    amounts = line_amounts(rows[0]) if len(rows) == 1 and only_filler_words(rows[0]) else []
    return [abs(amount) for amount in amounts] if len(amounts) == 2 else []


def _sums(rows: list[list[int]], most: int) -> set[int]:
    """Every sum of at most `most` rows: one amount of each, added or taken away.

    Example:
        >>> sorted(_sums([[4000], [9000]], 2))
        [-13000, -9000, -5000, -4000, 0, 4000, 5000, 9000, 13000]
    """
    by_count: list[set[int]] = [{0}, *(set() for _ in range(most))]
    for amounts in rows:
        for count in range(most, 0, -1):
            by_count[count] |= {total + sign * amount for total in by_count[count - 1]
                                for amount in amounts for sign in (1, -1)}
    return set().union(*by_count)


def _how_many(rows: list[list[int]]) -> int:
    """How many sums these rows can make."""
    return math.prod(2 * len(amounts) + 1 for amounts in rows)


def childminder_sums(lines: list[str]) -> set[int]:
    """The sums, in cents, of a childminder's allowances: the last amount of each of their rows.

    Only these may lift a net above the gross pay: added, never taken away, and
    no other amount of the page. None of them when there are too many rows.

    Example:
        >>> sorted(childminder_sums(["Entretien   92,00", "Repas   20,00   3,70   74,00"]))
        [0, 7400, 9200, 16600]
    """
    amounts = [line_amounts(row)[-1] for row in map(normalize, lines)
               if line_amounts(row) and any(word in row for word in CHILDMINDER_WORDS)]
    sums = {0}
    for amount in amounts if len(amounts) <= MAX_PARTS else []:
        sums |= {total + round(amount * 100) for total in sums}
    return sums


def explained_gaps(lines: list[str]) -> set[int] | None:
    """The gaps, in cents, that the payslip explains between gross - contributions and the net.

    Any amount of the page alone; any of the rows between the total of the
    contributions and the net, with those above it that hold a single amount; or up
    to three rows that name an allowance, a deduction or a contribution the total may
    leave out. None when we cannot tell: too many rows, or one below the total with
    digits but no amount ("150 €").

    Example:
        >>> -5000 in explained_gaps(["Remboursement transport   40,00", "Titres-restaurant   90,00"])
        True
    """
    rows = [normalize(line) for line in lines]
    cents = [[round(abs(amount) * 100) for amount in line_amounts(row)] for row in rows]
    # From each total to the net that follows: a summary box may repeat both.
    nets = [i for i, row in enumerate(rows) if any(label in row for label in BEFORE_TAX_LABELS)]
    totals = [i for i, row in enumerate(rows) if any(label in row for label in CONTRIBUTION_LABELS + BOTH_TOTALS_LABELS)]
    below = sorted({i for total in totals for i in range(total + 1, next((net for net in nets if net > total), 0))}
                   - {*totals, *nets})
    if any(not cents[i] and re.search(r"\d", rows[i]) for i in below):
        return None

    words = ADDITION_WORDS + ADJUSTMENT_WORDS + CONTRIBUTION_DETAILS + CHILDMINDER_WORDS
    named = [i for i, row in enumerate(rows) if cents[i] and (
        i in below or MEAL_VOUCHER_RE.search(row)
        or any(word in EMPLOYER_TRANSPORT_TAX.sub("", row) for word in words))]
    under_total = [cents[i][-MAX_CELLS:] for i in below if cents[i]]
    if len(named) > MAX_PARTS or _how_many(under_total) > MAX_SUMS:
        return None
    # A contribution has a base and a rate: a single amount is an allowance or a deduction, whatever its name.
    # Above the gross pay, it is a part of it: "Heures supplémentaires   200,00" explains no higher net.
    first_total = min(totals, default=0)
    gross = next((i for i, row in enumerate(rows[:first_total]) if any(label in row for label in GROSS_LABELS)), 0)
    single = [cents[i] for i in range(gross, max(totals, default=0)) if len(cents[i]) == 1 and i not in below
              and not any(label in rows[i] for label in OTHER_FIGURES)]
    apart = [*under_total, *single]
    if _how_many(apart) > MAX_SUMS:
        apart = under_total
    alone = {sign * amount for row in cents for amount in row for sign in (1, -1)}
    return alone | _sums(apart, len(apart)) | _sums([cents[i][-MAX_CELLS:] for i in named], 3)
