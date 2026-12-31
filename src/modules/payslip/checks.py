"""The checks of a payslip (see the package docstring): each returns a Flag, or None."""
import re
from datetime import date

from src.models import Flag
from src.modules.shared.page_rows import line_amounts, normalize
from src.modules.payslip.gap import childminder_sums, contribution_totals, explained_gaps
from src.modules.payslip.labels import (
    ADDITION_WORDS, BEFORE_TAX_LABELS, CORRECTION_WORDS, EMPLOYER_TRANSPORT_TAX, GROSS_BONUS, GROSS_LABELS,
    NET_OVER_GROSS, NET_PAID_LABELS, OTHER_PAYMENT_WORDS, RAISES_NET, TAXABLE_CUMUL_LABELS, TRANSFER_LABELS,
    TRANSFER_WORDS, YEAR_TO_DATE_WORDS,
)
from src.modules.payslip.reading import (
    TOLERANCE, has_adjustment, label_remainders, month_taxable_net, net_before_tax, only_filler_words, single_value,
    tax_has_a_sign,
)

_DATE = r"(\d{2})/(\d{2})/(\d{4})"
_PERIOD_RE = re.compile(r"periode\s*(?:de paie\s*)?:?\s*du\s+" + _DATE + r"\s+au\s+" + _DATE)
_PAYMENT_RE = re.compile(
    r"(?:date de paiement|date du paiement|paye le|paiement le|verse le)\s*:?\s*(?:le\s+)?" + _DATE
)


def _paid_back_after_tax(lines: list[str], gap: float) -> bool:
    """Whether the rows between the two nets add exactly this gap: one of them, or all together.

    A bonus above the net before tax is part of it already, and explains nothing.

    Example:
        >>> _paid_back_after_tax(["Net à payer avant impôt   1 870,00",
        ...                       "Remboursement de frais   120,00", "Net payé   1 890,00"], 120.0)
        True
    """
    rows = [normalize(line) for line in lines]
    before_tax = [i for i, row in enumerate(rows) if any(label in row for label in BEFORE_TAX_LABELS)]
    net_paid = [i for i, row in enumerate(rows) if any(label in row for label in NET_PAID_LABELS) and "avant" not in row]
    paid = [line_amounts(row)[-1] for row in rows[before_tax[0]:net_paid[-1]]
            if line_amounts(row) and any(word in row for word in RAISES_NET)]
    return any(abs(gap - amount) <= TOLERANCE for amount in (*paid, sum(paid)))


def check_net(lines: list[str], full_text_norm: str, pas: dict | None) -> Flag | None:
    """PAYSLIP_NET_MISMATCH: net paid must equal net before tax minus PAS.

    Skipped (None) unless the three amounts are each read unambiguously and
    the payslip mentions no adjustment (advance, garnishment...) that would
    legitimately sit between the two nets.
    """
    if pas is None or pas.get("consistent") is False:
        return None  # PAS amount unknown or itself contradictory: nothing reliable to subtract
    # An advance, a garnishment or meal vouchers only lower the net: a net paid
    # above what is left after tax is still wrong.
    only_lower = has_adjustment(full_text_norm)
    if only_lower and any(
            word in GROSS_BONUS.sub("", EMPLOYER_TRANSPORT_TAX.sub("", full_text_norm)) for word in RAISES_NET):
        return None

    before_tax = net_before_tax(lines)
    net_paid = single_value(label_remainders(lines, NET_PAID_LABELS, exclude=("avant",)))
    if before_tax is None or net_paid is None:
        return None

    expected = round(before_tax - pas["amount"], 2)
    if abs(expected - net_paid) <= TOLERANCE or only_lower and net_paid < expected:
        return None
    if _paid_back_after_tax(lines, net_paid - expected):
        return None
    if abs(before_tax + pas["amount"] - net_paid) <= TOLERANCE and tax_has_a_sign(lines):
        return None  # tax given back this month: it raises the net
    taxable_net = month_taxable_net(lines)
    if taxable_net and abs(taxable_net * pas["amount"] / 100 - (before_tax - net_paid)) <= TOLERANCE:
        return None  # "Prélèvement à la source - taux personnalisé   5,00": the rate, and the tax is right
    return Flag(
        # Critical but SOFT, like ARITH_XML_INTERNAL_INCONSISTENT: a lone
        # "high" scored 92/GENUINE under the -4.0-nat prior, i.e. "no issue"
        # on a payslip whose legal identity is broken. Critical lands in
        # REVIEW ("verify this"), never in a fraud band on its own.
        severity="critical",
        code="PAYSLIP_NET_MISMATCH",
        message=(f"Net paid ({net_paid:.2f}) does not equal net before tax "
                 f"({before_tax:.2f}) minus withholding tax ({pas['amount']:.2f}) "
                 f"= {expected:.2f}: one of these amounts was likely edited."),
        details={"net_paid": net_paid, "net_before_tax": before_tax,
                 "pas_amount": pas["amount"], "expected": expected},
    )


def check_pas_rate(pas: dict | None) -> Flag | None:
    """PAYSLIP_PAS_RATE_MISMATCH: PAS amount must equal base x rate."""
    if pas is None or pas.get("consistent") is not False:
        return None
    expected = round(pas["base"] * pas["rate"] / 100, 2)
    return Flag(
        severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
        code="PAYSLIP_PAS_RATE_MISMATCH",
        message=(f"Withholding tax {pas['amount']:.2f} does not equal its base "
                 f"{pas['base']:.2f} x rate {pas['rate']:g} % = {expected:.2f}."),
        details={"base": pas["base"], "rate": pas["rate"],
                 "amount": pas["amount"], "expected": expected},
    )


def check_transfer(lines: list[str], full_text_norm: str) -> Flag | None:
    """PAYSLIP_TRANSFER_MISMATCH: the bank transfer must be the net paid.

    The transfer line sits under the table, far from the figures a forger
    changes: raising the salary and every total still leaves it behind.

    Skipped (None) unless there is one transfer amount and one net paid, and
    nothing on the payslip explains a difference (an advance already paid, a
    garnishment, a part paid by cheque).

    Example:
        "NET PAYÉ EN EUROS 2 964,14" and "Virement de 2 313,14 EUR sur votre
        compte bancaire" -> Flag(critical, PAYSLIP_TRANSFER_MISMATCH)
    """
    if has_adjustment(full_text_norm) or any(word in full_text_norm for word in OTHER_PAYMENT_WORDS):
        return None
    transfers = label_remainders([line for line in lines if line_amounts(line)], TRANSFER_LABELS)
    net_paid = single_value(label_remainders(lines, NET_PAID_LABELS, exclude=("avant", "virement")))
    # A second line, even one we do not understand, may be the rest of the pay.
    if (net_paid is None or len(transfers) != 1 or len(line_amounts(transfers[0])) != 1
            or not only_filler_words(transfers[0], TRANSFER_WORDS)):
        return None
    transfer = abs(line_amounts(transfers[0])[0])
    if abs(transfer - net_paid) <= TOLERANCE:
        return None
    return Flag(
        severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
        code="PAYSLIP_TRANSFER_MISMATCH",
        message=(f"The payslip announces a bank transfer of {transfer:.2f} "
                 f"for a net pay of {net_paid:.2f}."),
        details={"transfer": transfer, "net_paid": net_paid},
    )


def check_gross(lines: list[str], full_text_norm: str) -> Flag | None:
    """The net before tax against the gross pay. At most one flag: both compare
    the same figures.

    PAYSLIP_NET_EXCEEDS_GROSS: the net is above the gross. Skipped when the
    payslip mentions money paid on top of it (expenses, bonus, benefits...), or
    when a childminder's allowances add up to the difference.
    PAYSLIP_GROSS_CONTRIB_MISMATCH: gross - contributions is not the net.
    Not when an amount of the payslip explains the gap between gross - contributions
    and the net (an allowance, vouchers, a CSG row...), whichever amount named "brut"
    is the gross pay.

    Example:
        gross 3 200,00, contributions 704,00, net before tax 3 496,00
        -> Flag(critical, PAYSLIP_NET_EXCEEDS_GROSS)
    """
    paid_to_employee = EMPLOYER_TRANSPORT_TAX.sub("", full_text_norm)
    before_tax = net_before_tax(lines)
    # "Salaire brut de base" leaves out the overtime: not the gross pay.
    gross = single_value(
        label_remainders(lines, GROSS_LABELS, exclude=YEAR_TO_DATE_WORDS + ("base", "horaire", "imposable")),
        extra=frozenset({"mensuel", "total"}))
    if before_tax is None or not gross:
        return None
    if any("-" in row for row in label_remainders(lines, BEFORE_TAX_LABELS)):
        return None  # "avant impôt   -   85,40": the sign may have a column of its own

    totals = contribution_totals(lines)
    slack = round(TOLERANCE * 100)
    if before_tax > gross * NET_OVER_GROSS and not any(word in paid_to_employee for word in ADDITION_WORDS):
        # Not any amount of the page, as below: the gross pay itself would explain a net raised by as much.
        allowances = childminder_sums(lines)
        if any(round((before_tax - gross + total) * 100) + cent in allowances
               for total in totals for cent in range(-slack, slack + 1)):
            return None
        return Flag(
            severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
            code="PAYSLIP_NET_EXCEEDS_GROSS",
            message=f"Net before tax ({before_tax:.2f}) is above the gross pay ({gross:.2f}).",
            details={"net_before_tax": before_tax, "gross": gross},
        )

    explained = explained_gaps(lines) if totals else None
    if explained is None:
        return None
    # "Salaire brut" may be the one of the contract, and "BRUT" the gross pay of the month.
    all_gross = {gross, *(amount for line in lines if re.search("brut|total des gains", row := normalize(line))
                          and not any(word in row for word in YEAR_TO_DATE_WORDS) for amount in line_amounts(row))}
    if any(round((before_tax - one + total) * 100) + cent in explained
           for one in all_gross for total in totals for cent in range(-slack, slack + 1)):
        return None
    contributions = totals[0]
    expected = round(gross - contributions, 2)
    return Flag(
        severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
        code="PAYSLIP_GROSS_CONTRIB_MISMATCH",
        message=(f"Gross pay ({gross:.2f}) minus contributions "
                 f"({contributions:.2f}) is {expected:.2f}, not the net before tax "
                 f"shown ({before_tax:.2f})."),
        details={"gross": gross, "contributions": contributions,
                 "net_before_tax": before_tax, "expected": expected},
    )


def check_taxable_cumul(lines: list[str], full_text_norm: str) -> Flag | None:
    """PAYSLIP_TAXABLE_EXCEEDS_CUMUL: one month cannot exceed the year so far.

    Skipped when an earlier month is corrected on this payslip.
    """
    if any(word in full_text_norm for word in CORRECTION_WORDS):
        return None
    month = month_taxable_net(lines)
    year = single_value(label_remainders(lines, TAXABLE_CUMUL_LABELS, exclude=("precedent", "anterieur")))
    if not month or not year or month <= year + TOLERANCE:
        return None
    return Flag(
        severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
        code="PAYSLIP_TAXABLE_EXCEEDS_CUMUL",
        message=(f"The taxable net of the month ({month:.2f}) is above the total of the "
                 f"year so far ({year:.2f})."),
        details={"taxable_net": month, "taxable_cumul": year},
    )


def _to_date(day: str, month: str, year: str) -> date | None:
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None  # impossible dates are content's job (CONTENT_IMPOSSIBLE_DATE)


def check_paid_before_period(full_text_norm: str) -> Flag | None:
    """PAYSLIP_PAID_BEFORE_PERIOD: salary paid before the pay period began.

    Paying before the END of the period is normal (salaries are often paid
    on the 25th-28th for the current month), so only a payment date before
    the period's FIRST day is flagged. One period and one payment date must
    be found, otherwise the check is skipped.
    """
    periods = {m.groups() for m in _PERIOD_RE.finditer(full_text_norm)}
    payments = {m.groups() for m in _PAYMENT_RE.finditer(full_text_norm)}
    if len(periods) != 1 or len(payments) != 1:
        return None

    groups = periods.pop()
    start = _to_date(*groups[:3])
    paid = _to_date(*payments.pop())
    if start is None or paid is None or paid >= start:
        return None
    return Flag(
        severity="medium",
        code="PAYSLIP_PAID_BEFORE_PERIOD",
        message=(f"Payment date {paid:%d/%m/%Y} is before the start of the pay "
                 f"period ({start:%d/%m/%Y})."),
        details={"payment_date": paid.isoformat(), "period_start": start.isoformat()},
    )
