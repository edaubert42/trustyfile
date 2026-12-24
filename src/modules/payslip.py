"""
Payslip consistency checks (module: payslip).

There is no public register of salaries, so a payslip cannot be checked
against an outside source. What CAN be checked is its internal arithmetic,
which French law fixes since the 2019 withholding-tax reform (prélèvement à
la source, "PAS"). A forger who edits the net pay to look richer rarely
redoes every dependent figure.

Seven checks, each run ONLY when every number it needs is read without
ambiguity (one value per label, on the label's own line). Anything unclear
is skipped, never guessed: a skipped check is silence, a wrong guess would be
a false positive on an honest applicant, the worst outcome for this tool.

  PAYSLIP_NET_MISMATCH        net paid  !=  net before tax - PAS amount
  PAYSLIP_PAS_RATE_MISMATCH   PAS amount  !=  PAS base x PAS rate
  PAYSLIP_TRANSFER_MISMATCH   bank transfer  !=  net paid
  PAYSLIP_PAID_BEFORE_PERIOD  payment date  <  first day of the pay period
  PAYSLIP_NET_EXCEEDS_GROSS   net before tax  >  gross pay
  PAYSLIP_GROSS_CONTRIB_MISMATCH  net before tax  !=  gross - contributions
  PAYSLIP_TAXABLE_EXCEEDS_CUMUL   taxable net of the month  >  of the year so far

The last three catch a forger who raises "net before tax" and "net paid" by the
same sum: the withholding tax still adds up, the top of the payslip does not.

Example (the identity behind PAYSLIP_NET_MISMATCH):
    Net à payer avant impôt sur le revenu   2 400,00
    Impôt sur le revenu prélevé à la source  168,00
    Net payé                                 2 232,00   <- 2 400,00 - 168,00: OK
    Net payé                                 2 832,00   <- flagged (+600 edited in)

SIRET checksums are not repeated here: the content module already checks
every SIRET on every document (CONTENT_INVALID_SIRET).

Only run on documents classified "payslip" (src/document_type.py), so an
invoice line that happens to say "net à payer" is never read as a payslip.
All checks are SOFT: a typo-level mismatch on a real payslip lands in REVIEW
("verify this"), never in a fraud band on its own. Never raises.
"""
import logging
import re
import unicodedata
from datetime import date

import fitz

from src.models import Flag, ModuleResult
# DRY: the "group words into visual rows by vertical position" helper proven
# in the comparison of two revisions.
from src.modules.revision_diff import visual_rows

logger = logging.getLogger(__name__)

# Printed amounts are rounded to the cent; the PAS is rounded once more from
# base x rate. Two cents absorb both roundings; anything above is a real gap.
TOLERANCE = 0.02

# --- Labels (matched on accent-stripped, lower-cased lines) --------------------
# Official wording of the 2019 model payslip, plus the common software variants.
_BEFORE_TAX_LABELS = ("net a payer avant impot", "net avant impot")
_PAS_LABELS = (
    "impot sur le revenu preleve a la source",
    "prelevement a la source",
    "impot preleve a la source",
)
# "Net payé" / "Net à payer" — but NOT the before-tax line, which also starts
# with "net à payer" ("Net à payer avant impôt sur le revenu").
_NET_PAID_LABELS = ("net paye", "net a payer")
# The PAS base is, by law, the taxable net ("net imposable" / "net fiscal").
_TAXABLE_NET_LABELS = ("net imposable", "net fiscal")

# A year-to-date line is read apart: "Cumul annuel net imposable".
_YEAR_TO_DATE_WORDS = ("cumul", "annuel")
_TAXABLE_CUMUL_LABELS = (
    "cumul annuel net imposable", "cumul annuel du net imposable", "cumul net imposable",
    "cumul du net imposable", "cumul imposable", "net imposable cumule", "net imposable annuel",
    "cumul annuel net fiscal", "cumul net fiscal",
)
_GROSS_LABELS = ("salaire brut", "remuneration brute", "total brut", "brut mensuel")
_CONTRIBUTION_LABELS = (
    "total des cotisations salariales", "total cotisations salariales",
    "total des cotisations et contributions salariales",
    "total des retenues salariales", "total retenues salariales",
)
# A net this much above the gross cannot come from a rounding or a small line.
_NET_OVER_GROSS = 1.05

# Lines between "net before tax" and "net paid" that legitimately change the
# identity: an advance already paid this month, a garnishment, a loan
# repayment... When the payslip mentions one, the net check is skipped: the
# simple identity no longer holds and we cannot read every adjustment.
_ADJUSTMENT_WORDS = (
    "acompte", "avance", "saisie", "cession", "opposition", "pret ",
    "regularisation", "retenue sur net",
)
# Meal vouchers, however worded: "Titres restaurant", "Tickets-restaurant",
# "Chèques déjeuner"... Their employee share is taken from the net.
_MEAL_VOUCHER_RE = re.compile(r"(?:titre|ticket|cheque)s?[\s-]*(?:restaurant|dejeuner|repas)")

# Money paid on top of the gross, or an earlier month corrected: the net may then
# honestly exceed gross - contributions. Searched anywhere on the payslip.
_CORRECTION_WORDS = ("regularisation", "rappel")
_ADDITION_WORDS = _CORRECTION_WORDS + (
    "frais", "transport", "indemnit", "prime", "rembours", "avantage", "deplacement",
    "panier", "non soumis", "interessement", "participation", "ijss", "subrogation",
    "activite partielle", "teletravail", "mobilite", "forfaitaire", "forfait velo",
)
# With one of these the net may be higher than what is left after tax: an advance
# handed over, a loan, a refund, a bonus paid apart.
_RAISES_NET = _ADDITION_WORDS + (
    "avance", "pret ", "kilometr", "vacances", "trop-percu", "trop percu", "navigo", "depense",
)
# Always part of the gross pay, and on many payslips
_GROSS_BONUS = re.compile(r"primes? d'(?:anciennete|assiduite)")
# "Versement mobilité", paid to the city, is on most payslips: no money for the
# employee, unlike "versement mobilités durables" or "transport domicile-travail".
_EMPLOYER_TRANSPORT_TAX = re.compile(r"versement (?:mobilite|transport)\b(?!\s*(?:durable|domicile|travail|salarie|en commun))")
# Contributions counted apart, which the printed total may or may not include.
_CONTRIBUTION_DETAILS = ("csg", "crds", "mutuelle", "prevoyance", "exoneration")

# "Virement de 2 313,14 EUR sur votre compte bancaire": words allowed around the
# amount of the transfer line, on top of _FILLER_WORDS.
_TRANSFER_LABELS = ("virement",)
_TRANSFER_WORDS = frozenset({"bancaire", "votre", "compte", "d", "un", "par", "net", "paye"})
# Part of the pay handed over another way: the transfer is legitimately lower.
_OTHER_PAYMENT_WORDS = ("cheque", "especes")

# French-format money amount: "2 400,00", "2.400,00", "168,00", "-168,00".
# Thousands groups need exactly three digits, so two amounts separated by
# spaces ("2 612,35   112,33") are read as two values, not one.
# A comma may follow: "base 2 612,35, taux 7,00 %".
_AMOUNT_RE = re.compile(
    r"(?<![\d.,])(-?)(\d{1,3}(?:[   .]\d{3})+|\d+),(\d{2})(?!,?\d)"
)
# A percentage ("7,00 %", "4.3%"). Removed from a line before reading amounts,
# otherwise "7,00 %" would be read as 7.00 euros.
_PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")

# Words allowed between a label and its amount on the same row. Anything
# else ("Congés pris", a second column's label...) means the row mixes two
# columns, and the amount may belong to the other one: the value is rejected.
_FILLER_WORDS = frozenset({
    "en", "euros", "euro", "eur", "sur", "le", "revenu", "du", "mois", "au",
    "salarie", "base", "taux", "montant", "personnalise", "non", "neutre",
    "applique", "a", "de", "la", "source",
})

_DATE = r"(\d{2})/(\d{2})/(\d{4})"
_PERIOD_RE = re.compile(r"periode\s*(?:de paie\s*)?:?\s*du\s+" + _DATE + r"\s+au\s+" + _DATE)
_PAYMENT_RE = re.compile(
    r"(?:date de paiement|date du paiement|paye le|paiement le|verse le)\s*:?\s*(?:le\s+)?" + _DATE
)


def _normalize(text: str) -> str:
    """Lower-case and strip accents, so labels match whatever the font encoded.

    Example:
        >>> _normalize("Net à payer avant impôt")
        'net a payer avant impot'
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_accents.replace("’", "'")


def _has_adjustment(full_text_norm: str) -> bool:
    """True if something is taken from the net after tax (advance, vouchers...).

    Example:
        >>> _has_adjustment("tickets-restaurant   60,00")
        True
    """
    return (any(word in full_text_norm for word in _ADJUSTMENT_WORDS)
            or _MEAL_VOUCHER_RE.search(full_text_norm) is not None)


def line_amounts(line: str) -> list[float]:
    """Money amounts on one line, percentages excluded.

    Example:
        >>> line_amounts("Impôt prélevé à la source  2 612,35  4,30 %  112,33")
        [2612.35, 112.33]
    """
    without_percent = _PERCENT_RE.sub(" ", line)
    amounts = []
    for match in _AMOUNT_RE.finditer(without_percent):
        sign, units, cents = match.groups()
        digits = re.sub(r"[   .]", "", units)
        value = float(f"{digits}.{cents}")
        amounts.append(-value if sign else value)
    return amounts


def line_percents(line: str) -> list[float]:
    """Percentages on one line, as numbers ("4,30 %" -> 4.3)."""
    return [float(m.group(1).replace(",", ".")) for m in _PERCENT_RE.finditer(line)]


def _after_label(line: str, labels: tuple[str, ...], exclude: tuple[str, ...] = ()) -> str | None:
    """What follows the label on this line (normalized), or None if no label.

    Example:
        >>> _after_label("Net payé en euros  2 232,00", ("net paye",))
        ' en euros  2 232,00'
    """
    norm = _normalize(line)
    if any(word in norm for word in exclude):
        return None
    for label in labels:
        position = norm.find(label)
        if position >= 0:
            return norm[position + len(label):]
    return None


def _only_filler_words(remainder: str, extra: frozenset[str] = frozenset()) -> bool:
    """True if the text after a label holds nothing but numbers and fillers.

    extra: words allowed for this label only.

    Example:
        >>> _only_filler_words(" en euros 2 232,00")
        True
        >>> _only_filler_words(" conges pris 3,00")   # another column's label
        False
    """
    without_numbers = _PERCENT_RE.sub(" ", remainder)
    words = re.findall(r"[a-z]+", without_numbers)
    return all(word in _FILLER_WORDS or word in extra for word in words)


def _remainders(lines: list[str], labels: tuple[str, ...], exclude: tuple[str, ...] = ()) -> list[str]:
    """For every line carrying one of `labels`, the text after the label."""
    found = []
    for line in lines:
        remainder = _after_label(line, labels, exclude)
        if remainder is not None:
            found.append(remainder)
    return found


def _single_value(remainders: list[str], extra: frozenset[str] = frozenset()) -> float | None:
    """The one amount these label lines agree on, else None (ambiguous).

    Each line must carry exactly ONE amount after its label (a second one
    may be a yearly cumulative column, and we cannot tell which is which)
    and nothing but filler words. Several lines are fine if they all print
    the same value (summary box + table). extra: see _only_filler_words.

    Example:
        >>> _single_value([" 2 232,00", " en euros 2 232,00"])
        2232.0
        >>> _single_value([" 2 232,00 26 784,00"]) is None   # cumul column
        True
    """
    values = set()
    for remainder in remainders:
        amounts = line_amounts(remainder)
        if len(amounts) != 1 or not _only_filler_words(remainder, extra):
            return None
        values.add(abs(amounts[0]))
    if len(values) != 1:
        return None
    return values.pop()


def _taxable_net(lines: list[str]) -> float | None:
    """The taxable net of the month, year-to-date lines left aside."""
    return _single_value(_remainders(lines, _TAXABLE_NET_LABELS, exclude=_YEAR_TO_DATE_WORDS))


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
    pas_rows = [row for row in _remainders(lines, _PAS_LABELS, exclude=_YEAR_TO_DATE_WORDS)
                if not _names_only_a_rate(row)]
    if len(pas_rows) != 1 or not _only_filler_words(pas_rows[0]):
        return None
    line = pas_rows[0]
    amounts = [abs(a) for a in line_amounts(line)]
    rates = line_percents(line)

    if len(amounts) == 1 and not rates:
        return {"amount": amounts[0]}
    if len(amounts) not in (1, 2) or len(rates) != 1:
        return None

    taxable_net = _taxable_net(lines)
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
    only_lower = _has_adjustment(full_text_norm)
    if only_lower and any(
            word in _GROSS_BONUS.sub("", _EMPLOYER_TRANSPORT_TAX.sub("", full_text_norm)) for word in _RAISES_NET):
        return None

    before_tax = _single_value(_remainders(lines, _BEFORE_TAX_LABELS))
    net_paid = _single_value(_remainders(lines, _NET_PAID_LABELS, exclude=("avant",)))
    if before_tax is None or net_paid is None:
        return None

    expected = round(before_tax - pas["amount"], 2)
    if abs(expected - net_paid) <= TOLERANCE or only_lower and net_paid < expected:
        return None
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
    if _has_adjustment(full_text_norm) or any(word in full_text_norm for word in _OTHER_PAYMENT_WORDS):
        return None
    transfers = _remainders([line for line in lines if line_amounts(line)], _TRANSFER_LABELS)
    net_paid = _single_value(_remainders(lines, _NET_PAID_LABELS, exclude=("avant", "virement")))
    # A second line, even one we do not understand, may be the rest of the pay.
    if (net_paid is None or len(transfers) != 1 or len(line_amounts(transfers[0])) != 1
            or not _only_filler_words(transfers[0], _TRANSFER_WORDS)):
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
    payslip mentions money paid on top of it (expenses, bonus, benefits...).
    PAYSLIP_GROSS_CONTRIB_MISMATCH: gross - contributions is not the net. Also
    skipped when contributions are detailed apart (CSG, health cover...).

    Example:
        gross 3 200,00, contributions 704,00, net before tax 3 496,00
        -> Flag(critical, PAYSLIP_NET_EXCEEDS_GROSS)
    """
    paid_to_employee = _EMPLOYER_TRANSPORT_TAX.sub("", full_text_norm)
    if any(word in paid_to_employee for word in _ADDITION_WORDS):
        return None
    before_tax = _single_value(_remainders(lines, _BEFORE_TAX_LABELS))
    # "Salaire brut de base" leaves out the overtime: not the gross pay.
    gross = _single_value(
        _remainders(lines, _GROSS_LABELS, exclude=_YEAR_TO_DATE_WORDS + ("base", "horaire", "imposable")),
        extra=frozenset({"mensuel", "total"}))
    if before_tax is None or not gross:
        return None
    if before_tax > gross * _NET_OVER_GROSS:
        return Flag(
            severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
            code="PAYSLIP_NET_EXCEEDS_GROSS",
            message=f"Net before tax ({before_tax:.2f}) is above the gross pay ({gross:.2f}).",
            details={"net_before_tax": before_tax, "gross": gross},
        )

    contributions = _single_value(_remainders(lines, _CONTRIBUTION_LABELS))
    if contributions is None or _has_adjustment(full_text_norm) or any(
            word in full_text_norm for word in _CONTRIBUTION_DETAILS):
        return None
    expected = round(gross - contributions, 2)
    if abs(expected - before_tax) <= TOLERANCE:
        return None
    return Flag(
        severity="critical",  # same reasoning as PAYSLIP_NET_MISMATCH
        code="PAYSLIP_GROSS_CONTRIB_MISMATCH",
        message=(f"Gross pay ({gross:.2f}) minus the employee's contributions "
                 f"({contributions:.2f}) is {expected:.2f}, not the net before tax "
                 f"shown ({before_tax:.2f})."),
        details={"gross": gross, "contributions": contributions,
                 "net_before_tax": before_tax, "expected": expected},
    )


def check_taxable_cumul(lines: list[str], full_text_norm: str) -> Flag | None:
    """PAYSLIP_TAXABLE_EXCEEDS_CUMUL: one month cannot exceed the year so far.

    Skipped when an earlier month is corrected on this payslip.
    """
    if any(word in full_text_norm for word in _CORRECTION_WORDS):
        return None
    month = _taxable_net(lines)
    year = _single_value(_remainders(lines, _TAXABLE_CUMUL_LABELS, exclude=("precedent", "anterieur")))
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


def _cells(words: list[tuple]) -> list[list[tuple]]:
    """The words of a row grouped by column: a gap wider than a space starts a new cell."""
    cells = [[words[0]]]
    for previous, word in zip(words, words[1:]):
        # An ordinary space is ~0.25-0.3 em; a column gap is wider.
        if word[0] - previous[2] > 0.5 * max(word[3] - word[1], 1.0):
            cells.append([])
        cells[-1].append(word)
    return cells


def _cumul_column(cells: list[list[tuple]]) -> tuple[float, float] | None:
    """Where the columns "Mois" and "Cumul annuel" start, when the row is such a header."""
    if len(cells) < 2:
        return None
    month, year = (_normalize(" ".join(word[4] for word in cell)) for cell in cells[-2:])
    return (cells[-2][0][0], cells[-1][0][0]) if month == "mois" and year in ("cumul", "cumul annuel") else None


def _without_cumul(cells: list[list[tuple]], columns: tuple[float, float]) -> list[list[tuple]]:
    """The row without its amount of the year so far.

    Only when both columns are filled: an amount below "Mois", another one below
    "Cumul". A row with a single amount, or with a base and an amount, is whole.
    """
    month, year = columns
    amounts = [line_amounts(" ".join(word[4] for word in cell)) for cell in cells[-2:]]
    ends = [cell[-1][2] for cell in cells[-2:]]
    if len(cells) > 2 and all(amounts) and month < ends[0] <= year < ends[1]:
        return cells[:-1]
    return cells


def page_lines(page: fitz.Page, month_only: bool = False) -> list[str]:
    """The visual rows of one page, top to bottom (see visual_lines)."""
    lines, columns = [], None
    for row in visual_rows(page.get_text("words")):
        cells = _cells(row["words"])
        if month_only:
            columns = _cumul_column(cells) or columns
            cells = _without_cumul(cells, columns) if columns else cells
        lines.append("   ".join(" ".join(word[4] for word in cell) for cell in cells))
    return lines


def visual_lines(file_path: str, month_only: bool = False) -> list[str] | None:
    """The PDF's text as a reader sees it: one string per visual row.

    Payroll software lays a payslip out as a table: label in one column,
    base / rate / amount in others. PyMuPDF's plain text emits each cell on
    its own line, so "Net payé" and its amount end up on different lines
    and nothing could be checked. Grouping words by vertical position puts
    the row back together.

    Words separated by a column gap are joined with three spaces, words
    separated by an ordinary space with one: the thousands separator in
    _AMOUNT_RE accepts a single space only, so two columns ("35" | "100,00")
    can never be glued into one amount ("35 100,00").

    Args:
        file_path: Path to the PDF.
        month_only: Leave out the column of the year so far, below a header
            "Rubrique | Mois | Cumul annuel" ("Net payé   2 217,14   6 651,42").

    Returns:
        The rows of every page, top to bottom, or None if the file cannot
        be opened (the caller then falls back to the plain text).

    Example:
        Cells "Net payé en euros" (x=40) and "2 217,14" (x=480) on the same
        baseline give the row "Net payé en euros   2 217,14".
    """
    try:
        doc = fitz.open(file_path)
    except Exception:
        return None
    try:
        return [line for page in doc for line in page_lines(page, month_only)]
    except Exception as exc:
        logger.debug("payslip: visual rows failed: %s", exc)
        return None
    finally:
        doc.close()


def analyze_payslip(pdf_data) -> ModuleResult:
    """Run the payslip arithmetic and date checks.

    Score 100 with low confidence when nothing was checkable (silence, not
    suspicion), same convention as the arithmetic module. Never raises.
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="payslip", flags=[], score=100, confidence=0.5)

    text = "\n".join(getattr(pdf_data, "text_by_page", []) or [])
    # Visual rows when the file can be read (table layouts), plain text
    # lines otherwise.
    lines = visual_lines(getattr(pdf_data, "file_path", ""), month_only=True) or [
        line for line in text.splitlines() if line.strip()]
    full_text_norm = _normalize(text)
    flags: list[Flag] = []
    confidence = 1.0

    try:
        pas = read_pas_line(lines)
        for check in (lambda: check_net(lines, full_text_norm, pas),
                      lambda: check_pas_rate(pas),
                      lambda: check_transfer(lines, full_text_norm),
                      # A net mismatch already questions these nets: one wrong
                      # figure must not count twice.
                      lambda: None if any(f.code == "PAYSLIP_NET_MISMATCH" for f in flags)
                      else check_gross(lines, full_text_norm),
                      lambda: check_taxable_cumul(lines, full_text_norm),
                      lambda: check_paid_before_period(full_text_norm)):
            flag = check()
            if flag is not None:
                flags.append(flag)
        checked_anything = pas is not None
    except Exception as exc:
        logger.warning("payslip: checks failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return ModuleResult(module="payslip", flags=[], score=100, confidence=0.3)

    if not checked_anything:
        confidence = 0.3

    score = 100
    for f in flags:
        score -= {"low": 5, "medium": 15, "high": 30, "critical": 50}.get(f.severity, 0)
    return ModuleResult(module="payslip", flags=flags, score=max(0, score),
                        confidence=confidence)
