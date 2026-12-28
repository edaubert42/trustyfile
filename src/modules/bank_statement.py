"""
Bank statement arithmetic (issue #146, check 4 of #129).

A statement prints the same money three times: each operation, the total of
each column, and the balance those totals lead to.

    Opening balance                               1 500,00
    02/10  Rent                       750,00
    05/10  Salary                                 1 650,00
    Total                             750,00      1 650,00
    Closing balance                               2 400,00  = 1 500 + 1 650 - 750

Whoever raises the salary has to change the credit total and the closing
balance too. Two checks, in this order, and at most one flag:

  ARITH_BANK_TOTALS_MISMATCH   the operations of a column != its total
  ARITH_BANK_BALANCE_MISMATCH  opening + credits - debits != closing balance

Amounts are placed in a column by their position on the page: an amount moved
from "debit" to "credit" without touching a digit is a mismatch too.

What a finding proves: the statement does not add up. Our own misreading of an
unusual layout could look the same, so the whole statement is skipped, never
guessed, when anything is unclear: two accounts, subtotals, a balance between
the operations, an amount row without a date, an amount not under one header.
The flags are soft: they ask for a check.

Measured on 2026-12-21: the local corpus holds no French statement with this
layout, and its 4 honest US statements are all skipped (no debit / credit
columns). The guards above, not a measurement, are what limits false alarms.
"""

import logging
import re
from decimal import Decimal

import fitz

from src.models import Flag
# The text helper of page_rows and the "words -> visual rows" helper of the
# comparison of two revisions: same tables, same problem.
from src.modules.page_rows import normalize
from src.modules.revision_diff import visual_rows

logger = logging.getLogger(__name__)

TOLERANCE = Decimal("0.02")
MAX_PAGES = 20              # same cap as the upload limit

_OPENING = re.compile(r"\b(?:ancien solde|solde (?:precedent|initial|anterieur|de depart)|(?:opening|beginning|previous) balance)\b")
_CLOSING = re.compile(r"\b(?:nouveau solde|solde (?:final|de cloture)|(?:closing|ending|new) balance)\b")
_TOTAL = re.compile(r"^tota(?:l|ux)\b")
# Any other word names a part of the operations: "Total des frais", "Total carte", "Total des virements"
_TOTAL_WORDS = frozenset(("total totaux general generaux de du des d la le les l et a au en sur mouvement mouvements operation operations "
                          "ecriture ecritures montant montants mensuel mensuels mois periode compte releve eur euro euros "
                          "debit debits credit credits debiteur debiteurs debitrices crediteur crediteurs creditrices "
                          "debiter prelever payer regler transactions activity for the this period "
                          "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre").split())
# The balance the statement starts from, printed as a dated row: "01/10 Report", "01/10 Solde au 01/10"
_CARRIED_OVER = frozenset({"report", "a nouveau", "report a nouveau", "a nouveau au", "solde a nouveau", "solde reporte", "solde", "solde au"})
_DATED = re.compile(r"^\d{1,2}[/.\- ]\d{1,2}\b")
_SHOP = re.compile(r"\bnew balance\b")       # a dated row: the balance, or shoes?
_DASHES = ("-", "–", "—", "−")

_AMOUNT = re.compile(r"([-+]?)\s?(\d{1,3}(?:[ .]\d{3})+|\d+),(\d{2})|([-+]?)\s?(\d{1,3}(?:,\d{3})+|\d+)\.(\d{2})")
_SIDE = re.compile(r"^(debit|credit)s?(?: \(?(?:€|eur|euros?)\)?)?$")      # "Débits (EUR)" -> debit
_CURRENCY = re.compile(r"\s*(?:€|eur|euros?)$")


class _Unclear(Exception):
    """The layout cannot be read for sure: say nothing about this statement."""


def _cells(row: dict) -> list[tuple[str, float, float]]:
    """The cells of a visual row: (normalized text, left, right).

    Words separated by an ordinary space belong to one cell, "1 650,00" is one
    amount. A wider gap starts a new column.
    """
    cells: list[list] = []
    for x0, y0, x1, y1, text, *_ in row["words"]:
        if cells and x0 - cells[-1][2] <= 0.5 * max(y1 - y0, 1.0):
            cells[-1][0] += " " + text
            cells[-1][2] = x1
        else:
            cells.append([text, x0, x1])
    return [(" ".join(normalize(text).split()), x0, x1) for text, x0, x1 in cells]


def _amount(text: str) -> Decimal | None:
    """The amount a cell holds, None when it holds anything else.

    Example:
        >>> _amount("1 650,00 eur"), _amount("2,900.00"), _amount("05/10/2026")
        (Decimal('1650.00'), Decimal('2900.00'), None)
    """
    match = _AMOUNT.fullmatch(_CURRENCY.sub("", text))
    if not match:
        return None
    sign, units, cents = match.groups()[:3] if match[3] else match.groups()[3:]
    return Decimal(f"{sign}{re.sub(r'[^0-9]', '', units)}.{cents}")


def _header(cells: list[tuple]) -> dict[str, tuple[float, float]] | None:
    """The columns of a header row holding "debit" and "credit", else None."""
    columns = {_SIDE.sub(r"\1", text): (x0, x1) for text, x0, x1 in cells}
    return columns if {"debit", "credit"} <= columns.keys() else None


def _column_amounts(cells: list[tuple], header: dict) -> dict[str, Decimal]:
    """The debit and credit amounts of a row, by the column they stand under.

    An amount under another column (a running balance) is left out. One that
    is under no header, or under two, raises _Unclear: attributed to the
    nearest column, it would make an honest statement look wrong. So does a
    figure we cannot read ("750,00 *") in the debit or credit column.
    """
    found: dict[str, Decimal] = {}
    columns = [{name for name, (left, right) in header.items() if x0 <= right and x1 >= left}
               for _text, x0, x1 in cells]
    for i, (text, *_) in enumerate(cells):
        amount = _amount(text)
        above = list(columns[i])
        if text in _DASHES:
            # Alone in its column, "-" means nothing there. Next to an amount, a minus?
            for j in (i - 1, i + 1):
                if (0 <= j < len(cells) and _amount(cells[j][0]) is not None
                        and (not above or columns[i] & columns[j])):
                    raise _Unclear("a dash that may be a minus sign")
        if amount is None:
            if {"debit", "credit"} & set(above) and re.search(r"\d", text):
                raise _Unclear("a figure that is not an amount")
            continue
        if len(above) != 1 or above[0] in found:
            raise _Unclear("an amount that is not under one column")
        if above[0] in ("debit", "credit"):
            found[above[0]] = amount            # signed: a reversal is "-50,00"
    return found


def _balance(cells: list[tuple], header: dict) -> tuple[Decimal, str]:
    """A balance and its column. Negative in the debit one or if printed "-"."""
    columns = _column_amounts(cells, header)
    if len(columns) != 1:
        raise _Unclear("a balance without one amount")
    (side, amount), = columns.items()
    words = " ".join(text for text, *_ in cells)
    if "debiteur" in words and side == "credit" and amount >= 0:
        raise _Unclear("a debit balance in the credit column")
    return (-abs(amount) if side == "debit" else amount), side


def _read(rows: list[list[tuple]]) -> dict | None:
    """Opening, closing, printed totals and sums of the operations.

    Returns None when the page set holds no such statement.

    Raises:
        _Unclear: The statement cannot be read for sure.
    """
    header, opening, opening_side, closing, totals = None, None, None, None, None
    sums = {"debit": Decimal(0), "credit": Decimal(0)}
    for cells in rows:
        found = _header(cells)
        if found:
            header = found                       # repeated on each page
            continue
        if not header:
            continue
        text = " ".join(cell for cell, *_ in cells)
        amounts = _column_amounts(cells, header)
        words = re.findall(r"[a-z]+", text)
        if _DATED.match(text) and _SHOP.search(text):
            raise _Unclear("a balance, or a purchase")
        carried_over = " ".join(words) in _CARRIED_OVER and bool(amounts)
        if carried_over and any(sums.values()):
            raise _Unclear("a balance between the operations")
        if carried_over or _OPENING.search(text):
            if opening is not None:
                raise _Unclear("two accounts")
            opening, opening_side = _balance(cells, header)
        elif _CLOSING.search(text):
            if closing is not None:
                raise _Unclear("two accounts")
            closing, _side = _balance(cells, header)
        elif not amounts:
            continue
        elif _DATED.match(text):
            if totals or closing is not None:
                raise _Unclear("operations after the total")
            for side, amount in amounts.items():
                sums[side] += amount
        elif _TOTAL.match(text) and totals is None and _TOTAL_WORDS.issuperset(words):
            totals = amounts
        else:
            raise _Unclear("an amount that is neither an operation nor the total")
    if not header or not totals or not any(sums.values()):
        return None
    if len(totals) == 1 and abs(abs(*totals.values()) - abs(sums["debit"] - sums["credit"])) <= TOLERANCE:
        totals = {}                              # one figure for both columns: the purchases less the refunds
    elif totals.get("debit") == totals.get("credit") and any(
            abs(abs(totals["debit"]) - abs(sums[side]) - abs(balance)) <= TOLERANCE for side in sums for balance in (opening, closing) if balance is not None):
        totals = {}                              # a ledger: a balance is counted on each side, to make them equal
    return {"opening": opening, "opening_side": opening_side, "closing": closing, "sums": sums,
            # A side without a printed total has nothing to be compared with.
            "totals": {side: totals.get(side, sums[side]) for side in sums}}


def _total_without_opening(statement: dict) -> Decimal | None:
    """The total of the operations, when the one printed also counts the opening balance.

    None when it does not. A debit total is positive when it adds to what is owed.

    Example:
        Overdrawn by 1 500, debits 836,40, "Total 2 336,40" -> 836.40
    """
    opening, closing, totals = statement["opening"], statement["closing"], statement["totals"]
    operations = statement["sums"][statement["opening_side"]]
    if statement["opening_side"] == "credit":
        return operations if abs(totals["credit"] - operations - opening) <= TOLERANCE else None

    def fits(debits: Decimal) -> bool:
        return abs(abs(totals["debit"]) - abs(debits - opening)) <= TOLERANCE

    if fits(abs(operations)):               # "-836,40" is how some banks print a debit
        return abs(operations)
    # Or a sum of reversals: the closing balance, when there is one, must agree.
    if fits(operations) and (
            closing is None or abs(opening + totals["credit"] - operations - closing) <= TOLERANCE):
        return operations
    return None


def check_bank_statement(file_path: str) -> list[Flag]:
    """Flag a bank statement whose amounts do not add up.

    Args:
        file_path: Path to the PDF file. Any document can be given: one
            without a debit and a credit column is not a statement.

    Returns:
        At most one critical (soft) flag. Never raises.

    Example:
        The salary and the closing balance raised by 1 000, the total left at
        4 550,00 -> [Flag(critical, ARITH_BANK_TOTALS_MISMATCH, details={
            "side": "credit", "operations": 5550.0, "printed": 4550.0})]
    """
    try:
        with fitz.open(file_path) as doc:
            rows = [_cells(row) for page in doc.pages(0, min(len(doc), MAX_PAGES))
                    for row in visual_rows(page.get_text("words"))]
        statement = _read(rows)
    except _Unclear as reason:
        logger.debug("bank statement skipped: %s", reason)
        return []
    except Exception as exc:
        logger.warning("bank statement: could not read %s: %s", file_path, exc)
        return []
    if statement is None:
        return []

    # Critical but SOFT, like PAYSLIP_NET_MISMATCH: alone it lands in REVIEW.
    totals, opening = statement["totals"], statement["opening"]
    if opening and (total := _total_without_opening(statement)) is not None:
        totals[statement["opening_side"]] = total
    for side, operations in statement["sums"].items():
        # Some banks print every debit with a "-", the total not always.
        gap = abs(operations) - abs(totals[side]) if side == "debit" else operations - totals[side]
        if abs(gap) > TOLERANCE:
            return [Flag(
                severity="critical", code="ARITH_BANK_TOTALS_MISMATCH",
                message=(f"The {side} operations add up to {operations:.2f}, "
                         f"the printed total is {totals[side]:.2f}"),
                details={"side": side, "operations": float(operations), "printed": float(totals[side])})]
    if opening is None or statement["closing"] is None:
        return []
    before_debits = opening + totals["credit"]
    expected = before_debits - abs(totals["debit"])
    # A negative debit total is that "-" convention, or more reversals than
    # debits: both readings are accepted.
    if any(abs(value - statement["closing"]) <= TOLERANCE
           for value in (expected, before_debits - totals["debit"])):
        return []
    return [Flag(
        severity="critical", code="ARITH_BANK_BALANCE_MISMATCH",
        message=(f"Opening balance and operations lead to {expected:.2f}, "
                 f"the closing balance printed is {statement['closing']:.2f}"),
        details={"expected": float(expected), "printed": float(statement["closing"])})]
