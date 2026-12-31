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
unusual layout could look the same, so a statement is skipped, never guessed,
when anything is unclear: two accounts in one table, subtotals, a balance on the
way that disagrees, an amount row without a date, amounts of one column that do
not end at the same place. The flags are soft: they ask for a check.

A file often holds several statements, one per month: each is read on its own.
"""

import logging
import re
from collections.abc import Iterator
from decimal import Decimal

import fitz

from src.models import Flag
# The text helper of page_rows and the "words -> visual rows" helper of the
# comparison of two revisions: same tables, same problem.
from src.modules.shared.page_rows import normalize
from src.modules.shared.page_rows import visual_rows

logger = logging.getLogger(__name__)

TOLERANCE = Decimal("0.02")
ALIGNED = 8.0                # points between the right edges of one column of amounts, a mark after one included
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
# A balance printed as an operation: "01/10 Report", "01/10 Solde au 01/10"
_CARRIED_OVER = frozenset({"report", "a nouveau", "report a nouveau", "a nouveau au", "solde a nouveau", "solde reporte", "solde", "solde au"})
_DATED = re.compile(r"^\d{1,2}[/.\- ]\d{1,2}\b")
_SOLDE = re.compile(r"^[\d/.\- ]*solde (?:(?:crediteur|debiteur) (?:au\b|en\b|de votre compte|[\d+-])|en (?:votre|notre)\b|en euros?|(?:de votre compte )?au \d)")
_DATE = re.compile(r"\b\d{1,2}([./ -])\d{2}(?:\1\d{2,4})+\b")           # or a phone number
_FIGURE = re.compile(r"^\W*(?:eur )?\d[\d ]*\W*$|\d[.,]\d{2}(?!\d)|##")    # "####": a column too narrow in a spreadsheet
_DATE_CELL = re.compile(r"\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?")
_INFORMATION = re.compile(r"\b(?:interets (?:acquis|courus)|pour information)\b")       # money that did not move
_SHOP = re.compile(r"\bnew balance\b")       # a dated row: the balance, or shoes?
_DASHES = ("-", "–", "—", "−")

_AMOUNT = re.compile(r"([-+]?)\s?(\d{1,3}(?:[ .]\d{3})+|\d+),(\d{2})|([-+]?)\s?(\d{1,3}(?:,\d{3})+|\d+)\.(\d{2})")
_SIDE = re.compile(r"^(debit|credit)s?(?: \(?(?:€|eur|euros?)\)?)?$")      # "Débits (EUR)" -> debit
_CURRENCY = re.compile(r"\s*(?:€|eur|euros?|\*)$")          # "12,50*": an operation without commission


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
    """The titles of a header row holding "debit" and "credit", from left to right, else None."""
    titles = [_SIDE.sub(r"\1", text) for text, *_ in cells]
    if titles.count("debit") != 1 or titles.count("credit") != 1:      # twice: the movements, then the balances
        return None
    return {title: (x0, x1) for title, (_text, x0, x1) in zip(titles, cells)}


def _column(header: dict, right: float) -> str | None:
    """The column where a cell ends: the last title that starts before this place."""
    return max((name for name, (left, _right) in header.items() if left <= right),
               key=lambda name: header[name][0], default=None)


def _is_dated(cells: list[tuple], header: dict) -> bool:
    """True for the row of an operation: it starts with its date, or has one in a cell of its own.

    "02.10" is a date in a column of dates, an amount elsewhere.
    """
    return bool(_DATED.match(" ".join(text for text, *_ in cells))) or any(
        _DATE_CELL.fullmatch(text) and ("/" in text or (_column(header, x1) or "date").startswith(("date", "valeur")))
        for text, _x0, x1 in cells)


def _kind(cells: list[tuple], header: dict) -> str | None:
    """What a row with an amount is: "balance", "total", "operation" or "other". None without an amount.

    Example:
        "31/10/2026 Solde créditeur 2 400,00" -> "balance", "Total carte 50,00" -> "other"
    """
    if all(_amount(text) is None for text, *_ in cells):
        return None
    text = " ".join(text for text, *_ in cells)
    words, dated = re.findall(r"[a-z]+", text), _is_dated(cells, header)
    if dated and _SHOP.search(text) and not text.startswith("new balance"):
        return "other"                           # the balance, or a purchase?
    if any(name.search(text) for name in (_OPENING, _CLOSING, _SOLDE)) or " ".join(words) in _CARRIED_OVER:
        return "balance"
    if _INFORMATION.search(text):
        return "other"
    first = bool(_TOTAL.match(text))
    if words[:1] in (["total"], ["totaux"]) and _TOTAL_WORDS.issuperset(words) and (first or len(words) > 1):
        return "total"                           # "02/10 Total 45,00": a shop
    if first:
        return "other"
    return "operation" if dated and words[:1] != ["solde"] else "other"


def _unreadable(text: str, dated: bool) -> bool:
    """True for a figure that is no amount. A sentence at the foot of the page may hold one, not end with it."""
    text = _DATE.sub("", text)
    return bool(_FIGURE.search(text)) and (
        dated or len(re.findall(r"\b[a-z]{2,}\b", text)) < 4 or bool(re.search(r"\d[.,]\d{2}$", text)))


def _column_amounts(cells: list[tuple], header: dict) -> dict[str, tuple[Decimal, float, bool]]:
    """The debit and credit amounts of a row: (amount, right edge, is it under its title).

    Amounts are aligned on their right, often past a short title: an amount
    belongs to the last title that starts before its right edge, and _aligned
    checks the column. An amount of another column (a running balance) is left
    out. Raises _Unclear for two amounts in one column, for an operation in both
    or in none, and for a figure we cannot read ("750,00 (1)").
    """
    found: dict[str, tuple[Decimal, float, bool]] = {}
    dated, elsewhere = _is_dated(cells, header), False
    in_table = dated or any(_amount(text) is not None for text, *_ in cells)       # not a page number
    columns = [{name for name, (left, right) in header.items() if x0 <= right and x1 >= left}
               for _text, x0, x1 in cells]
    for i, (text, _x0, x1) in enumerate(cells):
        amount, column = _amount(text), _column(header, x1)
        if text in _DASHES:
            # Alone in its column, "-" means nothing there. Next to an amount, a minus?
            for j in (i - 1, i + 1):
                if (0 <= j < len(cells) and _amount(cells[j][0]) is not None
                        and (not columns[i] or columns[i] & columns[j])):
                    raise _Unclear("a dash that may be a minus sign")
        if amount is None:
            if {"debit", "credit"} & {*columns[i], column if in_table else None} and _unreadable(text, dated):
                raise _Unclear("a figure that is not an amount")
        elif column in ("debit", "credit"):
            if column in found:
                raise _Unclear("two amounts in one column")
            found[column] = amount, x1, columns[i] == {column}     # signed: a reversal is "-50,00"
        elif not columns[i] and not _DATE_CELL.fullmatch(text):
            elsewhere = True
    if _kind(cells, header) == "operation":
        both = len(found) == 2 and all(amount for amount, *_ in found.values())
        if elsewhere and not found or both and not all(under for *_, under in found.values()):
            raise _Unclear("an operation in both columns, or in none")
    return found


def _aligned(found: dict[str, tuple[Decimal, float, bool]], edges: dict[str, tuple]) -> dict[str, Decimal]:
    """The amounts of a row, once compared with the rows above.

    One that is not under its title may be of a column without a title: all the
    amounts of its column must then end at the same place. `edges` keeps, for each
    column, the first and the last place, and whether all were under the title.
    """
    for side, (_amount, right, under_title) in found.items():
        first, last, all_under = edges.get(side, (right, right, True))
        edges[side] = first, last, all_under = min(first, right), max(last, right), all_under and under_title
        if last - first > ALIGNED and not all_under:
            raise _Unclear("an amount that is not under one column")
    return {side: amount for side, (amount, *_) in found.items()}


def _balance(cells: list[tuple], columns: dict[str, Decimal]) -> tuple[Decimal, str]:
    """A balance and its column. Negative in the debit one or if printed "-"."""
    if len(columns) != 1:
        raise _Unclear("a balance without one amount")
    (side, amount), = columns.items()
    words = " ".join(text for text, *_ in cells)
    if "debiteur" in words and side == "credit" and amount >= 0 or "crediteur" in words and side == "debit":
        raise _Unclear("a balance that is not in its column")
    return (-abs(amount) if side == "debit" else amount), side


def _statements(rows: list[list[tuple]]) -> Iterator[list[list[tuple]]]:
    """The statements of a file, one per account or per month.

    Another one starts at the titles that follow a total and a closing balance:
    at once, or when a balance comes next. Else these titles are the same ones,
    printed again on the next page.
    """
    start, titles, header, seen = 0, None, {}, []
    for i, cells in enumerate(rows):
        if found := _header(cells):
            header, titles = found, i
        elif header and (kind := _kind(cells, header)):
            ended = {"total", "balance"} <= set(seen)
            if titles is not None and ended and (kind == "balance" or set(seen[-2:]) == {"total", "balance"}):
                yield rows[start:titles]
                start, seen = titles, []
            elif kind == "operation" or seen:    # the opening balance does not count
                seen.append(kind)
            titles = None
    yield rows[start:]


def _read(rows: list[list[tuple]]) -> dict | None:
    """Opening, closing, printed totals and sums of the operations.

    Returns None when the page set holds no such statement.

    Raises:
        _Unclear: The statement cannot be read for sure.
    """
    header, edges, opening, first_label, named, totals = None, {}, None, None, False, None
    above = None                                 # "Nouveau solde" printed above the operations
    sums = {"debit": Decimal(0), "credit": Decimal(0)}
    balances: list[tuple[tuple, dict]] = []      # each balance after an operation, the sums when it is printed
    for cells in rows:
        found = _header(cells)
        if found:
            if totals and any(found[side] != header[side] for side in sums):
                break                            # another table
            header, edges = found, {}            # repeated on each page
            continue
        if not header:
            continue
        amounts = _aligned(_column_amounts(cells, header), edges)
        if not amounts:
            continue
        kind = _kind(cells, header)
        if kind == "balance":
            label = " ".join(text for text, *_ in cells if _amount(text) is None)
            opens = bool(_OPENING.search(label))
            if totals and (opens and opening is not None or label == first_label or "report" in label):
                break                            # the next account, open on the same day, or the total carried over
            if _CLOSING.search(label) and not opens and not any(sums.values()):
                if above is not None:
                    raise _Unclear("two accounts")
                above = _balance(cells, amounts)  # newest operations first, or both balances above them
                continue
            if opens or not any(sums.values()):
                if opening is not None:
                    raise _Unclear("two accounts")
                opening, first_label, named = _balance(cells, amounts), label, opens
                continue
            if _is_dated(cells, header) and re.findall(r"[a-z]+", label) == ["solde"]:
                raise _Unclear("a balance, or the payment of what was left")
            balances.append((_balance(cells, amounts), dict(sums)))
            if totals:
                break                            # what follows is another table: the fees, the cards
        elif kind == "operation" and not totals:
            for side, amount in amounts.items():
                sums[side] += amount
        elif kind == "total" and not totals:
            totals = amounts
        else:
            raise _Unclear("an amount that is neither an operation nor the total")
    if not header or not totals or not any(sums.values()):
        return None
    if above is not None:
        if not balances:
            balances.append((above, dict(sums)))
        elif opening is None:
            opening = above                      # another balance closes: the one above was the opening
        else:
            raise _Unclear("two closing balances")

    def leads(before: tuple, moves: dict, after: tuple) -> bool:
        return abs(before[0] + moves["credit"] - abs(moves["debit"]) - after[0]) <= TOLERANCE

    for balance, before in balances[:-1]:        # carried over to the next page, or at the end of a month
        if opening is None or not leads(opening, before, balance):
            raise _Unclear("a balance between the operations")
    if balances and balances[-1][1] != sums:
        raise _Unclear("operations after the closing balance")
    closing = balances[-1][0] if balances else None
    if opening and closing and not named and leads(closing, sums, opening):
        opening, closing = closing, opening      # printed from the last day to the first
    if len(totals) == 1 and abs(abs(*totals.values()) - abs(sums["debit"] - sums["credit"])) <= TOLERANCE:
        totals = {}                              # one figure for both columns: the purchases less the refunds
    elif totals.get("debit") == totals.get("credit") and any(
            abs(abs(totals["debit"]) - abs(sums[side]) - abs(balance[0])) <= TOLERANCE for side in sums for balance in (opening, closing) if balance):
        totals = {}                              # a ledger: a balance is counted on each side, to make them equal
    amount, side = opening or (None, None)
    return {"opening": amount, "opening_side": side, "closing": closing and closing[0], "sums": sums,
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


def _check(statement: dict, before: dict[str, Decimal]) -> Flag | None:
    """The first sum of a statement that is wrong. `before`: the totals of the statement above it in the file."""
    # Critical but SOFT, like PAYSLIP_NET_MISMATCH: alone it lands in REVIEW.
    totals, opening = statement["totals"], statement["opening"]
    if opening and (total := _total_without_opening(statement)) is not None:
        totals[statement["opening_side"]] = total
    for side, operations in statement["sums"].items():
        if before[side] and abs(abs(totals[side]) - abs(operations) - abs(before[side])) <= TOLERANCE:
            totals[side] = operations            # a total since the first page
        # Some banks print every debit with a "-", the total not always.
        gap = abs(operations) - abs(totals[side]) if side == "debit" else operations - totals[side]
        if abs(gap) > TOLERANCE:
            return Flag(
                severity="critical", code="ARITH_BANK_TOTALS_MISMATCH",
                message=(f"The {side} operations add up to {operations:.2f}, "
                         f"the printed total is {totals[side]:.2f}"),
                details={"side": side, "operations": float(operations), "printed": float(totals[side])})
    if opening is None or statement["closing"] is None:
        return None
    before_debits = opening + totals["credit"]
    expected = before_debits - abs(totals["debit"])
    # A negative debit total is that "-" convention, or more reversals than
    # debits: both readings are accepted.
    if any(abs(value - statement["closing"]) <= TOLERANCE
           for value in (expected, before_debits - totals["debit"])):
        return None
    return Flag(
        severity="critical", code="ARITH_BANK_BALANCE_MISMATCH",
        message=(f"Opening balance and operations lead to {expected:.2f}, "
                 f"the closing balance printed is {statement['closing']:.2f}"),
        details={"expected": float(expected), "printed": float(statement["closing"])})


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
        before = {"debit": Decimal(0), "credit": Decimal(0)}
        for part in _statements(rows):
            try:
                statement = _read(part)
            except _Unclear as reason:
                logger.debug("bank statement skipped: %s", reason)
                continue
            if statement is None:
                continue
            printed = dict(statement["totals"])
            if flag := _check(statement, before):
                return [flag]
            before = printed
    except Exception as exc:
        logger.warning("bank statement: could not read %s: %s", file_path, exc)
    return []
