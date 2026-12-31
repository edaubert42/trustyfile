"""The statement of a payment card: a line of balances, the operations, their total.

    Previous balance    New credits     New debits      New balance
         900,00     -      900,00    +     350,00    =     350,00
    12 March              Payment received                 900,00
                                                               CR
    14 March              Train                            250,00
    15 March              Restaurant                       100,00
    Total                                                  350,00

The debits are printed three times: one by one, as a total, in the line of balances.
Whoever changes an operation leaves the two others as they were. The credits prove that
the rows were read: they must make those of the line of balances, or nothing is said.
"""

import re
from itertools import accumulate
from typing import NamedTuple

from src.models import Flag
from src.modules.coherence.sheet import Sheet
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_SUM"

NEAR = 20.0                     # points between the right edges of one column: a longer amount typed in place sticks out
MAX_CREDITS = 8                 # in one list: their sums are all tried
MAX_ROW = 200                   # characters of a row that is searched: a hostile page may hold thousands of terms
_MONEY = r"(?:\d{1,3}(?:[ .,']\d{3}){1,3}|\d{1,9})[.,]\d{2}(?: ?(?:€|\$|£|eur|euros?))?(?![\d.,])"
# The whole row: "900,00 - 900,00 + 350,00 = 350,00", then the amount due. Not a part of "2 x 12,50 + 3,00 = 28,00"
_CALCULATION = re.compile(rf"(?P<terms>{_MONEY}(?: *[-+] *{_MONEY}){{1,5}}) *= *(?P<result>-? ?{_MONEY})(?:   (?:{_MONEY}|€|eur))*")
_TERM = re.compile(rf"([-+]?) *({_MONEY})")
_AMOUNT = re.compile(_MONEY)
_GIVEN_BACK = re.compile(rf"- ?{_MONEY}|{_MONEY} ?(?:-|cr)")
_DATED = re.compile(r"^\d{1,2}(?:[/.-]\d{1,2}\b|(?:er)? [a-z]{3,9}\b)")
_BALANCE = re.compile(r"\b(?:solde|balance|saldo)\b")
_CREDIT_MARK = "cr"             # in its own column, or alone under an amount: money given back


class _Operations(NamedTuple):
    """The operations above one total, in cents. `printed` is the total as the page writes it."""
    printed: str
    total: int
    before: int                 # the total above this one, which may go on from it
    debits: int
    credits: tuple[int, ...]

    @property
    def add_up(self) -> bool:
        """The total takes off the refunds or not, and leaves out the payment of the last statement."""
        taken_off = {0}
        for credit in self.credits:
            taken_off |= {credit + others for others in taken_off}
        return not taken_off.isdisjoint((self.debits - self.total, self.debits - self.total + self.before))


def _cents(text: str) -> int:
    """
    Example:
        >>> _cents("1 200,50 eur"), _cents("- 1,200.50")
        (120050, -120050)
    """
    return int(re.sub(r"\D", "", text)) * (-1 if text.startswith("-") else 1)


def _calculations(sheet: Sheet) -> list[tuple[int, list[str], str]]:
    """The sums written with their signs, alone on their row: (row, its terms, its result), as printed.

    Example:
        "900,00 - 900,00 + 350,00 = 350,00" on the first row -> [(1, ["900,00", "-900,00", "+350,00"], "350,00")]
    """
    found, above = [], ""
    for i, row in enumerate(sheet.rows):
        if "=" in row and len(row) <= MAX_ROW and not above.endswith(("+", "-")):
            if match := _CALCULATION.fullmatch(re.sub(r"[–—−]", "-", row)):
                found.append((i, [sign + amount for sign, amount in _TERM.findall(match["terms"])], match["result"]))
        above = row
    return found


def check_written_sum(sheet: Sheet) -> Flag | None:
    """A sum written with its signs whose result is wrong. Not judged with a "CR" under it: one of its terms is negative.

    Example:
        "900,00 - 900,00 + 350,00 = 1 350,00" -> Flag(kind="product", found="1 350,00")
    """
    for row, terms, result in _calculations(sheet):
        under = "".join(sheet.rows[row + 1:row + 2]).split()
        if abs(sum(map(_cents, terms)) - _cents(result)) > 1 and set(under) != {_CREDIT_MARK}:
            return finding(CODE, "product", result, sheet.page_of(result))
    return None


def _operations(sheet: Sheet, first_row: int) -> tuple[list[_Operations], int]:
    """The operations printed under the line of balances, one item per total, and the debits after the last one.

    They end at a total of something else: printed in another column, or without an operation
    of its own (the total of two cards, the fees of the year). A fee or an interest may follow
    with no total of its own: its debits are given apart, the line of balances may count them.
    Empty when a row of their column cannot be read for sure: no date, a balance, an unknown
    mark next to the amount.
    """
    def is_total(cells: list[str]) -> bool:
        return cells[0].startswith("total") and bool(_AMOUNT.fullmatch(cells[-1]))

    rows = [(row.split("   "), places) for row, places in zip(sheet.rows, sheet.row_places)][first_row + 1:]
    column = next((places[-1][1] for cells, places in rows if places and is_total(cells)), None)
    if column is None:
        return [], 0
    lists,debits, credits, last = [], 0, [], 0
    for cells, places in rows:
        found = next((cell for cell, (_, right) in zip(cells, places)
                      if abs(right - column) <= NEAR and _AMOUNT.search(cell)), None)
        amount = found if found and _AMOUNT.fullmatch(found) else None
        given_back = bool(found and _GIVEN_BACK.fullmatch(found))
        if is_total(cells):
            if not amount or not (debits or credits):
                break
            if len(credits) > MAX_CREDITS:
                return [], 0
            lists.append(_Operations(amount, _cents(amount), lists[-1].total if lists else 0, debits, tuple(credits)))
            debits, credits, last = 0, [], 0
        elif (amount or given_back) and _DATED.match(cells[0]) and not any(map(_BALANCE.search, cells)):
            last = abs(_cents(found))
            if given_back:
                credits.append(last)
                last = 0
            debits += last
        elif found:
            return [], 0
        if _CREDIT_MARK in cells and last:
            credits.append(last)
            debits, last = debits - last, 0
    return lists, debits


def check_card_statement(sheet: Sheet) -> Flag | None:
    """The operations, their totals and the debits of the line of balances: one contradicts the two others.

    Silent when all three differ, or when the credits are not those of the line of balances:
    a row was not read, or the statement counts another way. The line of balances may count
    the debits printed after the last total (a fee, an interest), all of them or some.

    Example:
        Operations of 250,00 and 1 100,00, "Total 350,00", "900,00 - 900,00 + 350,00 = 350,00"
        -> Flag(kind="list_total", found="350,00")
    """
    row, terms = next(((row, terms) for row, terms, _ in _calculations(sheet) if len(terms) == 3), (0, []))
    lists, after = _operations(sheet, row) if terms else ([], 0)
    if not lists or sum(sum(one.credits) for one in lists) != -_cents(terms[1]):
        return None
    in_summary = terms[2].lstrip("+")
    printed, made = _cents(in_summary), sum(one.debits for one in lists)
    wrong = [one for one in lists if not one.add_up]
    if len(wrong) == 1:
        (one,) = wrong
        if printed in (made, made + after) or one._replace(debits=printed - made + one.debits).add_up:
            return finding(CODE, "list_total", one.printed, sheet.page_of(one.printed))
    elif not wrong and not made <= printed <= made + after and printed not in accumulate(one.debits for one in lists):
        return finding(CODE, "list_total", in_summary, sheet.page_of(in_summary))
    return None


CHECKS = (check_written_sum, check_card_statement)
