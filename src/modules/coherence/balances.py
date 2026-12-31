"""The balance column of a statement or of a loan schedule, checked row after row.

Each row prints an amount and the balance after it: the balance moves by that
amount. Whoever changes one row, or adds one, must redo every row below; the
place where the column no longer follows is where it was changed.
"""

import re
from collections.abc import Iterator
from typing import NamedTuple

from src.models import Flag
from src.modules.coherence.sheet import NEW_PAGE, Sheet, sums
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_SUM"

MIN_ROWS = 8                    # a column is proven by the rows that follow it
MIN_FOLLOWING = 3               # or by these only, under an opening balance: the document names the column
MAX_AMOUNTS = 5
# "1 200,00", "1.200,00", "1'200.00", "1,200.00"
_MONEY = re.compile(r"(?<![\d.,])(?:(?:\d{1,3}(?:[ .']\d{3})+|\d+),\d{2}|(?:\d{1,3}(?:[ ,']\d{3})+|\d+)\.\d{2})(?![\d.,]*\d)")
# The row starts with its date or its number in a column of its own: not a total, not
# a summary ("1 842,06   785,00   1 057,06")
_ROW = re.compile(r"^\W*(?:\d{1,2}[/.-]\d{1,2}\b|\d{4}-\d{2}|\d{1,4} {3})")
# From one page to the next, the same balance
_CARRIED = re.compile(r"^\W*(?:(?:solde )?(?:a reporter|reporte?)\b|(?:balance )?(?:carried|brought) forward\b)")
# The balance that opens or closes a table
_BALANCE = re.compile(r"^\W*(?:(?:ancien|nouveau) |(?:opening|closing|previous|new) )?(?:solde|balance)\b")
_HEADER = re.compile(r"\b(?:solde|balance|capital restant|restant du)\b")
_CUT_NUMBER = re.compile(r"(?<![\d.,/-])\d{1,3} {2,}\d{3}[.,]\d{2}(?!\d)")


class _Row(NamedTuple):
    """One line of a table: the amounts it prints, the balance after them, all in cents.

    Attributes:
        after_another_line: A line with a date or money, read as no row, stands just above.
    """
    amounts: tuple[int, ...]
    balance: int
    after_another_line: bool


def _restarts(row: _Row) -> bool:
    """True for the first row of a running total: it holds the amount of this row and nothing before."""
    return row.balance != 0 and _follows(0, row)


def _follows(before: int, row: _Row) -> bool:
    """True when the amounts lead from a balance to the next one, whatever their signs.

    Some of them do: a loan prints the payment, the interest and the capital; a
    payment abroad, its price and its fee.

    Example:
        >>> _follows(50000, _Row((1852, 30), 48118, False)), _follows(50000, _Row((1852,), 58148, False))
        (True, False)
    """
    return any(abs(abs(before + move) - row.balance) <= 1 for move in sums(row.amounts[-MAX_AMOUNTS:]))


def _tables(rows: list[str]) -> Iterator[list[_Row]]:
    """The tables of a document that have a balance on each row.

    A new page, a header or an opening balance may start another table: it does
    when its first row does not follow. So does a running total that starts
    again: the stock of the next article. A balance carried over never does.

    Example:
        "Solde au 30/09 500,00", "02/10 Loyer 200,00 300,00" -> [[_Row((0,), 50000, False), _Row((20000,), 30000, False)]]
    """
    table: list[_Row] = []
    other_line = may_start = False
    for line in rows:
        money = [int(re.sub(r"\D", "", text)) for text in _MONEY.findall(line)]
        carried = len(money) == 1 and _CARRIED.match(line)
        if carried or len(money) == 1 and _BALANCE.match(line):
            row = _Row((0,), money[0], other_line)
            may_start = not carried
        elif len(money) > 1 and _ROW.match(line):
            row = _Row(tuple(money[:-1]), money[-1], other_line)
        else:
            other_line = other_line or bool(money) or bool(_ROW.match(line))
            may_start = may_start or line == NEW_PAGE or bool(_HEADER.search(line))
            continue
        if table and (may_start or _restarts(row)) and not _follows(table[-1].balance, row):
            yield table
            table = []
        table.append(row)
        other_line = may_start = False
    yield table


def check_balances(sheet: Sheet) -> Flag | None:
    """One row breaks a column of balances that all the others follow.

    One place only, at most two rows (an amount changed, or a balance): more
    breaks mean that the last column is no balance. Silent at both ends of the
    table, and when a line with money stands next to the row (an operation
    printed another way).

    A long table proves by itself that its last column is a balance, if this
    column moves: one price on every row "follows" too. A short one has to say
    it: it starts with its opening balance.

    Example:
        "05/10 Carte 20,00 480,00", "06/10 Carte 30,00 550,00", then rows that go on from 550,00
        -> Flag(kind="balance", found="550,00")
    """
    for row in sheet.rows:
        if (start := _ROW.match(row)) and _CUT_NUMBER.search(row, start.end()):
            return None                         # "2   060,86": 2 060,86, or 60,86?
    for table in _tables(sheet.rows):
        breaks = [i for i in range(1, len(table)) if not _follows(table[i - 1].balance, table[i])]
        if not breaks:
            continue
        following = len(table) - 1 - len(breaks)
        moving = sum(table[i].balance != table[i - 1].balance for i in range(1, len(table)) if i not in breaks)
        named = table[0].amounts == (0,) and following >= MIN_FOLLOWING
        one_place = len(breaks) == 1 or breaks == [breaks[0], breaks[0] + 1]
        at_the_end = breaks[0] + 2 >= len(table)
        read_whole = not any(row.after_another_line for row in table[breaks[0]:breaks[0] + 2])
        if (named or len(table) >= MIN_ROWS) and 2 * moving > following and one_place and not at_the_end and read_whole:
            euros, cents = divmod(table[breaks[0]].balance, 100)
            found = f"{euros:,}".replace(",", " ") + f",{cents:02}"
            return finding(CODE, "balance", found, sheet.page_of(found))
    return None


CHECKS = (check_balances,)
