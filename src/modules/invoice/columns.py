"""
The sums of an invoice printed side by side, under the titles of their columns (issue #403).

    Total HT      TVA        Total TTC          a title row: one net, the VAT, one total
    1 000,00      200,00     1 200,00           1 000 + 200 = 1 200

checks.py reads one label and its amount per row; here the title is above the
amount, so each figure is matched to a title by its place on the page. The finding is
the same one, ARITH_VISIBLE_TOTALS_MISMATCH: soft, it asks for a check.

A table of articles with these three columns is read too: every row must add up.
What an honest page may print (a quantity, a discount, a VAT rate without its "%") is
tried before a row is said to be wrong, and a difference printed anywhere else on the
page explains itself: shipping, a deposit, a previous balance, whatever its name.

shortcut: the titles reading.py knows, amounts with cents or a currency. Extend when real
invoices with other titles are missed.
"""

import logging
import re
from itertools import chain
from typing import NamedTuple

import fitz

from src.models import Flag
from src.modules.shared.digital_page import _is_digital_native_page
from src.modules.invoice.checks import MAX_CHARGES_COMBINED, MAX_VAT_RATE
from src.modules.invoice.reading import (
    ANY_MONEY, CHARGE, CURRENCY_CODE, MAX_ROW_LENGTH, MONEY, NOTICE, NOT_TAXED, OUTSIDE_THE_NET, PERCENT,
    SAME_CODE, cell_readings, label_kind, parse_amount,
)
from src.modules.shared.page_rows import Cell, line_percents, normalize, page_cells, row_text

logger = logging.getLogger(__name__)

SLACK = 0.05                # the three figures are rounded one by one, francs to 5 centimes
WHOLE_SLACK = 1.0           # printed without cents, as in checks.py
SLACK_PER_ROW = 0.01        # a total adds up the roundings of its rows
MAX_SLACK = 0.01            # of the total, however many articles there are
TITLE_ROWS = 3              # "Montant" / "TVA" / "(EUR)", one above the other
MAX_TITLE_LENGTH = 60       # a longer text is a sentence
MAX_AMOUNTS_TRIED = 12      # a row or a page with more amounts explains any difference
MAX_WRONG_ROWS = 5          # more wrong rows than that: the columns were misread
MAX_COLUMNS = 30            # a wider row is no invoice, and slow to read
COMMON_RATES = (20, 10, 5.5, 2.1, 21, 19, 8.1, 7.7, 7, 6, 9)      # to know a net that holds its VAT

_RATE_TITLE = re.compile(r"^(?!.*\b(?:montant|amount)\b).*(?:\b(?:taux|rate)\b|%)")
_BASE_TITLE = re.compile(r"(?:montant )?bases?(?: (?:de )?(?:la )?(?:ht|h\.t\.?|tva|t\.v\.a\.?|hors taxes?|eur))*")
_NEGATIVE = re.compile(r"[-–−(]\s?[€$£]?\s?\d|\d\s?[-–−)]$")


class Sums(NamedTuple):
    """One row below the titles. `others`: its amounts in other columns; `counts`: its other numbers.

    `rounding`: how far the printed total may be from the exact one.
    """
    net: float
    vat: float
    gross: float
    others: list[float]
    counts: list[float]
    text: str
    rounding: float


class Printed(NamedTuple):
    """What the whole document prints, each amount with its row.

    `charged`: the amounts of the rows that name shipping, a deposit, a tax outside the net...
    `untaxed`: it speaks of an exemption, or of a VAT owed by the customer.
    """
    amounts: list[tuple[str, float]]
    charged: list[tuple[str, float]]
    untaxed: bool


def _title_kind(cell: Cell) -> str:
    """What a column holds: "net", "vat", "gross", "rate", "base" (what a VAT is computed on) or anything else.

    Example:
        "Montant TVA 20 %" and "Montant / Taux TVA" -> "vat", "Taux TVA" and "TVA (%)" -> "rate"
    """
    if len(cell.text) > MAX_TITLE_LENGTH:
        return "other"
    text = PERCENT.sub("", cell.text).strip(" :")
    if _BASE_TITLE.fullmatch(text):
        return "base"
    kind = label_kind(text)
    return "rate" if kind == "vat" and _RATE_TITLE.search(text) else kind


def _stacked(rows: list[list[Cell]]) -> list[Cell]:
    """The titles of a few rows, the words printed one above the other put together.

    Example:
        "Total HT | Montant", and "TVA" printed below "Montant" -> "Total HT | Montant TVA"
    """
    titles: list[Cell] = []
    for cell in chain.from_iterable(rows):
        above = next((i for i, title in enumerate(titles) if cell.left < title.right and title.left < cell.right), None)
        if above is None:
            titles.append(cell)
        else:
            title = titles[above]
            titles[above] = Cell(f"{title.text} {cell.text}", min(title.left, cell.left), max(title.right, cell.right))
    return sorted(titles, key=lambda title: title.left)


def _column_kinds(titles: list[Cell]) -> list[str] | None:
    """The kind of each column, when the titles name one net, then the VAT, then one total.

    A summary by VAT rate may stand on the same row: only the VAT between the two counts.
    """
    kinds = [_title_kind(title) for title in titles]
    for name, substitute in (("gross", "total"), ("net", "base")):
        if name not in kinds:
            kinds = [name if kind == substitute else kind for kind in kinds]
    if kinds.count("net") != 1 or kinds.count("gross") != 1:
        return None
    net, gross = kinds.index("net"), kinds.index("gross")
    kinds = [kind if kind != "vat" or net < i < gross else "other" for i, kind in enumerate(kinds)]
    return kinds if "vat" in kinds else None


def _read_titles(rows: list[list[Cell]], last: int) -> tuple[list[Cell], list[str]] | None:
    """The titles that end on this row, and the kind of each column."""
    for height in range(1, min(TITLE_ROWS, last + 1) + 1):
        first = last - height + 1
        if any(ANY_MONEY.search(cell.text) for cell in rows[first]):
            return None
        titles = _stacked(rows[first:last + 1])
        if kinds := _column_kinds(titles):
            return titles, kinds
    return None


def _column_of(cell: Cell, titles: list[Cell]) -> int | None:
    """The title above a cell: the one it overlaps most, None when it is below none."""
    shared = [min(cell.right, title.right) - max(cell.left, title.left) for title in titles]
    best = max(range(len(titles)), key=shared.__getitem__)
    return best if shared[best] > 0 else None


def _signed_amount(text: str) -> float | None:
    """The amount of a cell that holds nothing else: "1 200,00 €", "-20,00", "(20,00)"."""
    money = ANY_MONEY.findall(text)
    if len(money) != 1 or re.search(r"[a-z%]", CURRENCY_CODE.sub("", text)):
        return None
    return -parse_amount(money[0]) if _NEGATIVE.search(text) else parse_amount(money[0])


def _read_sums(row: list[Cell], titles: list[Cell], kinds: list[str]) -> Sums | None:
    """The figures of a row, None when it has no net, VAT or total, or two in one column.

    A VAT column may be empty: one column per rate, or the rate itself beside its amount.
    """
    found: dict[str, list[float]] = {"net": [], "vat": [], "gross": []}
    others, counts = [], []
    cents = False
    for cell in row:
        amount = _signed_amount(cell.text)
        column = _column_of(cell, titles)
        kind = kinds[column] if column is not None else ""
        if amount is not None and kind in found:
            found[kind].append(amount)
            cents = cents or bool(re.search(MONEY, cell.text))
        elif amount is not None:
            others.append(amount)
        else:
            counts += cell_readings(cell.text.removeprefix("x").strip())        # "3", "2 nuits", "x3"
    if [len(found["net"]), len(found["gross"])] != [1, 1] or not 1 <= len(found["vat"]) <= kinds.count("vat"):
        return None
    codes = chain.from_iterable(CURRENCY_CODE.findall(cell.text) for cell in (*titles, *row))
    if len({SAME_CODE.get(code, code) for code in codes}) > 1:
        return None                     # two currencies: not one sum
    return Sums(found["net"][0], sum(found["vat"]), found["gross"][0], others, counts, row_text(row),
                SLACK if cents else WHOLE_SLACK)


def _reached(start: float, target: float, amounts: list[float], slack: float) -> bool:
    """True when adding or taking away a few of the amounts leads from one figure to the other."""
    known = {(start, 0)}
    for amount in amounts:
        known |= {(value + sign * amount, count + 1) for value, count in known if count < MAX_CHARGES_COMBINED
                  for sign in (1, -1)}
    return any(abs(value - target) <= slack for value, _ in known)


def _slack(sums: Sums, rows: int) -> float:
    """How far the total may be from the sum: prices rounded one by one, then multiplied, give a cent per article."""
    if sums.rounding == WHOLE_SLACK:
        return max(WHOLE_SLACK, min(WHOLE_SLACK * rows, MAX_SLACK * abs(sums.gross)))
    return sums.rounding + SLACK_PER_ROW * rows + min(SLACK_PER_ROW * max(sums.counts, default=0), MAX_SLACK * abs(sums.gross))


def _adds_up(sums: Sums, slack: float) -> bool:
    """Net + VAT = total. A credit note may print its minus on the total only."""
    return any(abs(net + vat - gross) <= slack for net, vat, gross in (sums[:3], map(abs, sums[:3])))


def _explained(sums: Sums, printed: Printed, slack: float) -> bool:
    """True when what the page prints may explain the difference."""
    net, vat, gross = (abs(amount) for amount in sums[:3])
    # The VAT column may hold the rate, the net and the VAT may be those of one article.
    for count in chain((1,), sums.counts, sums.others):
        totals = [count * (net + vat), count * net + vat] + [count * net * (1 + vat / 100)] * (vat <= MAX_VAT_RATE)
        if any(abs(total - gross) <= slack for total in totals):
            return True
    if any(abs(net * (1 - percent / 100) + vat - gross) <= slack for percent in line_percents(sums.text)):
        return True                     # a discount
    if abs(net - gross) <= slack and (printed.untaxed or any(
            abs(gross * rate / (100 + rate) - vat) <= slack for rate in COMMON_RATES)):
        return True                     # the VAT is owed by the customer, or is in both
    if any(abs(amount - abs(net + vat - gross)) <= slack for row, amount in printed.amounts if row != sums.text):
        return True
    amounts = [abs(amount) for amount in sums.others if amount]
    amounts += [amount for row, amount in printed.charged if amount and row != sums.text]
    return len(amounts) > MAX_AMOUNTS_TRIED or _reached(net + vat, gross, amounts, slack)


def _tables(rows: list[list[Cell]]) -> list[list[Sums]]:
    """The rows below each title row, down to a text printed in one of the three columns.

    A table where a row has a net or a VAT and no total is left out: a discount, an
    exempt part, or a summary by rate beside the total of all.
    """
    tables: list[list[Sums]] = []
    titles: list[Cell] = []
    kinds: list[str] = []
    for i, row in enumerate(rows):
        if len(row) > MAX_COLUMNS:
            titles = []
        elif found := _read_titles(rows, i):
            titles, kinds = found
            tables.append([])
        elif titles:
            below = [(kinds[column], cell.text) for cell in row if (column := _column_of(cell, titles)) is not None]
            filled = {kind for kind, text in below if _signed_amount(text) is not None}
            words = any(kind in ("net", "vat", "gross") and re.search(r"[a-z]{2}", CURRENCY_CODE.sub("", text))
                        for kind, text in below)
            if "gross" not in filled and ("net" in filled or "vat" in filled and not words):
                titles = []
                tables.pop()
            elif words:
                titles = []             # another block starts
            elif sums := _read_sums(row, titles, kinds):
                tables[-1].append(sums)
    return tables


def _wrong_row(table: list[Sums], printed: Printed) -> Sums | None:
    """The first row that nothing explains. None when no row is right and several are wrong: misread columns."""
    # Under the sums, a row without a possible VAT is something else: a payment schedule.
    rows = [sums for sums in table if abs(sums.vat) <= abs(sums.net) * MAX_VAT_RATE / 100] or table
    wrong = list({sums[:3]: sums for sums in rows if not _adds_up(sums, _slack(sums, len(rows)))}.values())
    if len(wrong) > (MAX_WRONG_ROWS if any(_adds_up(sums, _slack(sums, len(rows))) for sums in rows) else 1):
        return None
    return next((sums for sums in wrong if not _explained(sums, printed, _slack(sums, len(rows)))), None)


def check_columns(pages: list[list[list[Cell]]]) -> Flag | None:
    """The first row whose net and VAT do not make its total.

    Example:
        Titles "Total HT | TVA | Total TTC", then "1 000,00 | 200,00 | 4 200,00"
        -> Flag(critical, ARITH_VISIBLE_TOTALS_MISMATCH, details={"net": 1000.0,
                "vat": 200.0, "gross": 4200.0, "expected": 1200.0})
    """
    # Cut: a longer text is slow to read, and its numbers too big for a float
    pages = [[[cell._replace(text=normalize(cell.text)[:MAX_ROW_LENGTH]) for cell in row] for row in rows] for rows in pages]
    tables = [table for rows in pages if any(_title_kind(cell) == "vat" for row in rows for cell in row)
              for table in _tables(rows)]
    if not any(tables):
        return None
    texts = [row_text(row) for rows in pages for row in rows]
    amounts = [(text, parse_amount(money)) for text in texts for money in ANY_MONEY.findall(text)]
    printed = Printed(amounts, [(text, amount) for text, amount in amounts if not NOTICE.search(text)
                                and (CHARGE.search(text) or OUTSIDE_THE_NET.search(text))],
                      any(NOT_TAXED.search(text) for text in texts))
    wrong = next(filter(None, (_wrong_row(table, printed) for table in tables)), None)
    if wrong is None:
        return None
    net, vat, gross = wrong[:3]
    return Flag(
        severity="critical", code="ARITH_VISIBLE_TOTALS_MISMATCH",
        message=f"Net {net:.2f} + VAT {vat:.2f} = {net + vat:.2f}, but the total printed is {gross:.2f}",
        details={"net": net, "vat": vat, "gross": gross, "expected": round(net + vat, 2)})


def check_invoice_columns(file_path: str, page_count: int) -> list[Flag]:
    """The check on a PDF. At most one flag. Never raises. A scan is skipped, as in checks.py."""
    try:
        if not all(_is_digital_native_page(file_path, page) for page in range(page_count)):
            return []
        with fitz.open(file_path) as doc:
            flag = check_columns([page_cells(page) for page in doc])
    except Exception as exc:
        logger.warning("invoice columns: could not read %s: %s", file_path, exc)
        return []
    return [flag] if flag else []
