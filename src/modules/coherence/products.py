"""A multiplication printed on the page: its result must be right.

Whoever raises the amount of one line forgets the calculation next to it:
"412 kWh   0,1952   124,30", where 80,42 is right. Two places hold one:
  - a table: quantity x unit price, base x rate. Which number multiplies which
    is learnt from the other rows, or read in the titles of the columns;
  - a sentence: "19 x 4,40 = 183,60".

An honest row may have another reason not to multiply: a discount, a free item,
a price per 100, an amount with VAT, twelve months, a rounded price. So a row
counts as wrong only when none of them gives the printed amount.
"""

import re
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from typing import NamedTuple

from src.models import Flag
from src.modules.coherence.sheet import NEW_PAGE, Sheet
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_SUM"

MAX_CELLS = 8                   # numbers of one row: more is a table of figures, not a calculation
MAX_ROWS = 2000
NEAR = 4                        # rows between two lines of one table: a description may take several
MIN_GAP = 0.01                  # of the result: under it, a figure rounded somewhere else
MIN_FITTING = 2                 # rows that multiply the same way, for the columns to be known
MAX_PLACES = 50                 # different places of the columns of one table
MAX_TITLES = 50                 # rows of titles in a document: a hostile page may repeat them on each row

_CURRENCY = r"(?:€|\$|£|us\$|eur|euros?|usd|gbp|chf|cad)"
_UNIT = (r"(?:kwh|mwh|m3|m2|ml|m|km|h|hrs?|hours?|heures?|std|stunden|j|jours?|days?|tage?|mois|months?|monate?|nuits?|nights?|"
         r"u|unites?|units?|pcs?|pces?|pieces?|stk|stuck|st|ea|each|kg|l|t|litres?|x)\.?")
_DIGITS = r"\d{1,3}(?:[ .,'’]\d{3})+(?:[.,]\d{1,6})?|\d{1,9}(?:[.,]\d{1,6})?"
_CELL = re.compile(rf"(?:{_CURRENCY} ?)?[-–−+(]? ?(?:{_CURRENCY} ?)?(?P<number>{_DIGITS}) ?(?P<percent>%)?\)? ?(?:{_CURRENCY}|{_UNIT})?(?: ?/ ?{_UNIT})?")
_FACTOR = re.compile(r"(?<![\d.,])\d{1,4}(?:[.,]\d{1,4})?(?![\d.,])")
_WITH_CENTS = re.compile(r"(?<![\d.,])\d+(?:[ .,'’]\d{3})*([.,])\d{2}(?![\d.,])")

_QUANTITY = r"(?:qte|qty|quantites?|quantity|nombre|nb|menge|anzahl|hours|heures|units|consommation|volume)\b"
_PRICE = r"(?:p\.? ?u\b|pu\b|prix|price|rate|tarif|einzelpreis|preis|e-preis|unit cost|cout unitaire)"
_AMOUNT = r"(?:montant|amount|total|gesamt|betrag|g-preis|summe)"
_TITLES = tuple(re.compile(rf"(?:^|   |\b){title}") for title in (_QUANTITY, _PRICE, _AMOUNT))
_END_OF_TABLE = re.compile(r"^(?:sous-?)?(?:total|net|subtotal|sub-total|montant total|summe|gesamt|zwischensumme|solde)\b")
# The row says why its amount is another one: a discount, a floor, a cap, a part of the month, a coefficient, a time ("5:30")
_OTHER_TERMS = re.compile(
    r"\b(?:remises?|rabais|ristourne|promo\w*|offerte?s?|gratuite?s?|discount\w*|free|rabatt|nachlass|skonto|gratis|descuento|sconto|korting|"
    r"degressi\w*|mini?|minim\w*|mindest\w*|plancher|floor|forfait\w*|flat|pauschal\w*|plafond|plafonnee? a|plafonne|cap|capped|max|maxim\w*|"
    r"massimo|hochst\w*|pro ?rata|prorat\w*|anteilig\w*|partiel\w*|partial|coef\w*|major\w*|surcharge|zuschlag\w*|multiplier)\b|-\d+ ?%|\d(?::| ?h ?)\d\d\b")
_OFFER = re.compile(r"\b([1-9]\d?) (?:pour|for|fur) (\d{1,4}(?:[.,]\d\d)?)\b")                       # "2 pour 5 eur"
# The row may count several of them without saying how many: "du 01/09 au 31/12", "carton de vin"
_SEVERAL = re.compile(
    r"\d{1,2}[/.]\d{1,2}(?:[/.]\d{2,4})?(?![\d,])|\b(?:mois|mensuel\w*|trimestr\w*|semestr\w*|ans?|annees?|annuel\w*|semaines?|jours?|nuits?|personnes?|pers|"
    r"months?|monthly|quarter\w*|years?|yearly|annual|weeks?|weekly|days?|nights?|people|jahre?|monat\w*|woche\w*|tage?|"
    r"lots?|packs?|cartons?|boites?|caisses?|palettes?|paires?|douzaines?|sachets?|box|cases?|sets?|dozen|pairs?|karton|kiste|dutzend|paar)\b")
_FOOTNOTE = re.compile(r"\*|\(\d\)")
# "19 x 4,40 (part salariale)   -83,60", "120 m3 x 11,2 = 1 344 kwh", "2 x menu 18,50   37,00", "4 % sur ca 62 000,00   2 480,00"
_WRITTEN = tuple(re.compile(rf"(?<![\d.,/:-])(?P<a>{pattern}(?P<rest>.*)$") for pattern in (
    rf"{_DIGITS}) ?(?:{_CURRENCY}|{_UNIT})? ?[x×*] ?(?P<b>{_DIGITS})(?: ?(?:{_CURRENCY}|{_UNIT}))?(?:/{_UNIT})?(?: \([a-z ]+\))?(?=   | ?=)",
    rf"\d{{1,3}}) ?[x×] [a-z][^\d]{{2,40}} (?P<b>{_DIGITS})(?: ?{_CURRENCY})?(?=   )",
    rf"\d{{1,2}}(?:[.,]\d{{1,2}})? ?%) (?:sur|de|of|von|aus)(?: [a-z.]+){{0,2}} (?P<b>{_DIGITS})(?: ?{_CURRENCY})?(?: h\.?t\.?| ttc)?(?=   | ?=)"))
_SIZE = re.compile(r" ?(?:kwh|mwh|kg|km|ml|m3|m2|m|l|litres?)\b")           # a measure right after a number
_CHAINED =re.compile(r"[-x×*+/÷(] ?$|\d[.,]\S* ?: ?$")                     # "2 x 3 x 1,65", "(1 x 349,00) + (60 x 1,89) = 462,40"
_NOT_ALONE = re.compile(r"\b(?:interets?|interest|zinsen|prorata|p\.a|per annum|an|annuel\w*|annual|taeg|teg|maximum|plafon\w*|a partir)\b")
MAX_PACK = 48                                                                # bottles or cans sold together
_VAT_RATES = (20, 10, 5.5, 2.1, 19, 7, 21, 6, 22, 25, 8.1, 7.7, 8)
_RARE_VAT_RATES = (8.5, 13, 12, 4, 3.8, 2.6)                                 # French overseas, reduced ones of Europe
_DAYS_OF_A_MONTH = (28, 29, 30, 31)


class Number(NamedTuple):
    """A number of a row. `slack`: half of its last decimal, 0 for a whole number. `place`: its left and right."""
    text: str
    value: float
    decimals: int
    percent: bool
    place: tuple[float, float] | None = None

    @property
    def slack(self) -> float:
        return 0.5 * 10 ** -self.decimals if self.decimals else 0.0


class Row(NamedTuple):
    """A row of a table. `shape`: its cells from the first number on, "NN-N" for "2   4,50   eur/h   9,00"."""
    index: int
    shape: str
    numbers: list[Number]
    table: int = 0


def _decimal_sign(rows: list[str]) -> str:
    """"," or ".", the one that most amounts of the document use before the cents."""
    signs = Counter(sign for row in rows for sign in _WITH_CENTS.findall(row))
    return max(signs, key=signs.get) if signs else ","


def _number(cell: str, sign: str) -> Number | None:
    """Read a cell that holds one number, with or without a unit. None for any other cell.

    Examples (sign ","):
        "412 kwh" -> 412, "1 200,00 eur" -> 1200.0, "20 %" -> 20 percent, "bc-2026" -> None
    """
    found = _CELL.fullmatch(cell)
    if not found:
        return None
    whole, _, cents = found["number"].partition(sign)
    grouped = re.sub(r"[ .,'’]", "", whole)
    if not cents.isdigit() and cents or whole != grouped and not re.fullmatch(r"\d{1,3}(?:[ .,'’]\d{3})+", whole):
        return None                             # "1.5" in a document that writes "1,5": which one is it?
    return Number(found["number"], float(f"{grouped}.{cents or 0}"), len(cents), bool(found["percent"]))


def _rows(sheet: Sheet) -> list[Row]:
    """The rows that hold at least three numbers alone in their cell.

    Three words or more above numbers only start another table: "Base HT   TVA   Port", then their amounts.
    A line of the table has a label, so "Garantie   inclus   inclus" does not hide the lines under it.
    """
    texts = sheet.rows[:MAX_ROWS]
    sign = _decimal_sign(texts)
    rows, table, titles = [], 0, False
    for i, (text, places) in enumerate(zip(texts, sheet.row_places)):
        cells = [_number(cell, sign) for cell in re.split(r" {2,}", text.strip())]
        if len(places) == len(cells):
            cells = [cell and cell._replace(place=place) for cell, place in zip(cells, places)]
        table += titles and len(cells) > 2 and all(cells)
        titles = len(cells) > 2 and not any(cells)
        shape = "".join("N" if cell else "-" for cell in cells).strip("-")
        if 3 <= shape.count("N") <= MAX_CELLS:
            rows.append(Row(i, shape, [cell for cell in cells if cell], table))
    return rows


def _gives(a: Number, b: Number, result: Number, ratio: float = 1.0) -> bool:
    """a x b is the printed result, each number being rounded to its last decimal."""
    scale = ratio / 100 if a.percent or b.percent else ratio
    margin = max(scale * (a.value * b.slack + b.value * a.slack) + max(result.slack, 0.005) + 1e-6, MIN_GAP * result.value)
    return abs(a.value * b.value * scale - result.value) <= margin


def _multiplies(a: Number, b: Number, result: Number, scale: float) -> bool:
    """The product is right to the cent, and not by chance: two real factors, a result with cents."""
    exact, margin = a.value * b.value * scale, scale * (a.value * b.slack + b.value * a.slack) + 0.006
    return (a.value not in (0, 1, 10, 100, 1000) and b.value not in (0, 1, 10, 100, 1000) and result.decimals == 2
            and result.value >= 1 and abs(exact - result.value) <= margin <= 0.02 * exact)


def _whole(value: float, margin: float = 0.0005) -> bool:
    return abs(value - round(value)) <= margin


def _explained(row: Row, a: Number, b: Number, result: Number, scale: float, texts: list[str], known: bool) -> bool:
    """An honest reason for a x b not to be the printed result.

    Args:
        texts: All the rows of the document.
        known: The other rows showed which columns multiply. Otherwise a whole
            ratio may be something the titles do not say: twelve months, boxes of ten.
    """
    others = [n for n in row.numbers if n is not result]
    pairs = list(combinations(others, 2))
    if not a.value or not b.value or not result.value or any(n.value == result.value for n in others):
        return True                                                     # nothing to multiply, a lump sum
    if any(_gives(*pair, result, ratio) for pair in pairs for ratio in (1, 0.1, 0.01, 0.001, 10, 100, 1000)):
        return True                                                     # other columns, a price per 100
    if any(abs(abs(one.value + sign * other.value) - result.value) < 0.011 for one, other in pairs for sign in (1, -1)):
        return True                                                     # "25,00   18,00   7,00": what is left
    if len(others) > 2 and any(abs(one.value * two.value * three.value - result.value) <= MIN_GAP * result.value
                               for one, two, three in combinations(others, 3)):
        return True                                                     # number x width x height
    product = a.value * b.value * scale
    # A fixed part may have no cents: "0,357" a km, then "1 395". A small whole number is a count.
    amounts = [n.value for n in others if n is not a and n is not b and not n.percent and (n.decimals == 2 or not n.decimals and n.value >= 10)]
    if any(abs(made - result.value) < 0.011 for amount in amounts
           for made in (product - amount, product + amount, a.value * (b.value - amount) * scale, a.value * (b.value + amount) * scale)):
        return True                                                     # a column in money: discount or fee, on the line or on each
    if abs(product - result.value) <= max(MIN_GAP * product, *(scale * other.value / 2 for n, other in ((a, b), (b, a))
                                                              if not n.decimals and n.value >= 10), 0):
        return True                                                     # 26,30 m printed "26"
    label = texts[row.index]
    next_to = [text for text in texts[max(0, row.index - 1):row.index] + texts[row.index + 1:row.index + 3]
               if sum(bool(_CELL.fullmatch(cell)) for cell in text.split("   ")) < 2]           # where a description goes on
    if mark := _FOOTNOTE.search(label):
        next_to += [text for text in texts if text.startswith(mark[0])]
    if _OTHER_TERMS.search("\n".join([label, *next_to])):
        return True
    for count, price in _OFFER.findall("\n".join([label, *next_to])):
        offers, alone = divmod(a.value, int(count))
        if abs(offers * float(price.replace(",", ".")) + alone * b.value - result.value) <= 0.01:
            return True                                                 # "3 x 3,19   8,19", under "2 pour 5 eur"
    ratio = result.value / product
    margin = (a.slack / a.value + b.slack / b.value) * ratio + result.slack / product + 1e-6
    printed = [float(text.replace(",", ".")) for text in _FACTOR.findall(label)]                 # "x1.50", "remise 12,5"
    factors = [factor for value in (*printed, *_VAT_RATES) for factor in (value, 1 + value / 100, 1 - value / 100)]
    if any(abs(ratio - factor) <= margin for factor in (*factors, *(1 + rate / 100 for rate in _RARE_VAT_RATES))):
        return True
    if ratio < 1 and scale == 0.01:
        return True                                                     # a rate on the part of the pay above a threshold, or under a ceiling
    if ratio < 1 and _SEVERAL.search(label) and _whole(12 * ratio, 12 * margin):
        return True                                                     # "tarif annuel", and one month of it
    if ratio < 1:
        free = min((n.value * ratio for n in (a, b) if _whole(n.value) and n.value > 1), key=lambda n: abs(n - round(n)), default=0.5)
        return (_whole(100 * ratio, 100 * margin) or any(_whole(days * ratio, days * margin) for days in _DAYS_OF_A_MONTH)
                or _whole(free, 0.01) and ratio >= 0.6)                 # a round discount, a part of the month, 12 for 10
    return _whole(ratio, max(margin, 0.0005)) and (
        not known or bool(_SEVERAL.search(label)) or any(str(round(ratio)) in _FACTOR.findall(text) for text in next_to))


def _columns(rows: Iterable[Iterable[Number]]) -> list[tuple]:
    """Where the numbers of these rows stand, those that end at the same place on the right taken together."""
    columns = {}
    for row in rows:
        places = [number.place for number in row]
        ends = tuple(place and round(place[1] / 5) for place in places)
        columns[ends] = tuple(place and (min(place[0], known[0]), max(place[1], known[1]))
                              for place, known in zip(places, columns.get(ends, places)))
    return list(columns.values())[:MAX_PLACES]


def _in_the_columns(numbers: Iterable[Number], columns: list[tuple]) -> bool:
    """Each number stands below or above the same one of another row, as far as the page tells.

    Otherwise it is in another column, or in a box printed beside the table.

    Example:
        >>> _in_the_columns([Number("245.50", 245.5, 2, False, (400, 430))], [((290, 310),)])
        False
    """
    here = [number.place for number in numbers]
    return not columns or any(all(not a or not b or a[0] < b[1] and b[0] < a[1] for a, b in zip(here, places)) for places in columns)


def _wrong_by_the_other_rows(rows: list[Row], texts: list[str]) -> tuple[Number, Number, Number] | None:
    """The row that breaks a multiplication the other rows of its table follow."""
    for shape in {row.shape for row in rows}:
        same = [row for row in rows if row.shape == shape]
        multiply = [row for row in same if any(_multiplies(*three, scale) for three in combinations(row.numbers, 3) for scale in (1, 0.01))]
        for i, j, k in combinations(range(shape.count("N")), 3):
            for scale in (1, 0.01):
                def factors(row: Row) -> tuple[Number, Number, Number]:
                    return row.numbers[i], row.numbers[j], row.numbers[k]

                fitting = [row for row in same if _multiplies(*factors(row), scale)]
                if len({factors(row)[2].value for row in fitting}) < MIN_FITTING:
                    continue
                wrong = [row for row in same if factors(row)[2].decimals == 2
                         and any(abs(row.index - other.index) <= NEAR and row.table == other.table for other in fitting)
                         and not _explained(row, *factors(row), scale, texts, known=True)]
                columns = _columns(map(factors, fitting))
                wrong = [row for row in wrong if _in_the_columns(factors(row), columns)]
                if 1 <= len(wrong) <= len(multiply) // 2:
                    return factors(wrong[0])
    return None


def _wrong_by_the_titles(rows: list[Row], texts: list[str]) -> tuple[Number, Number, Number] | None:
    """The only wrong row under the titles "Qté", "Prix unitaire", "Montant": for a table of one or two lines."""
    by_index = {row.index: row for row in rows}
    titles = [at for at, title in enumerate(texts) if all(name.search(title) for name in _TITLES)]
    for at in titles[:MAX_TITLES]:
        wrong, right, last, table, counts = [], [], at, None, False
        for index in range(at + 1, len(texts)):
            if index - last > NEAR or _END_OF_TABLE.match(texts[index]) or texts[index] == NEW_PAGE:
                break
            if not (row := by_index.get(index)):
                continue
            table = row.table if table is None else table
            if row.table != table:
                break
            last = index
            numbers = [n for n in row.numbers if not n.percent]
            if len(numbers) != 3 or numbers[2].decimals != 2:
                wrong = []
                break
            count, price, result = numbers
            if not count.decimals and not price.decimals and result.value % 1:
                counts = True                   # two whole numbers never give cents: two counts and a fee
                continue
            if _gives(*numbers):
                right.append(numbers)
            elif not _explained(row, *numbers, 1, texts, known=False):
                wrong.append(numbers)
        if counts:                              # nor is another row of two whole numbers a product there
            wrong = [numbers for numbers in wrong if numbers[0].decimals or numbers[1].decimals]
        columns = _columns(right)
        wrong = [numbers for numbers in wrong if _in_the_columns(numbers, columns)]
        if len(wrong) == 1:
            return tuple(wrong[0])
    return None


def check_table_products(sheet: Sheet) -> Flag | None:
    """One row of a table does not multiply.

    Examples:
        "support   2   200,00   400,00", "conseil   3   150,00   450,00", "maintenance   8   200,00   600,00"
        -> Flag(kind="product", found="8 x 200,00 = 600,00")
    """
    rows, texts = _rows(sheet), sheet.rows
    wrong = _wrong_by_the_other_rows(rows, texts) or _wrong_by_the_titles(rows, texts)
    if not wrong:
        return None
    a, b, result = wrong
    return finding(CODE, "product", f"{a.text}{' %' * a.percent} x {b.text}{' %' * b.percent} = {result.text}", sheet.page_of(result.text))


def check_written_products(sheet: Sheet) -> Flag | None:
    """"a x b" or "p % of b", then an amount that is not the result.

    Examples:
        "titres-restaurant : 19 x 4,40 (part salariale)   -183,60" -> Flag(kind="product", found="19 x 4,40 = 183,60")
        "3 x 2,50 mm2   86,40" -> None, a cable
        "eau minerale 6 x 1,50 l   3,12" -> None, the size of a bottle
    """
    texts = sheet.rows[:MAX_ROWS]
    sign = _decimal_sign(texts)
    wrong = []
    for index, text in enumerate(texts):
        for written in _WRITTEN:
            found = written.search(text)
            if not found or _CHAINED.search(text[:found.start()]) or found["a"].endswith("%") and _NOT_ALONE.search(text):
                continue
            equals = found["rest"].startswith((" =", "="))
            if not equals and _SIZE.match(text, found.end("b")):
                continue                        # "6 x 1,50 l   3,12": six of this size, not this price
            after = found["rest"].lstrip(" =")
            results = [n for cell in re.split(r" {2,}", after) if (n := _number(cell, sign))] or \
                      [n for cell in re.findall(rf"^-? ?(?:{_DIGITS})(?![\d.,]| ?[-x×*+/÷%])", after) if (n := _number(cell, sign))]
            a, b = _number(found["a"], sign), _number(found["b"], sign)
            results = [n for n in results if not n.percent]
            results = [n for n in results if n.decimals] or results                 # not the "1" of the column "Qté"
            # Without "=", "50x24", "4,50 x 2,15" or "12 x 0,33" (cans) is a size: a count and a price are not
            pack = b and b.value < 1 and a and a.value <= MAX_PACK
            if not (a and b and results) or not (a.decimals or b.decimals) or (
                    not equals and (b.decimals != 2 or pack or a.decimals and not a.percent)):
                continue
            if len({n.value for n in results}) > 1 and results[0].decimals:
                continue                        # several amounts on the row: which one is the result?
            scale = 0.01 if a.percent else 1
            row = Row(index, "", [a, b])
            left = [Number("", abs(b.value - n.value), 2, False) for n in results] if a.percent else []       # what is left, or both
            if not any(_gives(a, b, n) for n in left) and not any(_gives(a, b, n) or _explained(row, a, b, n, scale, texts, known=False) for n in results):
                wrong.append((f"{a.text}{' %' * a.percent} x {b.text} = {results[-1].text}", sheet.page_of(b.text)))
                break
    # Several of them: "26 x 2,00   60,20" is the size of a tyre and its price
    return finding(CODE, "product", *wrong[0]) if len(wrong) == 1 else None


CHECKS = (check_table_products, check_written_products)
