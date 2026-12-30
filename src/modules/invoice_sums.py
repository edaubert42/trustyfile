"""
The sums printed on an invoice (issue #129, checks 1 to 3).

    Conseil          3    200,00      600,00     quantity x unit price
    Support          2    200,00      400,00
    Total HT                        1 000,00     = 600 + 400
    TVA 20 %                          200,00     = 1 000 x 20 %
    Total TTC                       1 200,00     = 1 000 + 200

Whoever edits one figure has to edit the ones that depend on it. Three checks,
in this order, and at most one flag, because one wrong figure breaks several:

  ARITH_VISIBLE_TOTALS_MISMATCH    net + VAT != total to pay
  ARITH_VISIBLE_VAT_RATE_MISMATCH  net x rate != VAT
  ARITH_VISIBLE_LINES_MISMATCH     the lines do not add up to the net

What a finding proves: the page contradicts itself. A typing mistake does this
too, so the flags are soft: they ask for a check.

Honest invoices add shipping, deposits, discounts, exempt items... anywhere on
the page. So a figure is never ignored: one that is neither a known total nor a
line of the table, where it could count, silences the last two checks. It silences
the first when its amount may explain the gap. For an e-invoice,
arithmetic.py drops a finding whose sums are all in the XML.

Figures side by side under their titles are read by invoice_columns.py.

shortcut: one label and its amount per visual row. Extend when documents laid out
otherwise are analysed. The labels of other countries (SAME_WORDS) only serve the
first two checks: we do not know their words for an option, a pack, a part billed.
"""

import logging
import re
from collections import Counter
from typing import NamedTuple

from src.models import Flag
from src.modules.identity import _is_digital_native_page
from src.modules.page_rows import line_percents, normalize, visual_lines
from src.modules.total_labels import DISCOUNT_WORDS, DUE_WORDS, NET_WORDS, SAME_WORDS, TAX_INCLUDED_WORDS, VAT_WORDS

logger = logging.getLogger(__name__)

TOLERANCE = 0.02            # each printed amount is rounded to the cent
SWISS_ROUNDING = 0.05       # totals in francs are rounded to 5 centimes
ROUNDING_PER_ROW = 0.01     # VAT and lines are often rounded one by one
MAX_LINES_COMBINED = 12     # see _taxed_in_part and _printed_twice
MAX_CHARGES_COMBINED = 4    # see _explained_after_the_net
MAX_AMOUNTS_COMBINED = 7    # see _after_the_net
MAX_VAT_RATE = 30           # the highest in Europe is 27: "100 %" on a line is something else
MAX_ROW_LENGTH = 300        # a longer row is not read: slow patterns, numbers too big for a float

_CURRENCY = r"(?:€|\$|£|eur|euros?|usd|gbp|chf|(?<![a-z.])fr\.)"
_MONEY = r"(?:\d{1,3}(?:[ .,']\d{3})+|\d+)[.,]\d{2}(?![\d.,]*\d)"
_WHOLE = r"(?:\d{1,3}(?:[ .,']\d{3})+|\d+)(?![.,]?\d)"
_CODE = re.compile(rf"(?<![a-z]){_CURRENCY}(?![a-z])")
_SAME_CODE = {"€": "eur", "euro": "eur", "euros": "eur", "$": "usd", "£": "gbp", "fr.": "chf"}
# An amount has cents, or a currency next to it: "15,00", "15 €", "€15".
_SUM = rf"(?:{_MONEY}|{_WHOLE}(?=\s?{_CURRENCY}(?![a-z]))|(?<=[€$£]){_WHOLE}|(?<=[€$£] ){_WHOLE})"
_ANY_MONEY = re.compile(rf"(?<![\d.,]){_SUM}(?!\s*%)")
# The amount that ends a row, with nothing glued before it: not "-120,00". Its currency
# may stand in the column before.
_LAST_AMOUNT = re.compile(rf"(?<![\d.,'-])(?:(?<![a-z]){_CURRENCY} *)?(?P<amount>{_SUM})\s*{_CURRENCY}?$")
# A cell that ends with a number, and the numbers that may be an amount: "50",
# "2 000", "-200". Not a phone number ("01 23 45 67 89") nor a date.
_LAST_NUMBER = re.compile(
    rf"(?:^|[\s:€$£])[-–−+(]?\s?(?P<number>\d[\d .,']*)[-–−—)]{{0,2}}(?:\s?(?:{_CURRENCY}|h\.?t\.?|ttc|net))*$")
_WHOLE_AMOUNT = re.compile(r"[1-9]\d{0,2}(?:[ .,']\d{3})+|[1-9]\d*")
_MAYBE_AMOUNT = re.compile(rf"(?:{_WHOLE_AMOUNT.pattern})(?:[.,]\d)?")
_YEAR = re.compile(r"[a-z]+ (?:19|20)\d\d$")             # "octobre 2026", in one cell
# The whole label of a reference: "n° client", "numero de facture", "invoice no.".
_REFERENCE = re.compile(
    r"(?=.*\b(?:n°|no\b|num\b|numero|number|ref\b|reference|siren|siret|client|customer|facture|invoice))"
    r"(?:(?:no|num|numero|number|votre|notre|your|our|de|du|ref|reference|siren|siret|client|customer|"
    r"facture|invoice|commande|order|devis|quote|contrat|contract|dossier)\b|n°|[ .:'])+")
_PERCENT = re.compile(r"\(?\d+(?:[.,]\d+)?\s*%\)?")
_VAT = rf"(?:{'|'.join(sorted(VAT_WORDS))})"
# The title of the column that holds the VAT rate of each line.
_VAT_COLUMN = re.compile(rf"(?:taux |% )?(?:de )?{_VAT}(?: rate| ?%| ?\(%\))?")
_COLUMN_GAP = "   "         # what visual_lines puts between two columns
_ONLY_A_CURRENCY = re.compile(rf"[( ]*{_CURRENCY}[ )]*")
_WITHOUT = re.compile(r"ohne|hors|excl\.?|exkl\.?")
# "zzgl. MwSt." (plus VAT) is the VAT, but "Summe zzgl. MwSt." may be the sum before it.
_ON_TOP = re.compile(r"\b(?:zzgl|zuzuglich)\b\.?")
_OTHER_COUNTRY = re.compile(rf"\b(?:{'|'.join(sorted(SAME_WORDS.keys() - {'zu', 'te', 'in', 'totale'}))})\b")

# A cell of the table: "3", "1,5 h", "0,1234", "200,00 eur".
_NUMBER_CELL = re.compile(
    rf"(?:{_CURRENCY} ?)?(?P<number>\d{{1,3}}(?:[ .,']\d{{3}})+[.,]\d{{2}}|\d{{1,3}}(?:[ ']\d{{3}})+|\d+(?:[.,]\d+)?)"
    rf"\s*(?:{_CURRENCY}|[a-z]{{1,8}}\.?)?")

# --- Labels, as sets of words. A label with any other word is not one of ours.
# DUE_WORDS name what is left to pay: honestly lower than the total after a deposit.
_GROSS_WORDS = TAX_INCLUDED_WORDS | {"grand"}
_NEUTRAL_WORDS = frozenset({
    "total", "montant", "amount", "net", "general", "toutes", "de", "la", "du", "a", "au", "taux",
    "at", "of", "en", "facture", "invoice", "eur", "euro", "euros", "chf", "gbp", "usd",
})
_LABEL_WORDS = NET_WORDS | _GROSS_WORDS | DUE_WORDS | VAT_WORDS | _NEUTRAL_WORDS

# Something was added to the net, or taken from the total. Whole words only:
# "support" is not "port".
_CHARGE = re.compile(
    rf"\b(?:{'|'.join(sorted(DISCOUNT_WORDS))}|acomptes?|arrhes|avoirs?|frais|port|livraison|transport"
    r"|timbres?|retenue|caution|consigne|participation|contribution|deja|regle|debours"
    r"|shipping|deposit|handling|allowance|charges?|freight|delivery|paid|credit|tip)\b")
# Legal notices quote these words and an amount without charging anything.
_NOTICE = re.compile(r"\b(?:recouvrement|retard|penalites?|anticipe|comptant|capital|late payment|recovery|indemnite forfaitaire)\b")
# Part of the net pays no VAT, or the VAT is on something else.
_NOT_TAXED = re.compile(
    r"\b(?:exoner\w*|exempt\w*|debours|non (?:soumis|assujetti)\w*|hors champ|autoliquid\w*|reverse charge|marge)\b")
# Lines that are printed but not added: the content of a pack, an option.
_NOT_ADDED = re.compile(r"\b(?:dont|inclus\w*|compris\w*|options?|optionnel\w*|variantes?|included|optional"
                        r"|facultati\w*|offert\w*|pse|en supplement)\b")
# The lines give the whole order, the net is the part billed now. A title: the last invoice names the first ones.
_PART_BILLED = re.compile(rf"\bavancement\b|(?:^|{_COLUMN_GAP})(?:facture d.acompte|situation de travaux)\b")
# Added to the total to pay, never to the net: no VAT on them.
_OUTSIDE_THE_NET = re.compile(r"\b(?:taxe de sejour|timbres?|immatriculation|carte grise|plaidoirie|debours|consignes?)\b")


# Printed on every page of a company, and never part of the sums.
_SHARE_CAPITAL = re.compile(r"\b(?:au capital|capital social|share capital)\b")


class Row(NamedTuple):
    """One visual row. `rates`: its percentages. `kind`: "net", "vat", "gross",
    "due" (left to pay), "total" (the word alone), "included" ("TVA incluse": the
    total or the VAT in it, told apart by _name_the_total), "line" (quantity x price =
    amount), "other" (holds money, not explained), "number" (ends with a number
    that may be an amount) or "" (none of these).
    """
    kind: str
    amount: float
    rates: tuple[float, ...]
    text: str


# =============================================================================
# READING THE ROWS
# =============================================================================

def _label_kind(label: str) -> str:
    """What a label names, "other" when it says anything we do not know.

    Examples:
        >>> [_label_kind(text) for text in ("total ht", "montant de la tva", "total ttc", "net a payer ttc", "total")]
        ['net', 'vat', 'gross', 'due', 'total']
        >>> _label_kind("total ht lot 2"), _label_kind("total ht / ttc")
        ('other', 'other')
        >>> _label_kind("ttc (tva incluse)"), _label_kind("tva incluse")        # the second may be the VAT
        ('gross', 'included')
        >>> _label_kind("zzgl. mwst."), _label_kind("summe zzgl. mwst.")       # the second may be the net
        ('vat', 'other')
    """
    label = label.strip()
    if on_top := _ON_TOP.match(label):
        return "vat" if _label_kind(label[on_top.end():]) == "vat" else "other"
    label = label.replace("h.t", "ht").replace("t.t.c", "ttc").replace("t.v.a", "tva").replace("base impon", "impon")
    listed = [SAME_WORDS.get(word, word) for word in re.findall(r"[^\W_]+", label)]
    words = set(listed)
    if not words or not words <= _LABEL_WORDS:
        return "other"
    net, gross = words & NET_WORDS, words & _GROSS_WORDS
    if words & DUE_WORDS:
        return "other" if net else "due"
    if net and gross:
        return "other"
    if gross and words & VAT_WORDS and not words & {"ttc", "grand"} and listed[0] in TAX_INCLUDED_WORDS | VAT_WORDS:
        return "included"               # "TVA incluse", "incl. VAT": the total, or the VAT in it?
    if net or gross:
        return "net" if net else "gross"
    if words & VAT_WORDS:
        return "vat"
    return "total" if "total" in words else "other"


def _amount(text: str) -> float:
    """The value of a printed amount, whatever separates its thousands.

    Example:
        >>> _amount("1 200,50"), _amount("1'000.00"), _amount("1.000"), _amount("15")
        (1200.5, 1000.0, 1000.0, 15.0)
    """
    digits = int(re.sub(r"\D", "", text))
    return digits / 100 if re.fullmatch(_MONEY, text) else float(digits)


def _readings(cell: str) -> list[float]:
    """The numbers a table cell may hold: "1,000" is 1 or 1 000. None for a text.

    Example:
        >>> _readings("1 200,50 eur"), _readings("1,5 h"), _readings("1,000"), _readings("octobre 2026")
        ([1200.5], [1.5], [1.0, 1000.0], [])
    """
    match = _NUMBER_CELL.fullmatch(cell)
    if not match:
        return []
    number = match["number"]
    if re.fullmatch(_MONEY, number):
        return [_amount(number)]
    readings = {float(re.sub("[ ']", "", number).replace(",", "."))}
    if _WHOLE_AMOUNT.fullmatch(number):
        readings.add(_amount(number))
    return sorted(readings)


def _line_amounts(cells: list[str]) -> set[float]:
    """What a row of the table may come to, when its last three numbers are
    quantity, price, amount. Empty for any other row.

    Example:
        >>> _line_amounts(["support", "2", "200,00", "400,00"]), _line_amounts(["total", "400,00"])
        ({400.0}, set())
        >>> sorted(_line_amounts(["vis", "10", "1,250 €", "12,500 €"]))         # three decimals, or thousands
        [12.5, 12500.0]
    """
    numbers = [_readings(cell) for cell in cells if not _PERCENT.fullmatch(cell)][-3:]
    if len(numbers) < 3:
        return set()
    quantities, prices, amounts = numbers
    return {amount for amount in amounts for quantity in quantities for price in prices
            if abs(quantity * price - amount) <= TOLERANCE}


def _may_hold_an_amount(cells: list[str]) -> bool:
    """True when a cell ends with a whole number that may be money.

    Example:
        >>> [_may_hold_an_amount(cells) for cells in (["pompe ref. abc", "2000"], ["n° client", "4521"], ["le 3 mai 2026"])]
        [True, False, False]
    """
    label = ""
    for cell in cells:
        last = _LAST_NUMBER.search(cell)
        if last and _MAYBE_AMOUNT.fullmatch(last["number"].rstrip(" .,'")) and not _YEAR.search(cell):
            if not _REFERENCE.fullmatch(cell[:last.start()].strip() or label):
                return True
        label = cell
    return False


def read_row(row: str) -> Row:
    """Read one visual row.

    Examples:
        >>> read_row("TVA (20%) :   200,00 EUR")
        Row(kind='vat', amount=200.0, rates=(20.0,), text='tva (20%) :   200,00 eur')
        >>> read_row("Support octobre   2   200,00   400,00").kind
        'line'
        >>> read_row("Frais de port   12,00").kind, read_row("Merci de votre confiance").kind
        ('other', '')
        >>> read_row("Frais de port   15 €").kind, read_row("Frais de port   15").kind
        ('other', 'number')
    """
    if len(row) > MAX_ROW_LENGTH:
        return Row("other", 0.0, (), "")
    text = normalize(row).strip()
    if _SHARE_CAPITAL.search(text):
        return Row("", 0.0, (), text)
    rates = tuple(line_percents(text))
    money = _ANY_MONEY.findall(text)
    if not money:
        cells = text.split(_COLUMN_GAP)
        kind = "other" if _line_amounts(cells) else "number" if _may_hold_an_amount(cells) else ""
        return Row(kind, 0.0, rates, text)
    bare = re.sub(rf"\s*{_PERCENT.pattern}$", "", text)      # a column with the VAT rate
    last = _LAST_AMOUNT.search(bare)
    if not last:
        return Row("other", 0.0, rates, text)
    amount = _amount(last["amount"])
    if line_amounts := _line_amounts(bare.split(_COLUMN_GAP)):
        return Row("line" if len(line_amounts) == 1 else "other", min(line_amounts), rates, text)
    cells = _PERCENT.sub("", bare[:last.start()]).rstrip(" :.=()@-").split(_COLUMN_GAP)
    label = cells.pop()
    if cells and _ONLY_A_CURRENCY.fullmatch(label):             # "Total   TTC   (Euros)", not "Solde   TTC   (Euros)"
        label = " ".join([*cells, label])
    elif cells and _WITHOUT.fullmatch(cells[-1]):               # "Rechnungssumme   ohne   USt" is not a VAT
        label = " ".join([*cells[-2:], label])
    elif _ON_TOP.search(" ".join([*cells, label])):             # "Summe   zzgl. MwSt." is not a VAT either
        label = " ".join([*cells, label])
    kind = _label_kind(label) if len(money) == 1 else "other"
    return Row(kind, amount, rates, text)


# =============================================================================
# THE THREE CHECKS
# =============================================================================

def _only(rows: list[Row], kind: str) -> float | None:
    """The amount of this kind when the document gives one value only."""
    values = {row.amount for row in rows if row.kind == kind}
    return values.pop() if len(values) == 1 else None


def _is_charge(row: Row) -> bool:
    """A row that may explain a difference."""
    return bool(_CHARGE.search(row.text)) and not _NOTICE.search(row.text) and not _is_nothing(row)


def _is_nothing(row: Row) -> bool:
    """A row that only gives 0,00, as "Frais de livraison : 0,00 EUR": it explains no difference."""
    amounts = [_amount(money) for money in _ANY_MONEY.findall(row.text)]
    return bool(amounts) and not any(amounts)


def _same(a: float, b: float, slack: float = TOLERANCE) -> bool:
    return abs(a - b) <= slack + 1e-6


def _in_one_currency(rows: list[Row]) -> list[Row]:
    """Set aside the totals printed in another currency than the invoice: they are never added.

    An invoice in dollars may print its VAT in pounds, or its total in euros too. Its
    currency is the one of the net, else of the total under it, which may name none.
    "Total" alone, no higher than the net, is not that total: it adds up the VAT or the net.
    """
    codes = [{_SAME_CODE.get(code, code) for code in _CODE.findall(row.text)} for row in rows]
    first_net = next((i for i, row in enumerate(rows) if row.kind == "net"), 0)
    net = next((found for row, found in zip(rows, codes) if row.kind == "net" and found), set())
    largest_net = max((row.amount for row in rows if row.kind == "net"), default=0.0)
    totals = [found for row, found in zip(rows[first_net:], codes[first_net:])
              if row.kind == "gross" or row.kind == "total" and row.amount > largest_net]
    main = net or next(iter(totals), set())
    several = len(set().union(*codes)) > 1

    def is_apart(row: Row, found: set[str]) -> bool:
        if row.kind in ("gross", "total") and set() in totals:      # "Total 1 081,00", then "Total CHF 1 100,00"
            return bool(found - main)
        return several and row.kind in ("net", "vat", "gross", "total", "included") and bool(found - main)

    return [row._replace(kind="other") if is_apart(row, found) else row for row, found in zip(rows, codes)]


def _is_foreign(rows: list[Row]) -> bool:
    """True when a net, a VAT or a total is named in the words of another country."""
    return any(row.kind in ("net", "vat", "gross") and _OTHER_COUNTRY.search(row.text) for row in rows)


def _name_the_total(rows: list[Row]) -> list[Row]:
    """Read "Total" alone as the total to pay, or as the net when it equals it.

    "TVA incluse" is the total when its amount is too large to be the VAT of the
    net. Otherwise it stays unexplained, which silences the totals check.
    """
    nets = {row.amount for row in rows if row.kind == "net"}
    first_net = next((i for i, row in enumerate(rows) if row.kind == "net"), 0)
    largest_vat = max(nets, default=float("inf")) * MAX_VAT_RATE / 100 + TOLERANCE

    def name(i: int, row: Row) -> str:
        if row.kind == "total" and i < first_net and row.amount < min(nets) / 2:        # the hours of the table
            return "other"
        if row.kind == "total":
            return "net" if row.amount in nets else "gross"
        if row.kind == "included":
            return "gross" if row.amount > largest_vat else "other"
        return row.kind

    return [row._replace(kind=name(i, row)) for i, row in enumerate(rows)]


def _totals_block(rows: list[Row]) -> list[Row]:
    """The rows from the net to the total that follows it (or precedes it)."""
    net = max(i for i, row in enumerate(rows) if row.kind == "net")
    grosses = [i for i, row in enumerate(rows) if row.kind == "gross"]
    gross = next((i for i in grosses if i > net), grosses[-1])
    vat = min((i for i, row in enumerate(rows) if row.kind == "vat"), key=lambda i: abs(i - net))
    return rows[min(net, gross, vat):max(net, gross, vat) + 1]


def _rounding(rows: list[Row]) -> float:
    """How far a printed total may be from the exact one: a cent, 5 in francs, 1 euro without cents."""
    if not any(re.search(_MONEY, row.text) for row in rows if row.kind in ("net", "vat", "gross")):
        return 1.0
    return SWISS_ROUNDING if any(_SAME_CODE.get(code, code) == "chf" for row in rows for code in _CODE.findall(row.text)) else TOLERANCE


def _taxed_net(rows: list[Row], net: float, vat: float, gross: float) -> bool:
    """True for "Sous-total 12,00", "TVA 20 % 2,00", "Total TTC 12,00": the VAT is in the first."""
    rate = _vat_rate(rows)
    return bool(rate) and _same(net, gross) and _same(gross * rate / (100 + rate), vat)


def _check_totals(rows: list[Row], net: float, vat: float, gross: float) -> Flag | None:
    outside = sum(row.amount for row in rows if row.kind in ("line", "other") and _OUTSIDE_THE_NET.search(row.text))
    if any(_same(total, gross, _rounding(rows)) for total in (net + vat, net + vat + outside)) or _taxed_net(rows, net, vat, gross):
        return None
    unnamed = [_amount(money) for row in rows if row.kind == "other" for money in _ANY_MONEY.findall(row.text)]
    if _is_foreign(rows) and any(_same(amount, net + vat, _rounding(rows)) for amount in unnamed):
        return None                     # "Endpreis" is the total: the "Summe" we read is that of a section
    return Flag(
        # Critical but SOFT, like PAYSLIP_NET_MISMATCH: alone it lands in REVIEW.
        severity="critical", code="ARITH_VISIBLE_TOTALS_MISMATCH",
        message=f"Net {net:.2f} + VAT {vat:.2f} = {net + vat:.2f}, but the total printed is {gross:.2f}",
        details={"net": net, "vat": vat, "gross": gross, "expected": round(net + vat, 2)})


def _taxed_in_part(rows: list[Row], base: float, slack: float) -> bool:
    """True when the VAT may honestly be that of some lines only.

    A line without VAT is not always marked. `base` is what the VAT was computed
    on: the sum of a few lines, or unknown when the lines cannot be read.
    """
    lines = [row.amount for row in rows if row.kind == "line"]
    first_net = next(i for i, row in enumerate(rows) if row.kind == "net")
    if (not lines or len(lines) > MAX_LINES_COMBINED
            or any(row.kind in ("other", "number") for row in rows[:first_net])):
        return True
    sums = {0.0}
    for amount in lines:
        sums |= {total + amount for total in sums}
    return any(_same(total, base, slack) for total in sums)


def _vat_rate(rows: list[Row]) -> float | None:
    """The VAT rate of the page, None when there is none, or maybe several.

    Printed on a VAT row, or on the lines under a VAT column: the percentages of the
    lines are otherwise a discount or the progress of the work. Any other one next to
    an amount or to the word VAT may be a second rate, or a payment term: we do not choose.
    """
    # Above the lines: a VAT summary under the totals has titles too.
    first_line = next((i for i, row in enumerate(rows) if row.kind == "line"), 0)
    column = any(_VAT_COLUMN.fullmatch(cell) for row in rows[:first_line] if not row.kind
                 for cell in row.text.split(_COLUMN_GAP))
    rates: set[float] = set()
    others: set[float] = set()
    for row in rows:
        if row.kind == "vat" or (
                row.kind == "line" and column and all(0 < rate <= MAX_VAT_RATE for rate in row.rates)):
            rates.update(row.rates)
        elif (row.kind or re.search(rf"\b{_VAT}\b", row.text)) and not _NOTICE.search(row.text):
            others.update(row.rates)
    return rates.pop() if len(rates) == 1 and others <= rates else None


def _check_rate(rows: list[Row], net: float, vat: float, gross: float) -> Flag | None:
    rate = _vat_rate(rows)
    if rate is None or not vat or _taxed_net(rows, net, vat, gross) or any(_NOT_TAXED.search(row.text) for row in rows):
        return None
    first_net = next(i for i, row in enumerate(rows) if row.kind == "net")
    slack = _rounding(rows) + ROUNDING_PER_ROW * sum(
        row.kind == "line" or row.kind == "other" and i < first_net for i, row in enumerate(rows))
    # An amount of the page may be the part of the net that is taxed.
    bases = {net} | {_amount(m) for row in rows for m in _ANY_MONEY.findall(row.text)}
    if any(_same(base * rate / 100, vat, slack) for base in bases):
        return None
    expected = round(net * rate / 100, 2)
    if vat < expected and _taxed_in_part(rows, vat * 100 / rate, slack * 100 / rate):
        return None
    return Flag(
        severity="critical", code="ARITH_VISIBLE_VAT_RATE_MISMATCH",
        message=f"{rate:g} % of {net:.2f} is {expected:.2f}, but the VAT printed is {vat:.2f}",
        details={"net": net, "rate": rate, "vat": vat, "expected": expected})


def _printed_twice(amounts: list[float], slack: float) -> float:
    """What the lines give twice: a work then its parts, or the days then their sum.

    Example:
        >>> _printed_twice([600.0, 250.0, 350.0, 80.0], 0.02), _printed_twice([400.0, 400.0], 0.02)
        (600.0, 0)
    """
    twice = 0
    for i, amount in enumerate(amounts):
        for near in (amounts[i + 1:i + 1 + MAX_LINES_COMBINED], amounts[max(0, i - MAX_LINES_COMBINED):i][::-1]):
            if any(_same(sum(near[:count]), amount, slack) for count in range(2, len(near) + 1)):
                twice += amount
                break
    return twice


def _leads_to(start: float, target: float, amounts: list[float], slack: float) -> bool:
    """True when some of the amounts, added or taken off, lead from one figure to the other.

    Example:
        >>> _leads_to(60.0, 55.9, [5.9, 10.0], 0.02), _leads_to(60.0, 70.0, [5.9], 0.02)
        (True, False)
    """
    sums = {start}
    for amount in amounts:
        sums |= {known + sign * amount for known in sums for sign in (1, -1)}
    return any(_same(known, target, slack) for known in sums)


def _explained_after_the_net(rows: list[Row], total: float, net: float, gross: float, slack: float) -> bool:
    """True when what is printed under the net leads from the lines to a total.

    A shop prints its lines with VAT: 60,00 of articles, shipping 5,90, voucher 10,00, total 55,90.
    """
    amounts = sorted({_amount(money) for row in rows if row.kind == "other" and not _NOTICE.search(row.text)
                      for money in _ANY_MONEY.findall(row.text)})[:MAX_CHARGES_COMBINED]

    # The lines may lead to the total when the net does too: the net alone may be the figure that was changed.
    # With several VAT amounts, which ones to add is unknown: any of them, as long as they reach the total.
    taxes: set[float] = set()
    for vat in [row.amount for row in rows if row.kind == "vat"][:MAX_LINES_COMBINED]:
        taxes |= {vat} | {known + vat for known in taxes}
    net_is_right = any(_leads_to(net + tax, gross, amounts, slack) for tax in taxes)
    return _leads_to(total, net, amounts, slack) or net_is_right and _leads_to(total, gross, amounts, slack)


def _check_lines(rows: list[Row], net: float, gross: float | None) -> Flag | None:
    first_net = next(i for i, row in enumerate(rows) if row.kind == "net")
    lines = [i for i, row in enumerate(rows) if row.kind == "line"]
    if not lines or lines[-1] > first_net:
        return None
    if any(row.kind not in ("line", "") or row.kind and row.amount and _NOT_ADDED.search(row.text) for row in rows[:first_net]):
        return None
    if any(row.rates and _is_charge(row) or _PART_BILLED.search(row.text) for row in rows):      # "Remise 10 %"
        return None
    amounts = [rows[i].amount for i in lines]
    total = round(sum(amounts), 2)
    slack = TOLERANCE + ROUNDING_PER_ROW * len(lines)
    # Prices to the public are printed with VAT: their sum is the total to pay.
    if _same(total, net, slack) or gross is None or _same(total, gross, slack):
        return None
    if _same(total, 2 * net, slack) or _same(total - _printed_twice(amounts, slack), net, slack):
        return None
    outside = sum(rows[i].amount for i in lines if _OUTSIDE_THE_NET.search(rows[i].text))
    if _same(total - outside, net, slack) or _explained_after_the_net(rows[first_net:], total, net, gross, slack):
        return None
    return Flag(
        severity="critical", code="ARITH_VISIBLE_LINES_MISMATCH",
        message=f"The {len(lines)} lines add up to {total:.2f}, but the net printed is {net:.2f}",
        details={"lines": total, "count": len(lines), "net": net})


def _after_the_net(rows: list[Row]) -> list[float] | None:
    """What may lead from the net to the total: the VAT, and all that is neither a total nor a line above them.

    An amount is there as many times as rows print it. None when one may be missing, or
    when there are so many that some always fit. A percentage gives an amount: "Remise 10 %"
    alone does not print it, and "Total remise (- 9 %) 66,35" is what is left, not what is taken off.

    Example:
        "TVA 20 %   200,00", "Acompte versé   300,00", "Frais de port   12,5 €" -> [200.0, 300.0, 12.5]
    """
    block = Counter(_totals_block(rows))
    # A page may repeat the rows of another, but two same rows of one block are two deposits.
    rows = [*dict.fromkeys(rows), *(block - Counter(set(block))).elements()]
    first_net = next(i for i, row in enumerate(rows) if row.kind == "net")
    printed = {_amount(money) for row in rows for money in _ANY_MONEY.findall(row.text)}
    found: list[float] = []
    for i, row in enumerate(rows):
        if row.kind in ("net", "gross") or row.kind == "line" and i < first_net:
            continue
        if row.kind == "other" and not row.text or not row.kind and row.rates and row in block:
            return None                                         # too long to be read; "Réduction 10 %"
        if not row.kind and not _is_charge(row):
            continue
        amounts = {_amount(money) for money in _ANY_MONEY.findall(row.text)}
        if not amounts:
            last = [cell["number"].rstrip(" .,'") for cell in map(_LAST_NUMBER.search, row.text.split(_COLUMN_GAP)) if cell]
            amounts = {reading for number in last for reading in _readings(number)}
        if row.rates and row.kind != "vat" and _is_charge(row) and not any(
                _same(base * rate / 100, amount) for rate in row.rates for base in printed for amount in amounts):
            return None
        found += filter(None, amounts)
        if len(found) > MAX_AMOUNTS_COMBINED:
            return None
    return found


def _check_totals_beside(rows: list[Row], net: float, gross: float) -> Flag | None:
    """Net + VAT = total on a page that also prints a deposit, shipping, a tax without VAT, a second rate.

    Such a row explains a gap only when its amount does.

    Example:
        Total HT 1 000,00, TVA 200,00, Total TTC 4 200,00, Acompte 300,00 -> the 3 000,00 are not explained
    """
    taxes = {(row.amount, row.rates) for row in rows if row.kind == "vat"}
    amounts = _after_the_net(rows) if taxes else None
    if amounts is None or _leads_to(net, gross, amounts, _rounding(rows) + ROUNDING_PER_ROW * len(amounts)):
        return None
    by_rate = [amount for amount, rates in taxes if rates]      # without "Total TVA", that adds them up
    return _check_totals(rows, net, round(sum(by_rate or [amount for amount, _rates in taxes]), 2), gross)


def check_rows(rows: list[str]) -> Flag | None:
    """The three checks on the visual rows of a document.

    Example:
        "Total HT 1 000,00", "TVA 20 % 200,00", "Total TTC 4 200,00"
        -> Flag(critical, ARITH_VISIBLE_TOTALS_MISMATCH, details={"net": 1000.0,
                "vat": 200.0, "gross": 4200.0, "expected": 1200.0})
    """
    read = _name_the_total(_in_one_currency([read_row(row) for row in rows]))
    net, vat, gross = (_only(read, kind) for kind in ("net", "vat", "gross"))
    if net is None or len({row.rates for row in read if row.kind == "net" and row.rates}) > 1:      # one net for each rate
        return None
    foreign = _is_foreign(read)
    charged = any(row.kind in ("other", "number") and _is_charge(row) for row in read)
    several_rates = len({row.rates for row in read if row.kind == "vat" and row.rates}) > 1
    if not (charged or several_rates or vat is None or gross is None
            or any(row.kind not in ("net", "vat", "gross") and (row.kind or row.rates) and not _is_nothing(row)
                   for row in _totals_block(read))):
        flag = _check_totals(read, net, vat, gross)
        if flag and foreign:            # a charge above the net, in words we do not know, and maybe taxed
            after = _after_the_net(read)        # None: too many amounts, we cannot tell
            if after is None or _leads_to(net + vat, gross, [a for a in after if a != vat], _rounding(read)):
                return None
        if flag := flag or _check_rate(read, net, vat, gross):
            return flag
    elif gross is not None and (flag := _check_totals_beside(read, net, gross)):
        return flag
    return None if foreign else _check_lines(read, net, gross)      # see the shortcut at the top


def check_invoice_sums(file_path: str, page_count: int) -> list[Flag]:
    """The three checks on a PDF. At most one flag. Never raises.

    A scan is skipped: the hidden text its OCR wrote can misread a digit.
    """
    try:
        if not all(_is_digital_native_page(file_path, page) for page in range(page_count)):
            return []
        flag = check_rows(visual_lines(file_path) or [])
    except Exception as exc:
        logger.warning("invoice sums: could not read %s: %s", file_path, exc)
        return []
    return [flag] if flag else []
