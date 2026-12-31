"""
Reading the rows of an invoice: its amounts, its labels, and what kind of row each one is.

    "TVA (20%) :   200,00 EUR"  ->  a VAT row of 200.0, at 20 %

checks.py and columns.py compare what is read here.
"""

import re
from typing import NamedTuple

from src.modules.shared.total_labels import DISCOUNT_WORDS, DUE_WORDS, NET_WORDS, SAME_WORDS, TAX_INCLUDED_WORDS, VAT_WORDS
from src.modules.shared.page_rows import line_percents, normalize

TOLERANCE = 0.02            # each printed amount is rounded to the cent
MAX_ROW_LENGTH = 300        # a longer row is not read: slow patterns, numbers too big for a float

_CURRENCY = r"(?:€|\$|£|eur|euros?|usd|gbp|chf|(?<![a-z.])fr\.)"
MONEY = r"(?:\d{1,3}(?:[ .,']\d{3})+|\d+)[.,]\d{2}(?![\d.,]*\d)"
_WHOLE = r"(?:\d{1,3}(?:[ .,']\d{3})+|\d+)(?![.,]?\d)"
CURRENCY_CODE = re.compile(rf"(?<![a-z]){_CURRENCY}(?![a-z])")
SAME_CODE = {"€": "eur", "euro": "eur", "euros": "eur", "$": "usd", "£": "gbp", "fr.": "chf"}
# An amount has cents, or a currency next to it: "15,00", "15 €", "€15".
_SUM = rf"(?:{MONEY}|{_WHOLE}(?=\s?{_CURRENCY}(?![a-z]))|(?<=[€$£]){_WHOLE}|(?<=[€$£] ){_WHOLE})"
ANY_MONEY = re.compile(rf"(?<![\d.,]){_SUM}(?!\s*%)")
# The amount that ends a row, with nothing glued before it: not "-120,00". Its currency
# may stand in the column before.
_LAST_AMOUNT = re.compile(rf"(?<![\d.,'-])(?:(?<![a-z]){_CURRENCY} *)?(?P<amount>{_SUM})\s*{_CURRENCY}?$")
# A cell that ends with a number, and the numbers that may be an amount: "50",
# "2 000", "-200". Not a phone number ("01 23 45 67 89") nor a date.
LAST_NUMBER = re.compile(
    rf"(?:^|[\s:€$£])[-–−+(]?\s?(?P<number>\d[\d .,']*)[-–−—)]{{0,2}}(?:\s?(?:{_CURRENCY}|h\.?t\.?|ttc|net))*$")
_WHOLE_AMOUNT = re.compile(r"[1-9]\d{0,2}(?:[ .,']\d{3})+|[1-9]\d*")
_MAYBE_AMOUNT = re.compile(rf"(?:{_WHOLE_AMOUNT.pattern})(?:[.,]\d)?")
_YEAR = re.compile(r"[a-z]+ (?:19|20)\d\d$")             # "octobre 2026", in one cell
# The whole label of a reference: "n° client", "numero de facture", "invoice no.".
_REFERENCE = re.compile(
    r"(?=.*\b(?:n°|no\b|num\b|numero|number|ref\b|reference|siren|siret|client|customer|facture|invoice))"
    r"(?:(?:no|num|numero|number|votre|notre|your|our|de|du|ref|reference|siren|siret|client|customer|"
    r"facture|invoice|commande|order|devis|quote|contrat|contract|dossier)\b|n°|[ .:'])+")
PERCENT = re.compile(r"\(?\d+(?:[.,]\d+)?\s*%\)?")
COLUMN_GAP = "   "         # what visual_lines puts between two columns
_ONLY_A_CURRENCY = re.compile(rf"[( ]*{_CURRENCY}[ )]*")
_WITHOUT = re.compile(r"ohne|hors|excl\.?|exkl\.?")
# "zzgl. MwSt." (plus VAT) is the VAT, but "Summe zzgl. MwSt." may be the sum before it.
_ON_TOP = re.compile(r"\b(?:zzgl|zuzuglich)\b\.?")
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
CHARGE = re.compile(
    rf"\b(?:{'|'.join(sorted(DISCOUNT_WORDS))}|acomptes?|arrhes|avoirs?|frais|port|livraison|transport"
    r"|timbres?|retenue|caution|consigne|participation|contribution|deja|regle|debours"
    r"|shipping|deposit|handling|allowance|charges?|freight|delivery|paid|credit|tip)\b")
# Legal notices quote these words and an amount without charging anything.
NOTICE = re.compile(r"\b(?:recouvrement|retard|penalites?|anticipe|comptant|capital|late payment|recovery|indemnite forfaitaire)\b")
# Part of the net pays no VAT, or the VAT is on something else.
NOT_TAXED = re.compile(
    r"\b(?:exoner\w*|exempt\w*|debours|non (?:soumis|assujetti)\w*|hors champ|autoliquid\w*|reverse charge|marge)\b")
# Added to the total to pay, never to the net: no VAT on them.
OUTSIDE_THE_NET = re.compile(r"\b(?:taxe de sejour|timbres?|immatriculation|carte grise|plaidoirie|debours|consignes?)\b")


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

def label_kind(label: str) -> str:
    """What a label names, "other" when it says anything we do not know.

    Examples:
        >>> [label_kind(text) for text in ("total ht", "montant de la tva", "total ttc", "net a payer ttc", "total")]
        ['net', 'vat', 'gross', 'due', 'total']
        >>> label_kind("total ht lot 2"), label_kind("total ht / ttc")
        ('other', 'other')
        >>> label_kind("ttc (tva incluse)"), label_kind("tva incluse")        # the second may be the VAT
        ('gross', 'included')
        >>> label_kind("zzgl. mwst."), label_kind("summe zzgl. mwst.")       # the second may be the net
        ('vat', 'other')
    """
    label = label.strip()
    if on_top := _ON_TOP.match(label):
        return "vat" if label_kind(label[on_top.end():]) == "vat" else "other"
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


def parse_amount(text: str) -> float:
    """The value of a printed amount, whatever separates its thousands.

    Example:
        >>> parse_amount("1 200,50"), parse_amount("1'000.00"), parse_amount("1.000"), parse_amount("15")
        (1200.5, 1000.0, 1000.0, 15.0)
    """
    digits = int(re.sub(r"\D", "", text))
    return digits / 100 if re.fullmatch(MONEY, text) else float(digits)


def cell_readings(cell: str) -> list[float]:
    """The numbers a table cell may hold: "1,000" is 1 or 1 000. None for a text.

    Example:
        >>> cell_readings("1 200,50 eur"), cell_readings("1,5 h"), cell_readings("1,000"), cell_readings("octobre 2026")
        ([1200.5], [1.5], [1.0, 1000.0], [])
    """
    match = _NUMBER_CELL.fullmatch(cell)
    if not match:
        return []
    number = match["number"]
    if re.fullmatch(MONEY, number):
        return [parse_amount(number)]
    readings = {float(re.sub("[ ']", "", number).replace(",", "."))}
    if _WHOLE_AMOUNT.fullmatch(number):
        readings.add(parse_amount(number))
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
    numbers = [cell_readings(cell) for cell in cells if not PERCENT.fullmatch(cell)][-3:]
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
        last = LAST_NUMBER.search(cell)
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
    money = ANY_MONEY.findall(text)
    if not money:
        cells = text.split(COLUMN_GAP)
        kind = "other" if _line_amounts(cells) else "number" if _may_hold_an_amount(cells) else ""
        return Row(kind, 0.0, rates, text)
    bare = re.sub(rf"\s*{PERCENT.pattern}$", "", text)      # a column with the VAT rate
    last = _LAST_AMOUNT.search(bare)
    if not last:
        return Row("other", 0.0, rates, text)
    amount = parse_amount(last["amount"])
    if line_amounts := _line_amounts(bare.split(COLUMN_GAP)):
        return Row("line" if len(line_amounts) == 1 else "other", min(line_amounts), rates, text)
    cells = PERCENT.sub("", bare[:last.start()]).rstrip(" :.=()@-").split(COLUMN_GAP)
    label = cells.pop()
    if cells and _ONLY_A_CURRENCY.fullmatch(label):             # "Total   TTC   (Euros)", not "Solde   TTC   (Euros)"
        label = " ".join([*cells, label])
    elif cells and _WITHOUT.fullmatch(cells[-1]):               # "Rechnungssumme   ohne   USt" is not a VAT
        label = " ".join([*cells[-2:], label])
    elif _ON_TOP.search(" ".join([*cells, label])):             # "Summe   zzgl. MwSt." is not a VAT either
        label = " ".join([*cells, label])
    kind = label_kind(label) if len(money) == 1 else "other"
    return Row(kind, amount, rates, text)
