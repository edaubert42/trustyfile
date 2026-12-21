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
line of the table, where it could count, silences the check. An e-invoice with
its XML is not read here, arithmetic.py compares the two.

shortcut: French and English labels, one label and its amount per visual row.
Extend when documents laid out otherwise are analysed.
"""

import logging
import re
from typing import NamedTuple

from src.models import Flag
from src.modules.identity import _is_digital_native_page
from src.modules.payslip import _normalize, line_percents, visual_lines
from src.modules.span_conflict import money_value

logger = logging.getLogger(__name__)

TOLERANCE = 0.02            # each printed amount is rounded to the cent
SWISS_ROUNDING = 0.05       # totals in francs are rounded to 5 centimes
ROUNDING_PER_ROW = 0.01     # VAT and lines are often rounded one by one
MAX_LINES_COMBINED = 12     # see _taxed_in_part

_CURRENCY = r"(?:€|\$|£|eur|euros?|usd|gbp|chf)"
_MONEY = r"(?:\d{1,3}(?:[ .,']\d{3})+|\d+)[.,]\d{2}(?![\d.,]*\d)"
# The amount that ends a row, with nothing glued before it: not "-120,00".
_LAST_AMOUNT = re.compile(rf"(?<![\d.,'-])(?:{_CURRENCY} ?)?(?P<amount>{_MONEY})\s*{_CURRENCY}?$")
_ANY_MONEY = re.compile(rf"(?<![\d.,]){_MONEY}(?!\s*%)")
_PERCENT = re.compile(r"\(?\d+(?:[.,]\d+)?\s*%\)?")
# An amount printed without cents: "15 €", "€15", or a column of digits alone.
_WHOLE_MONEY = re.compile(rf"(?<![\d.,])\d+\s*{_CURRENCY}(?![a-z])|(?:[€$£]|\b(?:eur|usd|gbp|chf))\s*\d+(?![.,]?\d)")
_WHOLE_CELL = re.compile(r"\d{1,3}(?: \d{3})+|\d+")
_COLUMN_GAP = "   "         # what visual_lines puts between two columns
# The label of an identifier, not of an amount: "n° client", "numero de facture".
# No digit in it: "reference 1042   2000" may be an item and its price.
_IDENTIFIER = re.compile(r"\D*\b(?:n°|no[.:]|no$|(?:numero|number|ref|reference|siren)\b)\D*")
# The titles of the table: "designation   qte   p.u. ht   montant ht".
_COLUMN_TITLE = re.compile(
    r"\b(?:designation|description|libelle|article|item|qte|quantite|qty|quantity|prix|p\.? ?u|price|montant|amount)\b")

# A cell of the table: "3", "1,5 h", "0,1234", "200,00 eur".
_NUMBER_CELL = re.compile(
    rf"(?:{_CURRENCY} ?)?(?P<number>\d{{1,3}}(?:[ .,']\d{{3}})+[.,]\d{{2}}|\d{{1,3}}(?: \d{{3}})+|\d+(?:[.,]\d+)?)"
    rf"\s*(?:{_CURRENCY}|[a-z]{{1,8}}\.?)?")

# --- Labels, as sets of words. A label with any other word is not one of ours.
_NET_WORDS = frozenset({"ht", "hors", "excl", "excluding", "subtotal", "sous"})
_GROSS_WORDS = frozenset({"ttc", "incl", "including", "comprise", "comprises", "incluse", "incluses", "grand"})
# What is left to pay: honestly lower than the total after a deposit.
_DUE_WORDS = frozenset({"payer", "regler", "due"})
_VAT_WORDS = frozenset({"tva", "vat"})
_NEUTRAL_WORDS = frozenset({
    "total", "montant", "amount", "net", "general", "toutes", "taxe", "taxes", "tax", "de", "la", "du", "a",
    "au", "taux", "at", "of", "en", "facture", "invoice", "eur", "euro", "euros",
})
_LABEL_WORDS = _NET_WORDS | _GROSS_WORDS | _DUE_WORDS | _VAT_WORDS | _NEUTRAL_WORDS

# Something was added to the net, or taken from the total. Whole words only:
# "support" is not "port".
_CHARGE = re.compile(
    r"\b(?:acomptes?|arrhes|remises?|escomptes?|rabais|ristournes?|avoirs?|frais|port|livraison|transport"
    r"|timbres?|retenue|caution|consigne|participation|contribution|deja|regle|debours"
    r"|shipping|discounts?|deposit|handling|allowance|charges?|freight|delivery|paid|credit|tip)\b")
# Legal notices quote these words and an amount without charging anything.
_NOTICE = re.compile(r"\b(?:recouvrement|retard|penalites?|anticipe|comptant|capital|late payment|recovery)\b")
# Part of the net pays no VAT, or the VAT is on something else.
_NOT_TAXED = re.compile(
    r"\b(?:exoner\w*|exempt\w*|debours|non (?:soumis|assujetti)\w*|hors champ|autoliquid\w*|reverse charge|marge)\b")
# Lines that are printed but not added: the content of a pack, an option.
_NOT_ADDED = re.compile(r"\b(?:dont|inclus\w*|compris\w*|options?|optionnel\w*|variantes?|included|optional)\b")


class Row(NamedTuple):
    """One visual row. `rates`: its percentages. `kind`: "net", "vat", "gross",
    "due" (left to pay), "total" (the word alone), "line" (quantity x price =
    amount), "other" (holds money, not explained) or "" (no money).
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
    """
    words = set(re.findall(r"[^\W_]+", label.replace("h.t", "ht").replace("t.t.c", "ttc").replace("t.v.a", "tva")))
    if not words or not words <= _LABEL_WORDS:
        return "other"
    net, gross = words & _NET_WORDS, words & _GROSS_WORDS
    if words & _DUE_WORDS:
        return "other" if net else "due"
    if net and gross:
        return "other"
    if net or gross:
        return "net" if net else "gross"
    if words & _VAT_WORDS:
        return "vat"
    return "total" if "total" in words else "other"


def _number(cell: str) -> float | None:
    """The number a table cell holds, None when it holds anything else.

    Example:
        >>> _number("1 200,50 eur"), _number("1,5 h"), _number("2 000"), _number("octobre 2026")
        (1200.5, 1.5, 2000.0, None)
    """
    match = _NUMBER_CELL.fullmatch(cell)
    if not match:
        return None
    number = match["number"]
    if re.fullmatch(_MONEY, number):
        return money_value(number)
    return float(number.replace(" ", "").replace(",", "."))


def _is_table_line(cells: list[str]) -> bool:
    """True when the last three numbers of a row are quantity, price, amount."""
    numbers = [_number(cell) for cell in cells if not _PERCENT.fullmatch(cell)][-3:]
    if len(numbers) < 3 or None in numbers:
        return False
    quantity, price, amount = numbers
    return abs(quantity * price - amount) <= TOLERANCE


def _is_identifier(cells: list[str]) -> bool:
    """True when the label before the last cell says it is a number, not money.

    Example:
        >>> _is_identifier(["n° client", "4521"]), _is_identifier(["forfait n° 3", "2000"])
        (True, False)
    """
    return len(cells) > 1 and _IDENTIFIER.fullmatch(cells[-2]) is not None


def _unread_money(text: str, rates: tuple[float, ...]) -> bool:
    """True when a row without a cent amount may still add or remove money.

    A discount given as a percentage alone, or an amount without cents. Legal
    notices ("capital de 10 000 €") are not one, nor is a customer number.

    Example:
        >>> [_unread_money(t, ()) for t in ("frais de port   15 €", "capital de 10 000 €", "n° client   4521")]
        [True, False, False]
    """
    if _NOTICE.search(text):
        return False
    if rates and _CHARGE.search(text):
        return True
    if _WHOLE_MONEY.search(text):
        return True
    cells = text.split(_COLUMN_GAP)
    return len(cells) > 1 and _WHOLE_CELL.fullmatch(cells[-1].strip()) is not None and not _is_identifier(cells)


def read_row(row: str) -> Row:
    """Read one visual row.

    Examples:
        >>> read_row("TVA (20%) :   200,00 EUR")
        Row(kind='vat', amount=200.0, rates=(20.0,), text='tva (20%) :   200,00 eur')
        >>> read_row("Support octobre   2   200,00   400,00").kind
        'line'
        >>> read_row("Frais de port   12,00").kind, read_row("Merci de votre confiance").kind
        ('other', '')
    """
    text = _normalize(row).strip()
    rates = tuple(line_percents(text))
    money = _ANY_MONEY.findall(text)
    if not money:
        return Row("other" if _unread_money(text, rates) else "", 0.0, rates, text)
    text = re.sub(rf"\s*{_PERCENT.pattern}$", "", text)      # a column with the VAT rate
    last = _LAST_AMOUNT.search(text)
    amount = money_value(last["amount"]) if last else None
    if amount is None:
        return Row("other", 0.0, rates, text)
    if _is_table_line(text.split(_COLUMN_GAP)):
        return Row("line", amount, rates, text)
    label = _PERCENT.sub(" ", text[:last.start()]).rstrip(" :.=()@-").split(_COLUMN_GAP)[-1]
    kind = _label_kind(label) if len(money) == 1 else "other"
    return Row(kind, amount, rates, text)


# =============================================================================
# THE THREE CHECKS
# =============================================================================

def _only(rows: list[Row], kind: str) -> float | None:
    """The amount of this kind when the document gives one value only."""
    values = {row.amount for row in rows if row.kind == kind}
    return values.pop() if len(values) == 1 else None


def _same(a: float, b: float, slack: float = TOLERANCE) -> bool:
    return abs(a - b) <= slack + 1e-6


def _name_the_total(rows: list[Row]) -> list[Row]:
    """Read "Total" alone as the total to pay, or as the net when it equals it."""
    nets = {row.amount for row in rows if row.kind == "net"}
    return [row._replace(kind="net" if row.amount in nets else "gross") if row.kind == "total" else row
            for row in rows]


def _totals_block(rows: list[Row]) -> list[Row]:
    """The rows from the net to the total that follows it (or precedes it)."""
    net = max(i for i, row in enumerate(rows) if row.kind == "net")
    grosses = [i for i, row in enumerate(rows) if row.kind == "gross"]
    gross = next((i for i in grosses if i > net), grosses[-1])
    vat = min((i for i, row in enumerate(rows) if row.kind == "vat"), key=lambda i: abs(i - net))
    return rows[min(net, gross, vat):max(net, gross, vat) + 1]


def _check_totals(rows: list[Row], net: float, vat: float, gross: float) -> Flag | None:
    swiss = any("chf" in row.text for row in rows)
    if _same(net + vat, gross, SWISS_ROUNDING if swiss else TOLERANCE):
        return None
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
    if not lines or len(lines) > MAX_LINES_COMBINED:
        return True
    sums = {0.0}
    for amount in lines:
        sums |= {total + amount for total in sums}
    return any(_same(total, base, slack) for total in sums)


def _check_rate(rows: list[Row], net: float, vat: float) -> Flag | None:
    rates = {rate for row in rows if row.kind in ("vat", "line") or re.search(r"\b(?:tva|vat)\b", row.text)
             for rate in row.rates}
    if len(rates) != 1 or not vat or any(_NOT_TAXED.search(row.text) for row in rows):
        return None
    rate, = rates
    slack = TOLERANCE + ROUNDING_PER_ROW * sum(row.kind == "line" for row in rows)
    # An amount of the page may be the part of the net that is taxed.
    bases = {net} | {money_value(m) or 0.0 for row in rows for m in _ANY_MONEY.findall(row.text)}
    if any(_same(base * rate / 100, vat, slack) for base in bases):
        return None
    expected = round(net * rate / 100, 2)
    if vat < expected and _taxed_in_part(rows, vat * 100 / rate, slack * 100 / rate):
        return None
    return Flag(
        severity="critical", code="ARITH_VISIBLE_VAT_RATE_MISMATCH",
        message=f"{rate:g} % of {net:.2f} is {expected:.2f}, but the VAT printed is {vat:.2f}",
        details={"net": net, "rate": rate, "vat": vat, "expected": expected})


def _above_the_table(rows: list[Row]) -> int:
    """How many rows stand above the column titles, 0 when no titles are found.

    Example:
        "Client   4521", "Désignation   Qté   P.U. HT   Montant HT", "Conseil   3   200,00   600,00" -> 1
    """
    for i, row in enumerate(rows):
        titles = [cell for cell in row.text.split(_COLUMN_GAP) if _COLUMN_TITLE.search(cell)]
        if not row.kind and len(titles) >= 3:
            return i
    return 0


def _is_bare_number(row: Row) -> bool:
    """True for "Client   4521": a number, and nothing that says it is money."""
    return row.kind == "other" and not any(
        pattern.search(row.text) for pattern in (_ANY_MONEY, _WHOLE_MONEY, _CHARGE))


def _check_lines(rows: list[Row], net: float, gross: float | None) -> Flag | None:
    first_net = next(i for i, row in enumerate(rows) if row.kind == "net")
    lines = [i for i, row in enumerate(rows) if row.kind == "line"]
    if not lines or lines[-1] > first_net:
        return None
    # "Remise 10 %": how much it takes off is not printed, wherever it stands.
    if any(row.rates and _CHARGE.search(row.text) and not _ANY_MONEY.search(row.text)
           and not _NOTICE.search(row.text) for row in rows):
        return None
    above_the_table = _above_the_table(rows[:lines[0]])
    for i, row in enumerate(rows[:first_net]):
        if i < above_the_table and _is_bare_number(row):
            continue        # a customer number, a postcode: items come after the titles
        # "Forfait   50": an amount without cents, inside the table.
        cells = row.text.split(_COLUMN_GAP)
        in_table = i > lines[0] and _number(cells[-1]) is not None and not _is_identifier(cells)
        if row.kind != "line" and (row.kind or in_table) or row.kind == "line" and _NOT_ADDED.search(row.text):
            return None
    total = round(sum(rows[i].amount for i in lines), 2)
    slack = TOLERANCE + ROUNDING_PER_ROW * len(lines)
    # Prices to the public are printed with VAT: their sum is the total to pay.
    if _same(total, net, slack) or gross is None or _same(total, gross, slack):
        return None
    return Flag(
        severity="critical", code="ARITH_VISIBLE_LINES_MISMATCH",
        message=f"The {len(lines)} lines add up to {total:.2f}, but the net printed is {net:.2f}",
        details={"lines": total, "count": len(lines), "net": net})


def check_rows(rows: list[str]) -> Flag | None:
    """The three checks on the visual rows of a document.

    Example:
        "Total HT 1 000,00", "TVA 20 % 200,00", "Total TTC 4 200,00"
        -> Flag(critical, ARITH_VISIBLE_TOTALS_MISMATCH, details={"net": 1000.0,
                "vat": 200.0, "gross": 4200.0, "expected": 1200.0})
    """
    read = _name_the_total([read_row(row) for row in rows])
    net, vat, gross = (_only(read, kind) for kind in ("net", "vat", "gross"))
    if net is None:
        return None
    charged = any(row.kind == "other" and _CHARGE.search(row.text) and not _NOTICE.search(row.text)
                  for row in read)
    if not (charged or vat is None or gross is None
            or any(row.kind not in ("net", "vat", "gross", "") for row in _totals_block(read))):
        flag = _check_totals(read, net, vat, gross) or _check_rate(read, net, vat)
        if flag:
            return flag
    return _check_lines(read, net, gross)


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
