"""A list that ends with a total: its lines add up to it.

Any document may hold one: rent receipt, benefits of a month, final settlement,
tax refund. An honest list may also hold lines that are not part of the total
("dont ...", a sub-total, a saving shown for information). So a total counts as
wrong only when no choice of the lines, added or taken off, gives it, and when
no other number of the document explains the gap (an amount carried from
another page or section).
"""

import re
from itertools import accumulate

from src.models import Flag
from src.modules.coherence.document_day import _MONTH as _MONTH_NAME, written_dates
from src.modules.coherence.sheet import NEW_PAGE, Sheet, sums
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_SUM"

MAX_LINES = 9                   # 3 to the power 9: twenty thousand choices
MAX_LISTS = 60
ROWS_ABOVE = 4                  # without any number, for a list to start there

# "Loyer hors charges   650,00 eur": a label without digits, a gap, one number
_NUMBER = r"[-+]? ?(?:\d{1,3}(?: \d{3})+|\d+)(?:,\d{2})?"
_LINE = re.compile(rf"^((?:\d{{2}}/\d{{2}}/\d{{4}}|\d{{1,3}} {{2,}}[a-z]|[a-z(])[^\d]*?) {{2,}}({_NUMBER})(?: ?(?:€|eur|euros?|%))?$")
# Not "total des cotisations" nor "total remises": the list above holds something else
_TOTAL = re.compile(r"^(?:montant )?total(?: (?:general|a payer|a regler|du|paye|debite|regle|verse|recu|"
                    r"cc|charges comprises|quittance|des prestations))?$|^net paye$")
# What is left of a total when something is taken off
_REST = re.compile(r"^(?:solde(?! de (?:conges|rtt|jours|repos))|somme a (?:vous rembourser|payer|regler)|reste a (?:payer|regler|votre charge)|net a payer)\b")
_BASE = re.compile(r"\b(?:total|net|montant|impot|loyer|brut|facture)\b")
# A number that is multiplied, or that no list adds up
_NOT_AN_ITEM = re.compile(r"\b(?:quantites?|nombre|prix|tarif|taux|heures?|km|distance|volume|index|base|depenses?|capital|montant (?:emprunte|paye)|"
                          r"mensualites?|adultes?|enfants?|points|cours|coefficient|plafond|franchise|ressources|quotient|surface|consommation|unitaire)\b")
# "Net social", "Net imposable", "Net payé": three readings of one pay, not a list
_ANOTHER_NET = re.compile(r"\b(?:nets?|imposables?)\b")
_TITLE = re.compile(r":$|^[^\d]*\bmontants?\b[^\d]*$")
# Or with an amount and a mark, that _LINE does not read: "600,00 € TTC", "80,00 (1)", "12,40 B". Not "bâtiment 3 B"
_ENDS_WITH_A_NUMBER = re.compile(r"(?:\d(?: ?(?:€|eur|euros?|%))?|[.,]\d\d(?: ?(?:€|eur|euros?))?(?: *\*+| *\(\w{1,2}\)| +(?:ttc|ht|[a-z])))$")
_MONTH = re.compile(r"(?<![\d/.,])(?:0?[1-9]|1[0-2])/20\d\d$")
# A day of a period, without its year: "du 01/11", "1er", "du 01 au", "du 15 novembre au"
_DAY = re.compile(rf"\b(?:du|au|le) \d\d?/\d\d?(?![\d/.,])|\b1er\b|\bdu \d\d?(?: {_MONTH_NAME})? au\b")
# The list goes on from or to another page. "suite" only as such a mark: "Suite à votre demande" is prose
_CARRIED = re.compile(r"\b(?:report|a reporter|page precedente)\b|\(suite\)|(?:^|- |page \d )suite$|"
                      r"\bsuite (?:de la (?:liste|page)|du (?:detail|tableau|releve|decompte))\b")
_ANY_NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?: \d{3})+|\d+)(?:,\d{2})?(?![\d,])")


def _cents(text: str) -> int:
    """A printed number, in cents.

    Example:
        >>> _cents("- 3 100"), _cents("1 200,50")
        (-310000, 120050)
    """
    units, _, cents = re.sub(r"[ +]", "", text).partition(",")
    return int(units + (cents or "00"))


def _may_be_an_item(row: str) -> bool:
    """The row ends with a number. When this number is a date, the row must hold another one, that may be an amount.

    Examples:
        "bail numero 4512", "acompte 200 le 03/11/2026" -> True
        "periode du 01/11 au 30/11/2026", "du 1er au 30 novembre 2026", "periode : 11/2026", "quittance de novembre 2026" -> False
    """
    row = _MONTH.sub(r"01/\g<0>", row)          # written_dates reads whole dates
    if not _ENDS_WITH_A_NUMBER.search(row):
        return False
    dates = list(written_dates(row))
    if not dates or dates[-1].end < len(row):
        return True
    starts = [0, *(date.end for date in dates)]
    return any(re.search(r"\d", _DAY.sub("", row[start:date.start])) for start, date in zip(starts, dates))


def _starts_a_list(rows: list[str]) -> bool:
    """Nothing above the first line belongs to the list: a title just above, or no number."""
    return not rows or bool(_TITLE.search(rows[-1])) or not any(map(_may_be_an_item, rows))


def _lists(rows: list[str]) -> list[tuple[str, int, list[int], int]]:
    """The lists of a document: total as printed, its value, the lines above it, the margin.

    The amounts of a list are all printed the same way, with or without cents.
    Without cents, each line may be rounded to the euro. A title between two
    lines opens a section of the same list: its total may count them all. So may
    the first total of a page when the page before ends without one: not read.
    """
    lists = []
    run: list[tuple[str, int, bool]] = []       # label, cents, printed with cents
    whole = False                               # the list is read from its first line
    waiting = cut = False                       # lines still without a total: at all, on a page before
    apart: list[int] = []                       # the amounts above since the last total, cut from this list by a text
    for i, row in enumerate(rows):
        if row == NEW_PAGE:
            cut = waiting
            continue
        line = _LINE.match(row)
        if not line and run and _TITLE.search(row):
            continue
        if not line or _NOT_AN_ITEM.search(line[1]):
            apart += [cents for _, cents, _ in run] + ([_cents(line[2])] if line else [])
            run, whole = [], False
            continue
        label, value, with_cents = line[1], _cents(line[2]), "," in line[2]
        rest = _REST.match(label)
        if not (rest or _TOTAL.match(label)):
            whole = whole if run else _starts_a_list(rows[max(0, i - ROWS_ABOVE):i])
            run.append((label, value, with_cents))
            waiting = True
            continue
        if rest:                                # "Impôt net 2 214", "Retenue - 3 100": the total, then what is taken off
            run = run[max((at for at, (_, cents, _) in enumerate(run) if cents >= 0), default=0):]
            whole = len(run) > 1 and bool(_BASE.search(run[0][0]))
        elif label == "net paye":               # without a deduction, what was taken off is not printed
            whole = whole and any(cents < 0 for _, cents, _ in run) and not any(_ANOTHER_NET.search(line) for line, *_ in run)
        whole = whole and (bool(rest) or not cut)
        amounts, margin = [cents for _, cents, _ in run], 2 if with_cents else 50 * len(run)
        if any(abs(sum(amounts) + above - value) <= margin for above in accumulate(reversed(apart))):
            whole = False                       # "Consultation 200,00", five lines on it, then the other fees
        if whole and 2 <= len(run) <= MAX_LINES and all(same == with_cents for *_, same in run):
            lists.append((line[2].strip(), abs(value), amounts, margin))
        run, whole, waiting, cut, apart = [], False, False, False, []
    return lists[:MAX_LISTS]


def check_list_total(sheet: Sheet) -> Flag | None:
    """A list with one amount a line, then its total, or what is left to pay.

    Examples:
        "Loyer 650,00", "Charges 85,00", "Total payé 1 735,00" -> Flag(kind="list_total")
        "Impôt 2 214", "Retenue à la source - 3 100", "Somme à vous rembourser 1 886" -> the same
    """
    rows = [re.sub(r"[–—−]", "-", re.sub(r"\.{4,}", "  ", row)) for row in sheet.rows]
    if any(_CARRIED.search(row) for row in rows):
        return None
    numbers = {cents for text in _ANY_NUMBER.findall(sheet.flat) if (cents := _cents(text)) >= 100}
    for printed, total, lines, margin in _lists(rows):
        gaps = {abs(total - made) for made in sums(lines)}
        explained = numbers & gaps - {total, *map(abs, lines)}
        if min(gaps) > margin and not explained:
            return finding(CODE, "list_total", printed, sheet.page_of(printed))
    return None


CHECKS = (check_list_total,)
