"""
Which row of the new page is which row of the old one, and whether the page kept its layout.
"""

import difflib
import itertools
import re
from collections import Counter

from src.modules.overlay.revision_diff.row_changes import _row_changes, _values_of_moved_row
from src.modules.shared.page_rows import ROW_Y_TOL
from src.modules.shared.values import CURRENCY_WORDS, MONTH

# Reflow guard (page level). A targeted edit leaves almost every row of the
# page byte-for-byte identical; a regenerated / re-laid-out revision changes
# most of them. We only trust a row diff when the page around it is stable.
#   - MIN_STABLE_ROWS: too few rows => nothing to compare the change against.
#   - MIN_STABLE_FRACTION: measured on the corpus, a name change leaves 12/14
#     rows stable (86 %), the real invoice_FRW 32/38 (84 %). 75 % keeps both
#     while rejecting a page where a quarter of the rows moved.
MIN_STABLE_ROWS = 3
MIN_STABLE_FRACTION = 0.75


def _closest_row(row: dict, candidates: list[dict]) -> dict | None:
    """The candidate row at (nearly) the same height as `row`, or None."""
    near = [c for c in candidates if abs(c["cy"] - row["cy"]) <= ROW_Y_TOL]
    if not near:
        return None
    return min(near, key=lambda c: abs(c["cy"] - row["cy"]))


def _rows_by_height(old_rows: list[dict], new_rows: list[dict]) -> tuple[int, list]:
    """Pair each old row with the new row printed at the same height.

    Returns:
        (number of identical pairs, the (old_row, new_row) pairs that differ).
        A row with nothing at its height is in neither.
    """
    stable, differing = 0, []
    for row in old_rows:
        twin = _closest_row(row, new_rows)
        if twin is None:
            continue
        if twin["toks"] == row["toks"]:
            stable += 1
        else:
            differing.append((row, twin))
    return stable, differing


def _same_layout(stable: int, old_rows: list[dict], redone: int = 0) -> bool:
    """Reflow guard: enough rows are unchanged for the others to be compared.

    `redone`: see _redone_rows.
    """
    return stable >= MIN_STABLE_ROWS and stable + redone >= MIN_STABLE_FRACTION * len(old_rows)


def _redone_rows(differing: list[tuple[dict, dict]]) -> int:
    """How many rows kept their words and only changed their figures, 0 for an honest update.

    A forger who redoes every sum of a table changes most of the rows of the page.
    So does an issuer who saves the next month over the last one, or somebody who
    fills a form in several times. There, another date changes too, or a row gets
    a figure in place of nothing or of 0,00.

    Example:
        "Salaires 27 480", "Impôt 1 472" -> "Salaires 47 480", "Impôt 5 872"  -> 2
        the same two rows, and "Mai 2026" -> "Juin 2026" or "le 02/05/2026" -> "le 02/06/2026"  -> 0
    """
    for old, new in differing:
        texts = [_spaced_text(row) for row in (old, new)]
        before, after = (sum(any(digit in "123456789" for digit in number)
                             for number in _NUMBER.findall(text)) for text in texts)
        if before < after or _another_date(*texts):
            return 0
    return sum(_has_label(old) and _row_label(old) == _row_label(new) for old, new in differing)


def _another_date(old_text: str, new_text: str) -> bool:
    """True if a date of a row is not the same in its two versions, or if its week or quarter is the next one.

    "15.05" may be a day of May or an amount: it is a date only if what took its
    place can be one too.

    Example:
        "le 02/05/2026" -> "le 02/06/2026", "du 15.05" -> "du 15.06", "Semaine 14" -> "Semaine 15"  -> True
        "Frais 12.05" -> "Frais 24.50", "Heures par semaine : 35" -> "Heures par semaine : 39"  -> False
    """
    texts = (old_text, new_text)
    if len({tuple(found.casefold() for found in _DATED.findall(text)) for text in texts}) > 1:
        return True
    periods = ([int(after or before) for after, before in _PERIOD.findall(text)] for text in texts)
    if any(new == old + 1 or new == 1 < old for old, new in zip(*periods)):
        return True
    return any(old != new and _DOTTED_DATE.fullmatch(old) and _DOTTED_DATE.fullmatch(new)
               for old, new in zip(*map(_NUMBER.findall, texts)))


def _spaced_text(row: dict) -> str:
    """The text of a row (_split_values), its columns apart.

    Words farther apart than a space (half their height) are not one number.

    Example:
        "Cumul", "1 ", "200" and, far to the right, "300" -> "Cumul 1 200 | 300"
    """
    words = row["words"]
    return words[0][4].strip() + "".join(
        (" | " if word[0] - left[2] > (word[3] - word[1]) / 2 else " ") + word[4].strip()
        for left, word in zip(words, words[1:]))


# One figure, thousands apart included: "27 000" or "27'000" is one, not "27" and a zero
_NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:[   '’]\d{3}(?!\d))+(?:[.,]\d+)?|\d+(?:[.,]\d+)*")

# Two parts of a date with a dot: "15.05", "3.6", or the month first, "04.26" (2026), "04.30".
# "18.74", "8.00" and "12.00" are amounts
_DOTTED_DATE = re.compile(r"(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])"
                          r"|(?:0[1-9]|1[0-2])\.(?:0[1-9]|[12]\d|3[01])")

# The number of a week or of a quarter: "Semaine n° 14", "KW 14 2026", "Q1", "2e trimestre"
_PERIOD = re.compile(r"\b(?:semaine|week|kw|trimestre|quarter|quartal|q|t)(?: n[o°])?\W{0,3}(\d{1,2})\b(?![.,]\d)|"
                     r"\b([1-4])\W?(?:er?|[èe]me|st|nd|rd|th)? (?:trimestre|quarter|quartal)\b", re.I)

# What says when a paper was made: "14/10/2026", "2026", "3 mai", "Sept. 17", "march"
_DATED = re.compile(
    r"\b\d{1,2}(?:[/-]\d{1,2}|[/.-]\d{1,2}[/.-]\d{2,4})\b(?![.,]?\d)|\b(?:19|20)\d\d\b|"
    r"(?:\b(?:0?[1-9]|[12]\d|3[01])(?:er|st|nd|rd|th)? (?:of )?)?"         # the day before the month
    rf"\b{MONTH}"
    # ... or after it, never the start of a sum: "mars 27 480"
    r"(?: (?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b(?:(?=,? (?:19|20)\d\d\b)|(?![ .,]?\d)))?",
    re.I)


def _around_values(row: dict) -> str:
    """The text of a row (_split_values) around its values: "lot 3 : 45,00" -> "lot3:<amount>"."""
    return "".join(word[6] or tok for word, tok in zip(row["words"], row["toks"]))


def _row_label(row: dict) -> str:
    """Same as _around_values with every number alike: "lot 3 : 45,00" -> "lot0:<amount>".

    A number without cents may be a value, whose digits say nothing about its line.
    """
    return re.sub(r"\d[\d.,]*", "0", _around_values(row))


def _rows_by_unique_label(rows: list[dict], changed: list[dict]) -> dict[str, dict]:
    """The changed rows of a page whose label (_around_values) no other row of it has.

    A row without a word around its values has no label: "45,00 EUR" removed
    here and "90,00 EUR" added there are two lines, "Frais : 45,00" and
    "Frais : 90,00" are one.
    """
    count = Counter(map(_around_values, rows))
    return {_around_values(row): row for row in changed
            if count[_around_values(row)] == 1 and _has_label(row)}


def _has_label(row: dict) -> bool:
    """True if a real word (3+ letters, as in _is_value_change), currencies apart, stands around
    the values of the row: "Frais : 45,00", not "1 x 45,00 EUR", "HT : 45,00" nor "Le 14/10/2026".
    """
    return any(word.casefold() not in CURRENCY_WORDS
               for part in row["words"] if not part[6]
               for word in re.findall(r"[^\W\d_]{3,}", part[4]))


def _moved_in(old_row: dict, new_row: dict, old_rows: list[dict],
              new_rows: list[dict]) -> bool:
    """True if the new row is another line of the old page, now at the place of old_row.

    Example:
        old ["Frais : 164,82", "Total : 857,36"], new ["Total : 857,36"]: the
        fees were removed and the total moved up. No value was replaced.
        With a second "Total : 857,36" in the new page, it was copied over the fees.
    """
    before, after = (sum(row["toks"] == new_row["toks"] for row in rows)
                     for rows in (old_rows, new_rows))
    return after <= before and _row_label(old_row) != _row_label(new_row)


def _replaced_pairs(old_block: list[dict], new_block: list[dict],
                    old_rows: list[dict], new_rows: list[dict]) -> list[tuple[dict, dict]]:
    """Pair, one to one, the rows of a changed block where a value was replaced.

    Only a pair that reports a value counts: otherwise a line that was removed
    or that moved could take the new row, and hide the value really replaced.
    The rows with the most similar text around their values go first. Between
    equal ones: in order when that explains the whole block, then the most words
    in common ("Lot 3", the date of a bank line), the same height, the most
    similar values (a retyped amount most often keeps its length).

    Example:
        old ["Frais : 1 450,00", "Total : 950,00"], new ["Total : 1 800,00"]
        -> [("Total : 950,00", "Total : 1 800,00")]
    """
    def reports_a_value(pair: tuple[dict, dict]) -> bool:
        return (not _moved_in(*pair, old_rows, new_rows)
                and bool(_values_of_moved_row(_row_changes(*pair, old_rows, new_rows))))

    def ratio(old, new) -> float:
        return old == new or difflib.SequenceMatcher(a=old, b=new, autojunk=False).ratio()

    in_order = list(zip(old_block, new_block))
    if len(old_block) != len(new_block) or not all(map(reports_a_value, in_order)):
        in_order = []

    def looks(row: dict) -> tuple[str, list[str], str]:
        """The label, the words and the whole text of a row."""
        words = [part for word, tok in zip(row["words"], row["toks"])
                 for part in ([tok] if word[6] else re.findall(r"\w+", tok))]
        return _row_label(row), words, "".join(row["toks"])

    seen = {id(row): looks(row) for row in (*old_block, *new_block)}
    if in_order and all(seen[id(old)][0] == seen[id(new)][0] for old, new in in_order):
        return in_order                   # what the sort below would give, much faster

    def likeness(pair: tuple[dict, dict]) -> tuple:
        old, new = pair
        (old_label, old_words, old_text), (new_label, new_words, new_text) = (
            seen[id(row)] for row in pair)
        return (ratio(old_label, new_label), any(old is o and new is n for o, n in in_order),
                new_label != "0" and ratio(old_words, new_words),
                abs(old["cy"] - new["cy"]) <= ROW_Y_TOL,
                len(old_text) == len(new_text), ratio(old_text, new_text))

    pairs: list[tuple[dict, dict]] = []
    for old, new in sorted(itertools.product(old_block, new_block), key=likeness, reverse=True):
        unused = all(old is not o and new is not n for o, n in pairs)
        if unused and reports_a_value((old, new)):
            pairs.append((old, new))
    return sorted(pairs, key=lambda pair: pair[0]["cy"])           # back in page order


def _rows_by_order(old_rows: list[dict], new_rows: list[dict]) -> tuple[int, list]:
    """Same as _rows_by_height, for a page that moved: pair the rows by their order.

    The rows are aligned like the lines of two text files, spaces ignored.
    Rows that differ are still paired one to one, so a change never spans two
    lines: a label printed once in each revision names the same line, wherever
    it is now; the others are paired inside their block (_replaced_pairs).

    Example:
        old ["Total : 1 200,00", "IBAN : FR76...", "Merci"], new the same 4 pt
        lower with "IBAN : FR03..." -> (2, [("IBAN : FR76...", "IBAN : FR03...")])
    """
    def text(row: dict) -> str:
        return "".join(row["toks"])

    opcodes = difflib.SequenceMatcher(a=[text(r) for r in old_rows],
                                      b=[text(r) for r in new_rows],
                                      autojunk=False).get_opcodes()
    stable = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "equal")
    differing: list[tuple[dict, dict]] = []
    if _same_layout(stable, old_rows):    # pairing every row of a rewritten page takes seconds
        changed = [(old_rows[i1:i2], new_rows[j1:j2])
                   for tag, i1, i2, j1, j2 in opcodes if tag != "equal"]
        old_lines = _rows_by_unique_label(old_rows, [row for old, _ in changed for row in old])
        new_lines = _rows_by_unique_label(new_rows, [row for _, new in changed for row in new])
        differing = [(row, new_lines[label]) for label, row in old_lines.items()
                     if label in new_lines]
        paired = {id(row) for pair in differing for row in pair}
        for old_block, new_block in changed:
            differing += _replaced_pairs([row for row in old_block if id(row) not in paired],
                                         [row for row in new_block if id(row) not in paired],
                                         old_rows, new_rows)
    return stable, sorted(differing, key=lambda pair: pair[0]["cy"])
