"""
Comparison of two saved revisions of a PDF: which values were replaced.

Signal 4 of the overlay module, which calls it (this module must not import
overlay back). The other signals are in overlay.py.
"""
import difflib
import itertools
import logging
import re
from bisect import bisect_left, bisect_right
from collections import Counter

import fitz

from src.models import Flag
from src.modules.content import _fold_accents
from src.modules.iban import iban_spans
from src.modules.payment_qr import MONTH
from src.modules.span_conflict import (
    boxes_disjoint, is_interactive_editor, is_placeholder, money_value, norm,
)
from src.modules.pdf_objects import find_eof_positions

logger = logging.getLogger(__name__)


# =============================================================================
# SIGNAL 4 (Task 5) — INCREMENTAL-REVISION ROLLBACK + VALUE DIFF
# =============================================================================
# Signals 1-3 only ever see the FINAL document. If a forger DELETES the
# original value outright (e.g. via a real redaction that strips the
# underlying text) instead of merely painting a box over it, there is no
# ghost text left underneath and no covering box to find — Signals 1-3 are
# structurally blind to this variant. PDF incremental saves make a rollback
# possible: each "%%EOF" marker delimits a complete, independently-openable
# prior version of the file (raw_bytes[:eof] IS that version), so we can
# reopen the version that existed BEFORE the edit and diff its extracted
# words, position-by-position, against the version AFTER.
#
# HARD vs SOFT mirrors Task 4's C2 gate exactly (see `_corroboration` in overlay.py):
# only an interactive-editor Producer/Creator on the revision that made the
# change may escalate to a `_CONFIRMED` HARD code. The same document resaved
# by the SAME non-editor tool (e.g. a report engine correcting a value across
# sessions) must stay SOFT — never a fraud accusation for honest, ambiguous
# multi-session edits.
ROW_Y_TOL = 3.0  # pt; how far apart two words' vertical centres may be and still share a row

# Reflow guard (page level). A targeted edit leaves almost every row of the
# page byte-for-byte identical; a regenerated / re-laid-out revision changes
# most of them. We only trust a row diff when the page around it is stable.
#   - MIN_STABLE_ROWS: too few rows => nothing to compare the change against.
#   - MIN_STABLE_FRACTION: measured on the corpus, a name change leaves 12/14
#     rows stable (86 %), the real invoice_FRW 32/38 (84 %). 75 % keeps both
#     while rejecting a page where a quarter of the rows moved.
MIN_STABLE_ROWS = 3
MIN_STABLE_FRACTION = 0.75

# A bare number fragment ("1", "200", "1.250"). A long number is printed in
# groups ("123 456 789"), so when only one group changed we widen the reported
# change over its neighbours, to show the whole number.
_NUMBER_FRAGMENT_RE = re.compile(r"[\d.,\u202f\u00a0]+")

# A full date ("14/03/1992", "14/03/ 1998", "2026-10-14", "14 mars 2026") or an
# amount, with cents or in euros ("1 200,00", "-1,200.00", "1'200.00", "850 EUR").
# Not a piece of a longer number: a phone number "01.23.45.67.89" holds neither.
_DATE_OR_AMOUNT_RE = re.compile(
    r"(?<![\d.,/-])(?P<date>\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}|\d{4}-\d{2}-\d{2}"
    rf"|\d{{1,2}}(?:er|st|nd|rd|th)?\s(?:of\s)?{MONTH},?\s(?:19|20)\d\d"
    rf"|\b{MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?,?\s(?:19|20)\d\d)(?![.,/-]?\d)"
    r"|(?<![\d.,])(?P<amount>[-−]?(?:\d{1,3}(?:[\s.,'’]\d{3}){1,4}|\d+)"
    r"(?:[.,]\d{2}(?![.,]?\d)|(?=\s?(?:€|EUR\b|euros?\b))))", re.I)

# Currency words are allowed inside a "value" change ("200,00 EUR").
CURRENCY_WORDS = frozenset({"eur", "euro", "euros", "usd", "gbp", "chf"})

# Value-bearing categories worth flagging when they change across a revision
# boundary: dates, IBAN, SIREN/SIRET/VAT-shaped digit runs, and (falling
# through to the last, most permissive alternative) any bare run containing a
# digit — which is what money amounts collapse to once currency symbols and
# separators are stripped by norm(). A pure-prose change (e.g. a company name
# typo fix) has no digit at all and never reaches this alternative.
_VALUE_BEARING_RE = re.compile(
    r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}"        # date: dd/mm/yyyy, dd-mm-yy, ...
    r"|\d{4}-\d{2}-\d{2}"                         # ISO date: yyyy-mm-dd
    r"|[A-Za-z]{2}\d{2}[A-Za-z0-9]{10,30}"          # IBAN-shaped
    r"|\d{9}(?:\d{5})?"                            # SIREN (9 digits) / SIRET (14 digits)
    r"|\d[\d\s\u202f\u00a0.,]*"                 # money / bare number run (most permissive)
)


def _is_value_bearing(text: str) -> bool:
    """True if `text` looks like a value worth flagging when it changes across
    a revision boundary, rather than incidental prose.

    Examples:
        >>> _is_value_bearing("1")            # bare digit — still value-bearing
        True
        >>> _is_value_bearing("9 200,00")     # money
        True
        >>> _is_value_bearing("ACME")         # prose, no digit
        False
    """
    return bool(text) and bool(_VALUE_BEARING_RE.search(text))


def value_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, kind) of each IBAN, full date and amount, in order.

    Example:
        >>> value_spans("Total:1 200,00 EUR le 14/10/2026")
        [(6, 14, '<amount>'), (22, 32, '<date>')]
    """
    spans = [(start, end, "<iban>") for start, end in iban_spans(text)]
    for start, end, _ in spans:
        text = text[:start] + "x" * (end - start) + text[end:]    # its digits are no amount
    spans += [(*m.span(), f"<{m.lastgroup}>") for m in _DATE_OR_AMOUNT_RE.finditer(text)]
    return sorted(spans)


def _is_value_change(old_text: str, new_text: str) -> bool:
    """True when BOTH sides of a change are values (amount, date, id), not prose.

    Both sides must carry a digit, and neither may contain a real word (3+
    letters) outside an IBAN or a date, currency words excepted. That keeps an
    address rewrite ("11 allée des Peupliers" -> "27 boulevard du Port Royal")
    on the TEXT path: it contains digits, but it is not "a value that changed".

    Examples:
        >>> _is_value_change("1 200,00", "4 200,00")
        True
        >>> _is_value_change("14/03/1992", "14/03/ 1998")
        True
        >>> _is_value_change("FR76 3000 6000 0112 3456 7890 189", "GB29 NWBK 6016 1331 9268 19")
        True
        >>> _is_value_change("35000 Rennes", "44000 Nantes")   # town names are words
        False
        >>> _is_value_change("Alice", "Bernard")              # no digit at all
        False
    """
    if "".join(old_text.split()) == "".join(new_text.split()):
        return False                    # "Lot 4 : 8 411" -> "Lot 4: 8 411"
    for text in (old_text, new_text):
        if not _is_value_bearing(text):
            return False
        for start, end, _ in reversed(value_spans(text)):
            text = text[:start] + " " + text[end:]
        for word in re.findall(r"[^\W\d_]{3,}", text):     # runs of 3+ letters
            if word.casefold() not in CURRENCY_WORDS:
                return False
    return True


def visual_rows(words: list[tuple]) -> list[dict]:
    """Group a page's words into visual rows by vertical position.

    Why not PyMuPDF's own (block_no, line_no)? Because retyped text is a NEW
    text object: PyMuPDF puts it in a new block, so "Total TTC : 4 200,00 EUR"
    is split into an old block ("Total TTC :") and a new one ("4 200,00 EUR")
    even though a reader sees one line. Grouping by y keeps it one row in both
    revisions, which is what makes the two revisions comparable.

    Args:
        words: `page.get_text("words")` tuples (x0, y0, x1, y1, text, ...).

    Returns:
        Rows top to bottom, each `{"cy": float, "words": [...], "toks": [...]}`;
        words sorted left to right, `toks` their norm()-ed texts. Rows whose
        words all normalise to "" (stray punctuation) are dropped.

    Example:
        Words "Total"(y=290) "TTC"(y=290) "4"(y=289.5) "IBAN"(y=320) give two
        rows: ["total", "ttc", "4"] and ["iban"].
    """
    rows: list[dict] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0])):
        cy = (w[1] + w[3]) / 2.0
        if rows and abs(cy - rows[-1]["cy"]) <= ROW_Y_TOL:
            rows[-1]["words"].append(w)       # same row (anchored on its first word)
        else:
            rows.append({"cy": cy, "words": [w]})
    for row in rows:
        row["words"].sort(key=lambda w: w[0])
        row["toks"] = [norm(w[4]) for w in row["words"]]
    return [r for r in rows if any(r["toks"])]


def _split_values(row: dict) -> dict:
    """The row with each IBAN, date and amount (value_spans) as one word of its own.

    So a value is compared with a value: neither the label or the BIC printed
    against it nor the word that changed next to it can hide or fake a change.

    Returns:
        The row, plus "printed": the text and the left edge, to the point, of
        its words as they were. Each word is now (x0, y0, x1, y1, text with the
        space after it, "printed" of the words it comes from, kind of value or
        None).

    Example:
        words "IBAN:FR76" "3000" ... "189" -> toks ["iban:", "fr763000...189"],
        the second one of kind "<iban>"
    """
    text = " ".join(w[4] for w in row["words"])
    starts = [0, *itertools.accumulate(len(w[4]) + 1 for w in row["words"][:-1])]
    pieces, done = [], 0
    for start, end, kind in [*value_spans(text), (len(text), len(text), None)]:
        pieces += [(done + m.start(), done + m.end(), None)
                   for m in re.finditer(r"[^ ]+ ?", text[done:start])]
        done = end + text.startswith(" ", end)
        if kind:
            pieces.append((start, done, kind))

    places = [(norm(w[4]), round(w[0])) for w in row["words"]]
    words = []
    for start, end, kind in pieces:
        source = slice(bisect_right(starts, start) - 1, bisect_left(starts, end))
        words.append((*_words_bbox(row["words"][source], []), text[start:end],
                      set(places[source]), kind))
    return {"cy": row["cy"], "words": words, "toks": [norm(w[4]) for w in words],
            "printed": set(places)}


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


def _redone_rows(stable: int, old_rows: list[dict], differing: list[tuple[dict, dict]]) -> int:
    """How many rows kept their words and only changed their figures, 0 for an honest update.

    A forger who redoes every sum of a table changes half of the rows of the page.
    So does an issuer who saves the next month over the last one, or somebody who
    fills a form in several times. There, another date changes too, or a row gets
    a figure in place of nothing or of 0,00; when nearly every row changes, it is a new page.

    Example:
        "Salaires 27 480", "Impôt 1 472" -> "Salaires 47 480", "Impôt 5 872"  -> 2
        the same two rows, and "Mai 2026" -> "Juin 2026" or "le 02/05/2026" -> "le 02/06/2026"  -> 0
    """
    if stable < len(old_rows) / 4:
        return 0
    for old, new in differing:
        texts = [_spaced_text(row) for row in (old, new)]
        before, after = (sum(any(digit in "123456789" for digit in number)
                             for number in _NUMBER.findall(text)) for text in texts)
        dates = {tuple(found.casefold() for found in _DATED.findall(text)) for text in texts}
        if before < after or len(dates) > 1:
            return 0
    return sum(_has_label(old) and _row_label(old) == _row_label(new) for old, new in differing)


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

# What says when a paper was made: "14/10/2026", "2026", "3 mai", "Sept. 17", "march"
_DATED = re.compile(
    r"\b\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?\b(?![.,]?\d)|\b(?:19|20)\d\d\b|"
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


def _changed_segments(old_row: dict, new_row: dict) -> list[tuple[list, list]]:
    """Which words of a row were REPLACED or DELETED between two revisions.

    `difflib.SequenceMatcher` aligns the two token lists like `diff` aligns two
    files, and returns opcodes: "equal", "replace", "delete", "insert". We
    keep only "replace" and "delete": an "insert" means the old text is still
    all there, with something added — a stacked correction whose original is
    still recoverable, which Signal 3 (paint order) owns, not this signal.

    Returns:
        A list of (old_words, new_words) pairs — the slices that differ,
        widened over adjacent number fragments (see _NUMBER_FRAGMENT_RE).
        A value (_split_values) that is gone is paired with the new value of
        its kind at the same place, apart from the text around it.

    Example:
        old ["siret", "123", "456", "789"], new ["siret", "987", "456", "789"]
        -> one segment: (["123", "456", "789"], ["987", "456", "789"])
    """
    old_kinds, new_kinds = ([w[6] for w in row["words"]] for row in (old_row, new_row))

    def aligned_on(row: dict, kinds: list, other: dict, other_kinds: list) -> list[str]:
        """The words, with its kind in place of each value to compare by its place.

        All of them when both rows have as many ("du 01/01/2025 au 31/12/2025"),
        else those the other row does not have.
        """
        as_many = {kind for kind in set(kinds) if kinds.count(kind) == other_kinds.count(kind)}
        other_toks = set(other["toks"])
        return [kind if kind and (kind in as_many or tok not in other_toks) else tok
                for tok, kind in zip(row["toks"], kinds)]

    a = aligned_on(old_row, old_kinds, new_row, new_kinds)
    b = aligned_on(new_row, new_kinds, old_row, old_kinds)
    fragments = [not kind and _NUMBER_FRAGMENT_RE.fullmatch(tok)
                 for tok, kind in zip(old_row["toks"], old_kinds)]
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    segments = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            segments += [(old_row["words"][i:i + 1], new_row["words"][j:j + 1])
                         for i, j in zip(range(i1, i2), range(j1, j2))
                         if old_row["toks"][i] != new_row["toks"][j]]
        if tag not in ("replace", "delete"):
            continue
        # Widen left, then right, while the neighbour is the SAME number
        # fragment on both sides ("123" | "456" stays together as a number).
        while i1 > 0 and j1 > 0 and a[i1 - 1] == b[j1 - 1] and fragments[i1 - 1]:
            i1, j1 = i1 - 1, j1 - 1
        while i2 < len(a) and j2 < len(b) and a[i2] == b[j2] and fragments[i2]:
            i2, j2 = i2 + 1, j2 + 1
        segments.append((old_row["words"][i1:i2], new_row["words"][j1:j2]))
    return segments


def _count_runs(toks: list[str], rows: list[dict]) -> int:
    """How many times the token run `toks` appears, consecutively, in `rows`."""
    n = len(toks)
    count = 0
    for row in rows:
        r = row["toks"]
        for start in range(len(r) - n + 1):
            if r[start:start + n] == toks:
                count += 1
    return count


def _survives_elsewhere(old_words: list[tuple], old_rows: list[dict],
                        new_rows: list[dict]) -> bool:
    """True if every copy of the old text is still somewhere in the NEW revision.

    This is the "moved, not changed" guard. Inserting one line (e.g. a company
    name under the client's name) pushes every following line down; at a fixed
    height, the phone number now sits where the town used to be. Row-by-row
    that looks like "town -> phone", but the town did not disappear — it is one
    row lower. Only text that lost a copy was really removed.

    We COUNT copies instead of asking "does it exist anywhere?": invoices
    repeat the total ("Total TTC" and "Net à payer"). A forger who edits only
    one of them leaves the other — the old text exists 2 times before and 1
    time after, so a copy was removed and the change is real.

    Examples:
        "0639980042": 1 copy before, 1 copy after (one row lower) -> True
        "1 200,00":   2 copies before, 1 copy after               -> False
    """
    toks = [t for t in (norm(w[4]) for w in old_words) if t]
    if not toks:
        return True                         # nothing meaningful was removed
    return _count_runs(toks, new_rows) >= _count_runs(toks, old_rows)


def _written_over(word: tuple, new_row: dict) -> bool:
    """True if a word of _split_values is still printed at its place, text added in it.

    A "PAYE" stamp over "1 200,00" gives the words "1", "PAYE", "200,00": the
    amount is no longer read as one, but nothing was replaced. Text over text is
    Signal 3's. A digit added in front ("200,00" -> "9 200,00") is a new value.
    """
    def in_place(printed: set[tuple[str, int]]) -> bool:
        return all(any((text, x + shift) in printed for shift in (-1, 0, 1)) for text, x in word[5])

    return in_place(new_row["printed"]) and not any(
        in_place(printed) for *_, printed, kind in new_row["words"] if kind)


def _row_changes(old_row: dict, new_row: dict, old_rows: list[dict],
                 new_rows: list[dict]) -> list[tuple[str, str, tuple, bool]]:
    """(old text, new text, bbox, value) of each text of a row that was replaced or removed.

    The last item tells if the old text holds an IBAN, a date or an amount.
    Left out: placeholders ("0,00", "XXX": a template filled in, not tampering),
    text that only moved to another row (_survives_elsewhere) or that is still
    there under a stamp (_written_over).
    """
    changes = []
    for old_ws, new_ws in _changed_segments(old_row, new_row):
        old_text = _words_text(old_ws)
        if is_placeholder(old_text) or _survives_elsewhere(old_ws, old_rows, new_rows):
            continue
        if all(_written_over(word, new_row) for word in old_ws):
            continue
        changes.append((old_text, _words_text(new_ws), _words_bbox(new_ws, old_ws),
                        any(kind for *_, kind in old_ws)))
    return changes


def _values_of_moved_row(changes: list[tuple]) -> list[tuple]:
    """The changes of one row (_row_changes) that replace a value, on a page that moved.

    A bare number next to a word that changed too is part of a reworded text:
    "12 rue de la Paix" -> "14 rue de la Gare". An IBAN, a date or an amount
    never is.
    """
    values = [change for change in changes if _is_value_change(*change[:2])]
    if len(values) == len(changes):
        return values
    return [change for change in values if change[3]]


def _words_text(words: list[tuple]) -> str:
    """Join the words of _split_values back into display text: ["1 ", "200"] -> "1 200"."""
    return "".join(w[4] for w in words).strip()


def _words_bbox(words: list[tuple], fallback: list[tuple]) -> tuple:
    """Union bbox of `words` (or of `fallback` when the change was a pure deletion)."""
    ws = words or fallback
    return (min(w[0] for w in ws), min(w[1] for w in ws),
            max(w[2] for w in ws), max(w[3] for w in ws))


def _revision_value_flag(old_text: str, new_text: str, page_num: int, confirmed: bool,
                         nw: tuple) -> Flag:
    """Build the Signal-4 flag, with a money delta when both sides parse as amounts.

    `confirmed` picks the code exactly like `_cover_and_retype_flag`: the HARD
    `OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED` iff the revision that changed
    the value was saved by an interactive editor (C2), else the SOFT
    `OVERLAY_REVISION_VALUE_CHANGED`.

    `nw` starts with the bbox (x0, y0, x1, y1) of where the changed value now
    sits, for preview highlighting: a bare 4-tuple (what `_diff_revision_page`
    passes) or a full `get_text("words")` tuple — only `nw[:4]` is read.
    """
    old_v, new_v = money_value(old_text), money_value(new_text)
    # money_value() reads the DAY of a date as an amount ("14/03/1992" -> 19.0),
    # which turned a birth-year change into "a change of +0.00". A date has no
    # money delta, so we skip it there. Nor has an account number.
    if any(kind != "<amount>" for text in (old_text, new_text) for *_, kind in value_spans(text)):
        old_v = new_v = None
    details = {"page": page_num, "old_value": old_text.strip(), "new_value": new_text.strip(),
              "bbox": tuple(nw[:4])}
    if old_v is not None and new_v is not None:
        delta = new_v - old_v
        details["delta"] = delta
        change_clause = f" (a change of {delta:+,.2f})"
    else:
        change_clause = ""

    base_msg = (f"A value differs between two saved revisions of this PDF on "
                f"page {page_num + 1}: \"{old_text.strip()}\" in the earlier "
                f"revision became \"{new_text.strip()}\" in the later "
                f"one{change_clause}. The earlier value was only recoverable "
                f"by rolling back to a prior incremental revision.")

    if confirmed:
        code = "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED"
        msg = (base_msg + " The revision that changed it was saved by an "
               "interactive editing tool, corroborating that this was a "
               "manual edit rather than template generation.")
    else:
        code = "OVERLAY_REVISION_VALUE_CHANGED"
        msg = base_msg

    return Flag(severity="critical", code=code, message=msg, details=details)


def _revision_text_flag(changes: list[dict], page_num: int) -> Flag:
    """One SOFT flag for all non-value text rewritten on a page between revisions.

    Names and addresses are not numbers, but changing the client's name on an
    invoice is exactly the edit a forger makes (real case: invoice_FRW, the
    payer's name and address replaced). We emit ONE flag per page, however
    many rows changed: three rewritten address lines are one edit, not three
    pieces of evidence (the evidence ledger would otherwise stack them).

    Always SOFT and "high", never `_CONFIRMED`: the module escalates to HARD
    only for value changes with an interactive-editor corroborator; a text
    rewrite stays a REVIEW-level finding.

    Args:
        changes: [{"old": str, "new": str, "bbox": tuple}, ...] in page order.
        page_num: 0-based page index.
    """
    shown = "; ".join(f"\"{c['old']}\" -> \"{c['new'] or '(removed)'}\""
                      for c in changes[:3])
    more = f" (and {len(changes) - 3} more)" if len(changes) > 3 else ""
    msg = (f"Text differs between two saved revisions of this PDF on page "
           f"{page_num + 1}: {shown}{more}. The earlier text was only "
           f"recoverable by rolling back to a prior incremental revision.")
    # "instances" is the multi-region shape src/preview.py understands: one
    # highlighted box per rewritten row, not only the first.
    details = {
        "page": page_num,
        "old_value": changes[0]["old"],
        "new_value": changes[0]["new"],
        "instances": [{"page": page_num, "bbox": c["bbox"], "old": c["old"], "new": c["new"]}
                      for c in changes],
    }
    return Flag(severity="high", code="OVERLAY_REVISION_TEXT_CHANGED",
                message=msg, details=details)


# What the page says is left to pay, alone on its row and without accents: "Facture
# acquittee", "Deja regle", "Paid on 12/03/2026", "Statut : payee", "Solde : 0,00 EUR". Not "Paid
# holidays are included" nor "amounts paid are kept".
_STATUS_ROW = re.compile(
    r"\W*(?:(?:mention|statut|status|etat|note|nota) ?: ?)?"
    r"(?:(?:cette |this )?(?:facture|invoice|bill|quittance|loyer) )?"
    r"(?:(?:est|a ete|is|has been|deja|already|integralement|entierement|fully) )*"
    r"(?:(?P<word>acquittee?|reglee?|payee?|soldee?|annulee?|annulation|paid|settled|void|cancell?ed"
    r"|paiement recu|paiement effectue|payment received)(?: (?:in full|(?:le|on|par|by|en) .*))?"
    r"|(?P<due>solde|reste a payer|net a payer|balance|amount due)(?: (?:restant|du|due|a payer))*"
    r"[ :]*(?:eur|[€$£])? ?0(?:[.,]0+)? ?(?:eur|[€$£])?)\W*")


def _status(row: dict) -> str | None:
    """The word that says "paid" or "cancelled" on a row, or None.

    Example: "FACTURE ACQUITTÉE" -> "acquittee"; "Merci de votre confiance" -> None
    """
    found = _STATUS_ROW.fullmatch(_plain_row(row))
    return found and (found["word"] or found["due"])


def _plain_row(row: dict) -> str:
    """The text of a row in lower case, without accents, one space between words."""
    return " ".join(_fold_accents(" ".join(word[4] for word in row["words"])).lower().split())


def _removed_status(old_rows: list[dict], new_rows: list[dict]) -> list[dict]:
    """The rows saying "paid" or "cancelled" that a revision took off the page.

    Nothing was put in their place, so no pair of rows shows it. The other rows
    must still be there (the page was not written again), and the word must be
    on the page less often than before: "Paid" that became "Paid on 12/03/2026",
    or that moved to another row, was not removed.

    Example:
        "FACTURE ACQUITTEE" gone, 14 other rows unchanged -> its row
    """
    left = Counter(_plain_row(row) for row in new_rows)
    gone = []
    for row in old_rows:
        if left[_plain_row(row)]:
            left[_plain_row(row)] -= 1
        else:
            gone.append(row)
    removed = [row for row in gone if _status(row)]
    if len(old_rows) - len(gone) < MIN_STABLE_ROWS or len(gone) - len(removed) > 2:
        return []
    before, after = (" ".join(map(_plain_row, rows)) for rows in (old_rows, new_rows))
    return [row for row in removed if after.count(_status(row)) < before.count(_status(row))]


def _diff_revision_page(old_page, new_page, page_num: int, confirmed: bool,
                        same_pages: bool = True) -> list[Flag]:
    """Diff one page between two revisions, row by row, and emit Signal-4 flags.

    Steps:
      1. Group both revisions' words into visual rows (visual_rows), each IBAN,
         date and amount as one word of its own (_split_values).
      2. Pair the rows by their order (_rows_by_order), for a revision that also
         moved the page or its last lines. Identical token lists -> a STABLE row.
      3. Reflow guard: if fewer than MIN_STABLE_ROWS / MIN_STABLE_FRACTION of
         the old rows are stable, the page was re-laid-out, not edited —
         report nothing rather than guess.
      4. In each non-stable row, find the replaced/deleted words, without those
         that merely moved or were placeholders (_row_changes).
      5. Value changes (amount, date) -> one critical flag each
         (_revision_value_flag, HARD with C2). Everything else -> one SOFT
         OVERLAY_REVISION_TEXT_CHANGED for the page.
         In rows paired by their order, only the values count: an issuer that
         lays its page out again may also reword a label.
      6. Do 3-5 again with each row and the one at the same height
         (_rows_by_height), without the changes already reported, nor those whose
         new text comes from another old row where a value was replaced.

      7. A row saying "paid" that is gone is reported as well (_removed_status),
         unless the two revisions do not have the same pages (`same_pages`).

    Example (corpus `redact_retype_incr`): 14 rows, 13 stable, row
    "Total TTC : 1 200,00 EUR" -> "Total TTC : 4 200,00 EUR" yields
    OVERLAY_REVISION_VALUE_CHANGED "1 200,00" -> "4 200,00" (delta +3,000.00).
    """
    old_rows = [_split_values(r) for r in visual_rows(old_page.get_text("words"))]
    new_rows = [_split_values(r) for r in visual_rows(new_page.get_text("words"))]

    flags: list[Flag] = []
    text_changes: list[dict] = []
    reported: set[tuple[float, str]] = set()        # (height of the old row, old value)
    changed: set[float] = set()                     # height of each old row with a change
    used: list[tuple[float, float, tuple]] = []     # (old row, new row, box of a text it explains)
    for pair_rows in (_rows_by_order, _rows_by_height):
        stable, differing = pair_rows(old_rows, new_rows)
        redone = _redone_rows(stable, old_rows, differing) if pair_rows is _rows_by_height else 0
        if not _same_layout(stable, old_rows, redone):
            continue                      # reflowed page: a row diff would be noise
        for old_row, new_row in differing:
            changes = _row_changes(old_row, new_row, old_rows, new_rows)
            if pair_rows is _rows_by_order:
                changes = _values_of_moved_row(changes)
            changes = [c for c in changes if (old_row["cy"], c[0]) not in reported
                       and all(old_cy == old_row["cy"] or new_cy != new_row["cy"]
                               or boxes_disjoint(c[2], box) for old_cy, new_cy, box in used)]
            moved_in = _moved_in(old_row, new_row, old_rows, new_rows)
            changed.update(old_row["cy"] for _ in changes)
            for old_text, new_text, bbox, _ in changes:
                if _is_value_change(old_text, new_text) and not moved_in:
                    reported.add((old_row["cy"], old_text))
                    kept = (word[:4] for word, tok in zip(new_row["words"], new_row["toks"])
                            if tok in old_row["toks"])
                    used += [(old_row["cy"], new_row["cy"], box) for box in (bbox, *kept)]
                    flags.append(_revision_value_flag(
                        old_text, new_text, page_num, confirmed, bbox))
                else:
                    text_changes.append({"old": old_text, "new": new_text, "bbox": bbox})
    if same_pages:
        for old_row in _removed_status(old_rows, new_rows):
            if old_row["cy"] in changed:          # "PAID" -> "UNPAID", already said
                continue
            x0, y0, x1, y1 = zip(*(word[:4] for word in old_row["words"]))
            text = " ".join(" ".join(word[4] for word in old_row["words"]).split())
            text_changes.append({"old": text, "new": "", "bbox": (min(x0), min(y0), max(x1), max(y1))})
    if text_changes:
        flags.append(_revision_text_flag(text_changes, page_num))
    return flags


def _signal_revision_value_changed(pdf_data, raw_bytes: bytes | None) -> list[Flag]:
    """Signal 4 — roll back through incremental PDF revisions and diff values.

    Skips entirely (returns no flags) when the file has at most one %%EOF —
    no incremental revisions exist to roll back to, so full-save forgeries
    are left to Signals 1-3 (this is a bonus path, not a replacement).

    For each consecutive revision pair, both truncations are opened
    independently; a truncation that fails to open is skipped (self-
    correcting against a stray "%%EOF" that appears inside a content stream
    rather than at a real version boundary, per `find_eof_positions`'s
    documented behaviour).

    Never raises: any failure at any step yields no flag for that revision
    pair rather than an exception (CLAUDE.md "never crash on malformed PDFs").
    """
    flags: list[Flag] = []
    if raw_bytes is None:
        return flags

    try:
        positions = find_eof_positions(raw_bytes)
    except Exception as exc:
        logger.warning("overlay: revision-diff EOF scan failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return flags

    if len(positions) <= 1:
        return flags  # no incremental revisions -> nothing to roll back to

    for old_eof, new_eof in zip(positions, positions[1:]):
        old_doc = None
        new_doc = None
        try:
            try:
                old_doc = fitz.open(stream=raw_bytes[:old_eof], filetype="pdf")
            except Exception:
                continue  # not a real prior-version boundary — skip this pair
            try:
                new_doc = fitz.open(stream=raw_bytes[:new_eof], filetype="pdf")
            except Exception:
                continue

            old_meta, new_meta = old_doc.metadata or {}, new_doc.metadata or {}
            old_producer = f"{old_meta.get('producer') or ''} {old_meta.get('creator') or ''}".casefold()
            new_producer = f"{new_meta.get('producer') or ''} {new_meta.get('creator') or ''}".casefold()
            # C2 ONLY, exactly like `_analyze_page`'s escalation: a same-producer
            # (or non-editor) resave must never be reported as HARD.
            confirmed = (new_producer != old_producer) and is_interactive_editor(new_producer)

            for page_num in range(min(old_doc.page_count, new_doc.page_count)):
                try:
                    flags.extend(_diff_revision_page(
                        old_doc[page_num], new_doc[page_num], page_num, confirmed,
                        same_pages=old_doc.page_count == new_doc.page_count))
                except Exception as exc:
                    logger.warning("overlay: revision-diff page %d failed: %s", page_num, exc)
        except Exception as exc:
            logger.warning("overlay: revision-diff comparison failed for %s: %s",
                           getattr(pdf_data, "file_path", "?"), exc)
        finally:
            if old_doc is not None:
                try:
                    old_doc.close()
                except Exception:
                    pass
            if new_doc is not None:
                try:
                    new_doc.close()
                except Exception:
                    pass

    return flags
