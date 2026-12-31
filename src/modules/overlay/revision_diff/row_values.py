"""
The values of a row (IBAN, date, amount), each as one word, and what counts as another value.
"""

import itertools
import re
from bisect import bisect_left, bisect_right

from src.modules.shared.span_conflict import norm
from src.modules.shared.values import CURRENCY_WORDS, value_spans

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


def _words_text(words: list[tuple]) -> str:
    """Join the words of _split_values back into display text: ["1 ", "200"] -> "1 200"."""
    return "".join(w[4] for w in words).strip()


def _words_bbox(words: list[tuple], fallback: list[tuple]) -> tuple:
    """Union bbox of `words` (or of `fallback` when the change was a pure deletion)."""
    ws = words or fallback
    return (min(w[0] for w in ws), min(w[1] for w in ws),
            max(w[2] for w in ws), max(w[3] for w in ws))
