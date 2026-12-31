"""
What was replaced or removed between two versions of one row.
"""

import difflib
import re

from src.modules.overlay.revision_diff.row_values import _is_value_change, _words_bbox, _words_text
from src.modules.shared.span_conflict import is_placeholder, norm

# A bare number fragment ("1", "200", "1.250"). A long number is printed in
# groups ("123 456 789"), so when only one group changed we widen the reported
# change over its neighbours, to show the whole number.
_NUMBER_FRAGMENT_RE = re.compile(r"[\d.,\u202f\u00a0]+")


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
