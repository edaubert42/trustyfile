"""
Two versions of one page: what differs, and whether it is still the same document.

Used by other_version.py on the pages it finds in the file and no reader shows.
"""

import logging
import re
from bisect import bisect
from collections import Counter
from difflib import SequenceMatcher

import fitz

from src.modules.amount_words import NUMBER_WORDS
from src.modules.iban import IBAN_LENGTHS
from src.modules.span_conflict import is_placeholder

logger = logging.getLogger(__name__)

# Two texts are the same page from this share of common words. The versions
# measured share 0.92 or more; two different pages of one document, far less.
SAME_PAGE_MIN = 0.8
# shortcut: the words after these are not compared; raise if a real page is longer.
MAX_WORDS = 2000
# Work allowed for one file: the pairs of equal words, plus ten per word compared. A
# page that repeats one word 2 000 times has 4 million pairs, a real page some thousands.
MAX_WORK = 5_000_000

# What a forger changes and leaves the document the same one: an account, an amount.
# MuPDF reads the "€" of the standard fonts as "·", which also separates two things
# on one line ("Billet 88120 · Place 12"): it ends the line or the column here.
_CURRENCY = r"(?:[€$£]|(?:EUR|USD|GBP|CHF|euros?)\b|·(?:  |$))"
_NUMBER = r"(?:\d{1,3}(?:[ .,]\d{3}){1,4}|\d{1,12})"
_PAYMENT_RE = re.compile(
    r"\b\d{5} +\d{5} +[A-Z0-9]{11} +\d{2}\b"  # RIB
    r"|\b(?i:BIC|SWIFT)\b\W*(?:(?i:BIC|SWIFT|code)\b\W*)?[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b"
    # "12.05" alone can be a day: with a dot, an amount needs its currency or its thousands.
    rf"|(?<![\w.,/-]){_NUMBER}(?:[.,]\d{{2}})?(?= ?{_CURRENCY})"
    rf"|(?<![\w.,/-])(?:{_NUMBER},\d{{2}}|\d{{1,3}}(?:[ ,]\d{{3}}){{1,4}}\.\d{{2}})(?![\w/-]|[.,]\d)"
    rf"|(?<!\d )(?<![\w])(?:[€$£]|(?:EUR|USD|GBP|CHF)\b) ?{_NUMBER}(?:[.,]\d{{2}})?(?![\w/-]|[.,]\d)"
    rf"|\b(?>(?i:{NUMBER_WORDS})\b)(?= +(?:d')?(?:euros?|centimes?)\b)")
# The country gives the length: the pattern alone runs into the next word. Looked for
# from every word: a VAT number starts like an IBAN, and would hide the one after it.
_IBAN_RE = re.compile(r"\b(?=([A-Z]{2}\d{2}(?: *[A-Z0-9]){11,30}))")
# A model still to be filled in: "________", "{{client}}", "[NOM]".
_BLANK_RE = re.compile(r"[\W_]*|[^\w\[{<]*[\[{<].*[\]}>][^\w\]}>]*")


def _close(word: tuple, after: tuple) -> bool:
    """The two words are one space apart, not in two columns."""
    return 0 <= after[0] - word[2] < (after[3] - after[1]) / 2


def _cut_numbers(old: list[tuple], new: list[tuple], opcodes: list[tuple]) -> list[tuple]:
    """The same opcodes, a number whose first digits changed read as replaced in full.

    "1 200,00" is two words: with or without its "1" it is another value, not a
    text that was only removed or added. A quantity in the column before is far
    from the amount: not its first digits.

    Args:
        old, new: words as get_text("words") gives them.
        opcodes: from SequenceMatcher, on the text of these words.
    """
    def cut(words: list[tuple], start: int, end: int) -> bool:
        """The words start..end finish with the first digits of the word that follows."""
        return (start < end < len(words) and _close(words[end - 1], words[end])
                and bool(re.fullmatch(r"\d{1,3}", words[end - 1][4]))
                and bool(re.match(r"\d{3}(?!\d)", words[end][4])))

    found = []
    for kind, a, b, c, d in opcodes:
        if kind != "equal" and (cut(old, a, b) or cut(new, c, d)):
            # The word that follows is a common one: take it in on both sides.
            kind, b, d = "replace", b + 1, d + 1
        found.append((kind, a, b, c, d))
    return found


def _grouped(opcodes: list[tuple]) -> list[list[int]]:
    """The pieces that changed, those one common word apart read as one.

    An IBAN is several words, and two IBANs can share one of them. A piece where
    words were only removed says no other value: left out.

    Example:
        >>> _grouped([("replace", 0, 1, 0, 1), ("equal", 1, 2, 1, 2), ("replace", 2, 5, 2, 5)])
        [[0, 5, 0, 5]]
        >>> _grouped([("equal", 0, 4, 0, 4), ("delete", 4, 6, 4, 4)])
        []
    """
    found: list[list[int]] = []
    only_removed: list[bool] = []  # one per piece of `found`
    for kind, a, b, c, d in opcodes:
        if kind == "equal":
            continue
        if found and a - found[-1][1] <= 1:
            found[-1][1], found[-1][3] = b, d
            only_removed[-1] = only_removed[-1] and kind == "delete"
        else:
            found.append([a, b, c, d])
            only_removed.append(kind == "delete")
    return [piece for piece, removed in zip(found, only_removed) if not removed]


def _iban_spans(text: str) -> list[tuple[int, int]]:
    """Where the IBANs of a text start and end.

    Example:
        >>> _iban_spans("IBAN BE68 5390 0754 7034 DUPONT")
        [(5, 24)]
    """
    found = []
    for match in _IBAN_RE.finditer(text):
        places = [place for place in range(*match.span(1)) if text[place] != " "]
        length = IBAN_LENGTHS.get(match[1][:2], len(places) + 1)
        if length <= len(places):
            end = places[length - 1] + 1
            if not text[end:end + 1].isalnum():
                found.append((match.start(), end))
    return found


def _payment_words(words: list[tuple]) -> set[int]:
    """The places of the words that are part of an amount, an IBAN, a RIB or a BIC."""
    text, starts = "", []
    for before, word in zip([None, *words], words):
        if before:
            text += " " if _close(before, word) else "  "
        starts.append(len(text))
        text += word[4]
    spans = [match.span() for match in _PAYMENT_RE.finditer(text)] + _iban_spans(text)
    return {place for start, end in spans
            for place in range(bisect(starts, start) - 1, bisect(starts, end - 1))}


def page_changes(old: list[tuple], shown: list[list[tuple]], budget: list[int]) -> tuple[float, list[dict], bool]:
    """How close `old` is to the closest shown page, and what differs there.

    Args:
        old, shown: words as get_text("words") gives them, `shown` per page.
        budget: [the work left for this file], lowered here.

    Returns:
        (share of common words, [{"page", "bbox", "old", "new"}, ...], more than
        amounts and accounts changed: a name, a date or a number makes it another
        document, of someone else or of a series), or (0, [], False) when no shown
        page is the same one.
    """
    best, found, other = 0.0, [], False
    old = old[:MAX_WORDS]
    before = [w[4] for w in old]
    if any(before == [w[4] for w in words[:MAX_WORDS]] for words in shown):
        return 1.0, [], False  # a copy, whatever is left of the budget
    counts = Counter(before)
    for number, words in enumerate(shown):
        words = words[:MAX_WORDS]
        now = [w[4] for w in words]
        match = SequenceMatcher(None, before, now, autojunk=False)
        if match.quick_ratio() < SAME_PAGE_MIN:
            continue
        budget[0] -= (sum(counts[word] * times for word, times in Counter(now).items())
                      + 10 * (len(before) + len(now)))
        if budget[0] < 0:
            logger.info("Too many repeated words: comparison stopped")
            break
        if match.ratio() < max(SAME_PAGE_MIN, best):
            continue
        best, found, other = match.ratio(), [], False
        opcodes = _cut_numbers(old, words, match.get_opcodes())
        paid, pays = _payment_words(old), _payment_words(words)
        for a, b, c, d in _grouped(opcodes):
            was, text = " ".join(before[a:b]), " ".join(now[c:d])
            # Text only added (a page number), a blank to fill in, letters whose
            # font is gone, or the same letters cut into other words.
            if (is_placeholder(was) or _BLANK_RE.fullmatch(was) or not was.isprintable()
                    or was.replace(" ", "") == text.replace(" ", "")):
                continue
            other = other or any(
                kind != "equal" and a <= i <= j <= b
                and not (paid.issuperset(range(i, j)) and pays.issuperset(range(k, m)))
                for kind, i, j, k, m in opcodes)
            box = fitz.Rect()
            for word in words[c:d] or words[max(0, c - 1):c + 1]:
                box |= fitz.Rect(word[:4])
            found.append({"page": number, "bbox": tuple(box), "old": was, "new": text})
    return best, found, other
