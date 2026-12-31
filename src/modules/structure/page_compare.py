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

from src.modules.content.amount_words import NUMBER_WORDS
from src.modules.content import is_valid_rib
from src.modules.shared.iban import IBAN_LENGTHS, validate_iban_checksum
from src.modules.shared.span_conflict import is_placeholder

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
# Read strictly: a ticket number, a day or a name taken for one would turn the page
# of someone else into a proof. In the text they are read in, a tab is a column
# further on the line and a line feed another line.
# In "88120 EUR 30.00" the currency names neither number for sure: not followed by a figure.
_CURRENCY = r"(?:[€$£]|(?:EUR|USD|GBP|CHF|(?i:euros?))\b)(?! ?\d)"
_NUMBER = r"(?:\d{1,3}(?:[ .,]\d{3}){1,4}|\d{1,12})"
_START = r"(?<![\w.,/])(?<![\w.,/]-)"  # "-150,00" is an amount, "2026-150" is not
_END = r"(?![\w/-]|[.,]\d)"
# With no currency, the word right after is a unit ("3,00 kg", "151,67 H", "20,00 %"),
# except these.
_NO_UNIT = r"(?! ?(?:[%‰°]|(?!(?i:H\.?T|TTC|EUR|USD|GBP|CHF|euros?)\b)[^\W\d_]))"
_PAYMENT_RE = re.compile(
    # BIC, right after its label. Its letters 5 and 6 are a country: "BERTRAND" is a name.
    r"\b(?i:BIC|SWIFT)\b[^\w\n\t]*(?:(?i:BIC|SWIFT|code)\b[^\w\n\t]*)?"
    rf"[A-Z]{{4}}(?:{'|'.join(IBAN_LENGTHS)})[A-Z0-9]{{2}}(?:[A-Z0-9]{{3}})?\b"
    # A number is an amount with its currency, with cents after a comma (the columns of
    # a payslip or a statement name no currency), or with thousands and cents ("1,200.00").
    # "12.05" alone can be a day.
    rf"|{_START}{_NUMBER}(?:[.,]\d{{2}})?(?= ?{_CURRENCY})"
    rf"|{_START}(?:{_NUMBER},\d{{2}}|\d{{1,3}}(?:[ ,]\d{{3}}){{1,4}}\.\d{{2}}){_END}{_NO_UNIT}"
    rf"|(?<!\d )(?<!\w)(?:[€$£]|(?:EUR|USD|GBP|CHF)\b) ?{_NUMBER}(?:[.,]\d{{2}})?{_END}"
    rf"|\b(?>(?i:{NUMBER_WORDS})\b)(?= +(?:d')?(?:euros?|centimes?)\b)")
# Bank, branch, account and key on one line; the key says it is one (is_valid_rib).
_RIB_RE = re.compile(r"\b\d{5}[ \t]+\d{5}[ \t]+[A-Z0-9]{11}[ \t]+\d{2}\b")
# A model still to be filled in: "________", "{{client}}", "[NOM]".
_BLANK_RE = re.compile(r"[\W_]*|[^\w\[{<]*[\[{<].*[\]}>][^\w\]}>]*")


def _same_line(word: tuple, after: tuple) -> bool:
    """Most of their height is shared: the boxes of two tight lines overlap a little."""
    shared = min(word[3], after[3]) - max(word[1], after[1])
    return 2 * shared > min(word[3] - word[1], after[3] - after[1])


def _close(word: tuple, after: tuple) -> bool:
    """The two words are one space apart, not in two columns or on two lines."""
    return _same_line(word, after) and 0 <= after[0] - word[2] < (after[3] - after[1]) / 2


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

    An IBAN is several words, and two IBANs can share one of them.

    Example:
        >>> _grouped([("replace", 0, 1, 0, 1), ("equal", 1, 2, 1, 2), ("replace", 2, 5, 2, 5)])
        [[0, 5, 0, 5]]
    """
    found: list[list[int]] = []
    for kind, a, b, c, d in opcodes:
        if kind == "equal":
            continue
        if found and a - found[-1][1] <= 1:
            found[-1][1], found[-1][3] = b, d
        else:
            found.append([a, b, c, d])
    return found


def _iban_words(words: list[tuple]) -> set[int]:
    """The places of the words of each IBAN, however its groups are spaced or cut.

    An IBAN has the length of its country and valid control digits: a VAT number
    and a name, "No42 ..." or a reference of that length have not. A forged
    account with wrong ones is left out too.
    """
    found: set[int] = set()
    for first, word in enumerate(words):
        start = re.search(r"[A-Z]{2}\d{2}", word[4].upper())
        size = IBAN_LENGTHS.get(start[0][:2]) if start else None
        if not size:
            continue
        iban, last = word[4][start.start():], first + 1
        while len(iban := re.sub(r"[^A-Z0-9]", "", iban.upper())) < size and last < min(len(words), first + size):
            iban += words[last][4]
            last += 1
        # What is glued to its end, a comma or a BIC, is left out.
        if len(iban) >= size and validate_iban_checksum(iban[:size]):
            found.update(range(first, last))
    return found


def _payment_words(words: list[tuple]) -> set[int]:
    """The places of the words that are part of an amount, an IBAN, a RIB or a BIC."""
    text, starts = "", []
    for before, word in zip([None, *words], words):
        if before:
            text += " " if _close(before, word) else "\t" if _same_line(before, word) else "\n"
        starts.append(len(text))
        text += re.sub(r"[\u00a0\u202f]", " ", word[4])  # the thousands of "1\u202f200,00"
    spans = [match.span() for match in _PAYMENT_RE.finditer(text)]
    spans += [match.span() for match in _RIB_RE.finditer(text) if is_valid_rib(match[0])]
    return _iban_words(words) | {place for start, end in spans
                                 for place in range(bisect(starts, start) - 1, bisect(starts, end - 1))}


def page_changes(old: list[tuple], shown: list[list[tuple]],
                 budget: list[int]) -> tuple[float | None, list[dict], bool, list[dict]]:
    """How close `old` is to the closest shown page, and what differs there.

    Args:
        old, shown: words as get_text("words") gives them, `shown` per page.
        budget: [the work left for this file], lowered here.

    Returns:
        (share of common words, the values that changed as [{"page", "bbox", "old",
        "new"}, ...], more than amounts and accounts changed, those of the values
        where an amount or an account changed, on either side).
        More: a name, a date or a number replaced, which makes it another document,
        of someone else or of a series. Or, next to a changed value, a text only
        added or removed, a blank filled in: nothing says it is the same document.
        The share is 0 when no shown page is the same one, and None when the budget
        ran out before every shown page was tried: not compared.
    """
    best, found, paid_for, other, extra = 0.0, [], [], False, False
    old = old[:MAX_WORDS]
    before = [w[4] for w in old]
    if any(before == [w[4] for w in words[:MAX_WORDS]] for words in shown):
        return 1.0, [], False, []  # a copy, whatever is left of the budget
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
            # A closer page may come after: what was found so far says nothing.
            logger.info("Too many repeated words: comparison stopped")
            return None, [], False, []
        if match.ratio() < max(SAME_PAGE_MIN, best):
            continue
        best, found, paid_for, other, extra = match.ratio(), [], [], False, False
        opcodes = _cut_numbers(old, words, match.get_opcodes())
        paid, pays = _payment_words(old), _payment_words(words)
        for a, b, c, d in _grouped(opcodes):
            was, text = " ".join(before[a:b]), " ".join(now[c:d])
            if was.replace(" ", "") == text.replace(" ", ""):
                continue  # the same letters cut into other words
            # Text only added (a page number) or only removed, a blank to fill in,
            # letters whose font is gone: no other value to report.
            if (not was or not text or is_placeholder(was) or _BLANK_RE.fullmatch(was)
                    or not "".join(was.split()).isprintable()):  # a no-break space is printed
                # An amount only added ("neuf" in "neuf cent euros") is still an amount.
                extra = extra or not (paid.issuperset(range(a, b)) and pays.issuperset(range(c, d)))
                continue
            box = fitz.Rect()
            for word in words[c:d]:
                box |= fitz.Rect(word[:4])
            found.append({"page": number, "bbox": tuple(box), "old": was, "new": text})
            parts = [(i, j, k, m) for kind, i, j, k, m in opcodes if kind != "equal" and a <= i <= j <= b]
            if not all(paid.issuperset(range(i, j)) and pays.issuperset(range(k, m)) for i, j, k, m in parts):
                other = True
            # "Banque X IBAN Y" is one piece: the account changed, and the name with it.
            # An account replaced by one with wrong control digits is one on the old side only.
            if any(paid.intersection(range(i, j)) or pays.intersection(range(k, m)) for i, j, k, m in parts):
                paid_for.append(found[-1])
        other = other or extra and bool(found)
    return best, found, other, paid_for
