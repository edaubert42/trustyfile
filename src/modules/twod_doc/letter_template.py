"""
An older version of a letter kept in its template, under the values its 2D-Doc signs.

Some issuers place an older letter in the template of the current one and clip it
away: nobody sees it, its text is still in the page. Their software then writes the
customer's values, last. Seen on a letter whose code is valid and agrees with the
page. Two findings then accuse an honest letter:
  - OVERLAY_CONFLICTING_TEXT: two texts at the same place are no retyped value;
  - FONTS_TOUNICODE_DIGIT_COLLISION: the ink read at the place of a hidden digit is
    the one of the current text.

Forgers also clip a value away before typing another one over it, and the code does
not cover the whole page. So these findings are explained only when:
  - a whole version of the page is clipped away, not one value, and it is drawn
    before the first signed value;
  - the text over it is a signed value, or the foot of the page with the same
    amounts, dates and IBANs: a sentence rewritten in the letter is reported;
  - every digit accused is in the hidden version.

Limits: an issuer whose template has two versions of the letter itself at the same
place, or that draws the template after the values, is not explained.
"""

import logging
import re
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

import fitz  # PyMuPDF

from src.models import Flag, ModuleResult
from src.modules.twod_doc.clipped_text import ShownText
from src.modules.content import fold_accents
from src.modules.shared.values import value_spans

logger = logging.getLogger(__package__)

_CONFLICT = "OVERLAY_CONFLICTING_TEXT"
_DIGITS = "FONTS_TOUNICODE_DIGIT_COLLISION"
_MOST_PLACES = 20           # the finding lists no more: some may be missing (font_swaps._flag)
_MIN_LENGTH = 5             # a shorter value ("FR", "12") is found anywhere on a page
_MIN_CLIPPED = 100          # letters and digits: a version of the page, not one line
_MAX_CHARACTERS = 50_000    # of one page: a letter has 3 000
_FOOT = 0.85                # of the height of the page: the legal lines are below


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Z0-9]+", fold_accents(text).upper())


def _text(span: dict) -> str:
    return "".join(chr(char[0]) for char in span["chars"])


def _long_values(values: list[str]) -> set[str]:
    joined = {"".join(_words(part)) for value in values for part in value.split("/")}
    return {value for value in joined if len(value) >= _MIN_LENGTH}


def _first_signed(spans: list[dict], wanted: set[str]) -> int | None:
    """Drawing order of the first signed value, None when one of them is not found.

    The last place of each value: the town of the customer can be the issuer's too.

    Example:
        template drawn 0 to 40, name drawn 41, address drawn 42 -> 41
    """
    drawn = [(span["seqno"], "".join(_words(_text(span)))) for span in spans]
    orders = []
    for value in wanted:
        found = [order for order, text in drawn
                 if value in text or (len(text) >= _MIN_LENGTH and text in value)]
        if not found:
            return None
        orders.append(max(found))
    return min(orders) if len(wanted) > 1 else None


class _Letter(NamedTuple):
    """A page whose 2D-Doc is valid, with a whole older version clipped away."""
    older: set[int]             # drawing orders of the texts of the older version
    hidden: set[tuple]          # boxes of its characters, where nothing else is written
    first: int                  # drawing order of the first signed value
    signed: set[str]            # words of the signed values
    values: set[str]            # the long ones, in one piece
    foot: float                 # where the foot of the page begins


def _box(char: tuple) -> tuple:
    return tuple(round(side, 1) for side in char[3])


def _read_letter(page: "fitz.Page", values: list[str]) -> _Letter | None:
    """The older version of the page, None for less than a page of it.

    Two versions share many letters, sometimes at the very same place: a letter that
    a later text writes again there does not tell which of the two is seen.
    """
    def place(char: tuple) -> tuple:
        return char[0], round(char[2][0], 1), round(char[2][1], 1)

    spans = page.get_texttrace()
    wanted = _long_values(values)
    if page.rotation or sum(len(span["chars"]) for span in spans) > _MAX_CHARACTERS:
        return None
    first = _first_signed(spans, wanted)
    if first is None:
        return None
    shown = ShownText(page)
    written = [(span["seqno"], char) for span in spans for char in span["chars"] if chr(char[0]).isalnum()]
    last = {place(char): order for order, char in written}
    clipped, seen = Counter(), set()
    for order, char in written:
        if char not in shown:
            clipped[order] += 1
        elif last[place(char)] == order:
            seen.add(order)
    older = {order for order in clipped if order < first and order not in seen}
    if sum(clipped[order] for order in older) < _MIN_CLIPPED:
        return None
    hidden = {_box(char) for order, char in written if order in older}
    hidden -= {_box(char) for order, char in written if order not in older}
    signed = {word for value in values for word in _words(value)}
    return _Letter(older, hidden, first, signed, wanted, _FOOT * page.rect.height)


def _is_older_text(conflict: dict, letter: _Letter) -> bool:
    """Whether the text underneath is the older version's, and the one over it honest.

    Example:
        "Service B" under "Bureau A" at the foot of the page -> True
        "contrat suspendu" under "contrat actif" in the letter -> False
    """
    (order_under, under), (order, over) = sorted(zip(conflict["drawn"], conflict["values"]))
    if order_under not in letter.older:
        return False
    if order < letter.first:
        printed = [["".join(text[start:end].split()) for start, end, _kind in value_spans(text)]
                   for text in (under, over)]
        return conflict["bbox"][1] > letter.foot and printed[0] == printed[1]
    joined = "".join(_words(over))
    return set(_words(over)) <= letter.signed and any(value in joined for value in letter.values)


def _explained(flag: Flag, letters: dict[int, _Letter]) -> bool:
    """Whether the older version of the letter is all that the finding is about."""
    details = flag.details or {}
    if flag.code == _CONFLICT:
        letter = letters.get(details["page"])
        return letter is not None and _is_older_text(details, letter)
    if flag.code == _DIGITS:            # the ink read at a hidden digit is another text's
        places = details["instances"]
        return 0 < len(places) < _MOST_PLACES and all(
            place["page"] in letters
            and tuple(round(side, 1) for side in place["bbox"]) in letters[place["page"]].hidden
            for place in places)
    return False


def explain_template(results: list[ModuleResult], pdf_path: str) -> list[ModuleResult]:
    """Lower to "low" what only comes from the older letter of a signed letter's template.

    Args:
        results: What the modules found, twod_doc included.
        pdf_path: The file, to read in what order its page is drawn.

    Example:
        an older letter clipped away, the current one, the signed name and address -> low
        the same page, then "980,00" typed over "120,00" -> critical, as before
    """
    signed: dict[int, list[str]] = {}
    for result in results:
        if result.module == "twod_doc":
            for code in (result.details or {}).get("signed", []):
                signed.setdefault(code["page"], []).extend(code["values"])
    if not signed or not any(flag.code in (_CONFLICT, _DIGITS) for result in results for flag in result.flags):
        return results
    try:
        with fitz.open(pdf_path) as doc:
            letters = {number: letter for number, values in signed.items()
                       if (letter := _read_letter(doc[number], values))}
        return [replace(result, flags=[
            replace(flag, severity="low", details={**(flag.details or {}), "letter_template": True},
                    message=flag.message + " (an older version of the letter, clipped away in its template)")
            if _explained(flag, letters) else flag for flag in result.flags]) for result in results]
    except Exception as exc:
        logger.warning("letter template not readable: %s", type(exc).__name__)
        return results
