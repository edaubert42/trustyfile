"""
Values typed over the page in an annotation (issue #200).

A viewer such as Firefox lets anyone put a text box on a finished PDF. To
change an IBAN, one covers it with a white pen stroke (Ink annotation) and
types another one over it (FreeText annotation):

    what a person sees          IBAN : GB29 NWBK 6016 1331 9268 19
    what the page still holds   IBAN : FR14 2004 1010 0505 0001 3M02 606

The page itself is untouched, so its own text still gives the value that was
there. This module reads what each annotation draws, then what the page prints
at the same place, and compares an IBAN with an IBAN, a date with a date, an
amount with an amount. The eraser under the box is not required: a value
typed on top of another one hides it either way.

Not reported: a text next to a value or in an empty field, and the same value
typed again, even written differently ("1200,00" over "1 200,00 EUR").

Called by overlay (this module must not import overlay back).
"""
from itertools import groupby

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.content import extract_dates_from_text
from src.modules.form_fields import numbers
from src.modules.revision_diff import _split_values
from src.modules.span_conflict import norm

# Part of the smaller of two values that the other one must cover to be typed
# "over" it. A box one line lower, or that touches the end of a value, covers less.
MIN_COVER = 0.5


def _values(words: list[tuple]) -> list[tuple[str, str, fitz.Rect]]:
    """(kind, text, place) of each IBAN, date and amount in a text.

    Args:
        words: `get_text("words")` tuples. They are read line by line as MuPDF
            cuts them, so a quantity and a price in two columns stay apart.

    Example:
        words of "Total TTC : 1 200,00 EUR" -> [("<amount>", "1 200,00", Rect(...))]
    """
    return [(word[-1], word[4].strip(), fitz.Rect(word[:4]))
            for _, line in groupby(words, key=lambda w: w[5:7])
            for word in _split_values({"cy": 0, "words": list(line)})["words"] if word[-1]]


def _drawn_words(annot: fitz.Annot, page: fitz.Page) -> list[tuple]:
    """The words an annotation puts on the page, in the coordinates of the page's own words.

    Nothing for an annotation that is never shown: hidden, or neither on the
    screen nor on paper. For a text box whose drawing has no readable text
    (shown on paper only, or drawn as shapes), the text its author typed.
    """
    on_screen = not annot.flags & fitz.PDF_ANNOT_IS_NO_VIEW
    on_paper = annot.flags & fitz.PDF_ANNOT_IS_PRINT
    if annot.flags & fitz.PDF_ANNOT_IS_HIDDEN or not (on_screen or on_paper):
        return []
    # MuPDF gives them as the page is displayed, and the page's words upright.
    words = [(*(fitz.Rect(w[:4]) * page.derotation_matrix), *w[4:])
             for w in annot.get_text("words")]
    typed = annot.info["content"].strip()
    if not words and annot.type[0] == fitz.PDF_ANNOT_FREE_TEXT and len(typed.splitlines()) == 1:
        words = [(*annot.rect, typed, 0, 0, 0)]
    return words


def _is_over(a: fitz.Rect, b: fitz.Rect) -> bool:
    """True when one of the two boxes covers at least MIN_COVER of the smaller one."""
    common = a & b
    return (not common.is_empty
            and common.get_area() >= MIN_COVER * min(a.get_area(), b.get_area()))


def _same_value(kind: str, a: str, b: str) -> bool:
    """True when two texts of one kind say the same thing.

    Examples:
        >>> _same_value("<amount>", "1 200,00", "1200.00")
        True
        >>> _same_value("<date>", "14/10/2026", "14 octobre 2026")
        True
        >>> _same_value("<iban>", "FR14 2004 1010", "GB29 NWBK 6016")
        False
    """
    if norm(a) == norm(b):
        return True
    if kind == "<amount>":
        return bool(numbers(a) & numbers(b))
    if kind == "<date>":
        dates = [{d.date for d in extract_dates_from_text(text)} for text in (a, b)]
        return bool(dates[0] & dates[1])
    return False


def check_annotation_values(page: fitz.Page) -> list[Flag]:
    """Flag each IBAN, date or amount typed over a different one in an annotation.

    Hides the annotations of the open page (in memory, the file is not written):
    what is left is the page's own text, form fields included.

    Args:
        page: An open page.

    Returns:
        One OVERLAY_ANNOTATION_OVER_VALUE flag per value replaced, naming both.

    Example:
        "7 200,00" in a text box over the printed "1 200,00" ->
        [Flag(critical, details={"old_value": "1 200,00", "new_value": "7 200,00", ...})]
    """
    typed = []
    for annot in page.annots():
        typed += _values(_drawn_words(annot, page))
        annot.set_flags(fitz.PDF_ANNOT_IS_HIDDEN)
    if not typed:
        return []

    printed = _values(page.get_text("words"))
    flags = []
    for kind, new, box in typed:
        under = [old for old_kind, old, place in printed if old_kind == kind and _is_over(box, place)]
        if not under or any(_same_value(kind, old, new) for old in under):
            continue
        flags.append(Flag(
            severity="critical",
            code="OVERLAY_ANNOTATION_OVER_VALUE",
            message=(f"\"{new}\" was typed over \"{under[0]}\" on page {page.number + 1}, in an "
                     f"annotation added to the finished document. The page's own text still "
                     f"holds the first value."),
            details={"page": page.number, "bbox": tuple(box),
                     "old_value": under[0], "new_value": new},
        ))
    return flags
