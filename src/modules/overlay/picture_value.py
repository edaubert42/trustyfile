"""The value that a picture shows over another one (called by overlay).

Whoever pastes a picture of a new amount leaves the old one in the text of the
page. But a logo, a stamp or a picture of the same text covers a value too:
only reading the picture tells them apart. So each picture that overlay found
over a value is read with Tesseract, less than a second, and its value is
compared with the hidden one.

A highlight or a round stamp lets the value show through, and both would be
read together. So the page is drawn a second time without the text under the
picture: if that changes anything, the value was still visible, not replaced.
"""

import logging
import math
import os
import re
import time
from datetime import date
from difflib import get_close_matches

import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image, ImageOps

from src.models import Flag
from src.modules.overlay.annotation_values import _day_month_year, _same_value
from src.modules.shared.iban import visible_ibans
from src.modules.readings.seen_value import TIMEOUT, plain
from src.modules.shared.page_rows import visual_rows
from src.modules.shared.values import CURRENCY_WORDS, value_spans
from src.render_safety import MAX_RENDER_PIXELS

logger = logging.getLogger(__name__)

CODE = "OVERLAY_IMAGE_SHOWS_OTHER_VALUE"

# One thread for each Tesseract, see readings/seen_value.py
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

MAX_READ = 4                    # pictures read in one document
MAX_SECONDS = 10                # no new picture is read after that
# Dots per inch. What is drawn reads the same at any size, a mistake of Tesseract
# does not, unless the picture is blurry: under 96 dots per inch, a copy of the
# hidden value was misread at the three sizes (15 invented pictures out of 120).
READ_AT = (300, 200, 400)
MIN_SHARPNESS = 1.3             # pixels per point: 96 dots per inch, a screenshot
WHITE = 20                      # pixels around the picture, Tesseract misses what touches the edge
SEEN_THROUGH = 0.005            # share of the pixels that change without the hidden text
CONTRAST = 40                   # grey levels between two different pixels
_WORD = re.compile(r"[^\W\d_]{2,}")

Value = tuple[str, str]         # kind, text


def _values(text: str) -> list[Value]:
    """The kind and the text of each amount, date and IBAN, the repeated ones once.

    Example:
        >>> _values("Total TTC 1 200,00 EUR")
        [('<amount>', '1 200,00')]
    """
    return list(dict.fromkeys((kind, text[start:end].strip()) for start, end, kind in value_spans(text)))


def _words(text: str) -> list[str]:
    """The words of a text, those of its values left out.

    Example:
        >>> _words("Date : 4 mars 2026")
        ['date']
    """
    for start, end, _ in reversed(value_spans(text)):
        text = text[:start] + " " + text[end:]
    return [word.casefold() for word in _WORD.findall(text)]


def _missing(values: list[Value], others: list[Value]) -> list[Value]:
    """The values that are not among the others, however they are written."""
    return [(kind, text) for kind, text in values
            if not any(kind == other and _same_value(kind, text, there) for other, there in others)]


def _is_misread(kind: str, shown: str, hidden: list[Value]) -> bool:
    """True when the value read is a mistake of reading more than another value.

    Examples:
        >>> _is_misread("<date>", "12/03/202", [("<date>", "12/03/2026")])    # its last digit is lost
        True
        >>> _is_misread("<date>", "64/03/2026", [("<date>", "04/03/2026")])   # no such day
        True
        >>> _is_misread("<date>", "March 4, 2026", [("<date>", "03/04/2026")])    # month first
        True
    """
    if any(plain(shown) in plain(text) for _, text in hidden):
        return True
    if kind == "<iban>":
        return not visible_ibans(shown)
    if kind == "<date>":
        day, month, year = _day_month_year(shown) or (0, 0, 0)
        try:
            date(year, month, day)
        except ValueError:
            return True
        return any((_day_month_year(text) or ())[:2] == (month, day) for _, text in hidden)
    return False


def replaced_value(hidden: str, shown: str, row: str = "") -> tuple[str, str] | None:
    """The hidden value and the one shown in its place, None when nothing says it was replaced.

    Args:
        hidden: The text under the picture.
        shown: What the picture shows.
        row: The text of the rows the picture stands on, labels included. A word
            from anywhere else is a stamp ("PAYE LE"), or another text.

    Examples:
        >>> replaced_value("Total TTC 1 200,00 EUR", "9 200,00 EUR")
        ('1 200,00', '9 200,00')
        >>> replaced_value("04/03/2026", "4 mars 2026") is None         # the same date
        True
        >>> replaced_value("04/03/2026", "VU 12/03/2026") is None       # a stamp
        True
    """
    known = [*_words(hidden), *_words(row), *CURRENCY_WORDS]
    if any(not get_close_matches(word, known, 1, 0.6) for word in _words(shown)):
        return None
    before, after = _values(hidden), _values(shown)
    gone, new = _missing(before, after), _missing(after, before)
    if not new or [kind for kind, _ in gone] != [kind for kind, _ in new]:
        return None                        # a copy, or a value that could not be read
    if any(_is_misread(kind, text, before) for kind, text in new):
        return None
    return gone[0][1], new[0][1]


def _hidden_and_row(page: fitz.Page, box: fitz.Rect) -> tuple[str, str]:
    """The words that lie, for more than half of them, under the box; all those of its rows.

    In reading order: on a turned page, they are turned as the reader sees them.
    """
    turn, box = page.rotation_matrix, box * page.rotation_matrix
    words = [(*(fitz.Rect(word[:4]) * turn), word[4]) for word in page.get_text("words")]
    words = [word for row in visual_rows(words) for word in row["words"]]
    hidden = [word[4] for word in words
              if 2 * (fitz.Rect(word[:4]) & box).get_area() > fitz.Rect(word[:4]).get_area()]
    beside = [word[4] for word in words if box.y0 < (word[1] + word[3]) / 2 < box.y1]
    return " ".join(hidden), " ".join(beside)


def _draw(page: fitz.Page, box: fitz.Rect, dpi: int) -> Image.Image:
    """The box as the page shows it, in grey levels."""
    zoom = min(dpi / 72, (MAX_RENDER_PIXELS / box.get_area()) ** 0.5)
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=box * page.rotation_matrix,
                             colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def _read(page: fitz.Page, box: fitz.Rect, dpi: int) -> str:
    """What the page shows in the box, as Tesseract reads it."""
    return pytesseract.image_to_string(ImageOps.expand(_draw(page, box, dpi), WHITE, 255), lang="fra",
                                       config="--psm 6", timeout=TIMEOUT)


def _is_sharp(page: fitz.Page, box: fitz.Rect) -> bool:
    """True when the picture drawn in the box has enough pixels for its digits to be read."""
    for picture in page.get_image_info():
        a, b = picture["transform"][:2]    # where the picture's width goes, turned or not
        if fitz.Rect(picture["bbox"]) == box and picture["width"] >= MIN_SHARPNESS * math.hypot(a, b):
            return True
    return False


def _hides_its_text(page: fitz.Page, box: fitz.Rect) -> bool:
    """True when nothing of the text under the picture can be seen.

    The text is taken out of a copy: it takes the letters that touch the box too,
    and they may belong to the value under the next picture.
    """
    with fitz.open("pdf", page.parent.tobytes()) as copy:
        bare = copy[page.number]
        bare.add_redact_annot(box, fill=False, cross_out=False)
        bare.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
        if _values(_hidden_and_row(bare, box)[0]):
            return False                   # a text that cannot be taken out
        change = np.asarray(_draw(page, box, READ_AT[0]), int) - np.asarray(_draw(bare, box, READ_AT[0]), int)
    return np.mean(abs(change) > CONTRAST) < SEEN_THROUGH


def _shown_instead(page: fitz.Page, box: fitz.Rect, hidden: str, row: str) -> tuple[str, str] | None:
    """The hidden value and the one the picture shows in its place.

    Every size must find another value than the hidden one, and two of them the same.
    """
    if not _hides_its_text(page, box):
        return None
    found = []
    for dpi in READ_AT:
        found.append(replaced_value(hidden, _read(page, box, dpi), row))
        if not found[-1]:
            return None
    digits = [plain(new) for _, new in found]
    return next((pair for pair, new in zip(found, digits) if digits.count(new) > 1), None)


def name_shown_values(doc: fitz.Document, flags: list[Flag]) -> list[Flag]:
    """The flags of overlay, where a picture that shows another value names both.

    Args:
        doc: The open document.
        flags: All the flags of overlay; only OVERLAY_IMAGE_OVER_VALUE is looked at.

    Example:
        A picture of "9 200,00" over the text "1 200,00" ->
        OVERLAY_IMAGE_SHOWS_OTHER_VALUE, details old_value="1 200,00", new_value="9 200,00"
    """
    named, to_read, end = [], MAX_READ, time.monotonic() + MAX_SECONDS
    for flag in flags:
        found = None
        if flag.code == "OVERLAY_IMAGE_OVER_VALUE" and to_read and time.monotonic() < end:
            page, box = doc[flag.details["page"]], fitz.Rect(flag.details["bbox"])
            try:
                hidden, row = _hidden_and_row(page, box)
                if _values(hidden) and _is_sharp(page, box):
                    to_read -= 1
                    found = _shown_instead(page, box, hidden, row)
            except Exception as exc:       # no Tesseract, or too slow: the pictures left stay as they are
                logger.warning("picture_value: the pictures could not be read: %s", exc)
                to_read = 0
        if found:
            old, new = found
            flag = Flag(severity="critical", code=CODE,
                        message=(f"A picture on page {flag.details['page'] + 1} shows \"{new}\" over "
                                 f"\"{old}\", which the text of the page still holds."),
                        details=flag.details | {"old_value": old, "new_value": new})
        named.append(flag)
    return named
