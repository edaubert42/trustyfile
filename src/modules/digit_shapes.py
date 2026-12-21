"""
Which digit does a drawing look like?

A PDF font tells software which character each drawing stands for, and that
declaration can be false. This module looks at the drawing itself: it renders
the page once, cuts a digit out of it and compares it with the ten digits of
the standard fonts. Used by font_swaps.py.

Measured on ~1,480 installed fonts: a digit reads as another one by
MISREAD_MARGIN in about 1% of the cases, nearly always a "1" (with or without
its foot) in a thin italic.
"""
import logging
from functools import lru_cache

import cv2
import fitz  # PyMuPDF
import numpy as np

from src.render_safety import safe_zoom

logger = logging.getLogger(__name__)

# An 11 pt digit is then about 45 pixels high.
_RENDER_DPI = 400
_SIZE = (16, 24)                # width, height every drawing is brought to
_MIN_CONTRAST = 20              # with the background, out of 255: less is not visible
# A crafted page can declare thousands of drawings, each as big as the page: the
# work is bounded by the pixels looked at. A normal digit has about 2,000.
_MAX_PIXELS = 50_000_000
_MAX_CROP = 2_000_000           # a digit about 9 cm high: a bigger one is not read
# Two cuts of one digit (aligned or proportional figures) score above this,
# two different digits of a text font below it.
SAME_DRAWING = 0.85
# How much more a drawing must look like another digit than like its own.
MISREAD_MARGIN = 0.1
# Below this it is no digit at all: a logo drawn with a font scored 0.30. A digit
# of an ordinary text font scores 0.7, one of a fancy font can fall under 0.5.
_MIN_LIKENESS = 0.5

_REFERENCE_FONTS = ("helv", "hebo", "tiro", "tibo", "cour", "cobo")
_DIGITS = "0123456789"


class PageImage:
    """A page rendered once, however many of its digits are looked at."""

    def __init__(self, page: "fitz.Page") -> None:
        self._zoom = safe_zoom(page, _RENDER_DPI)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(self._zoom, self._zoom),
                                 colorspace=fitz.csGRAY, annots=False)
        self._gray = np.frombuffer(pixmap.samples, np.uint8).reshape(
            pixmap.h, pixmap.stride)[:, :pixmap.w]
        self._pixels_left = _MAX_PIXELS

    def digit(self, bbox, turns: int = 0) -> np.ndarray | None:
        """The character inside `bbox` (as displayed), cropped to its ink.

        `turns`: quarter turns, counterclockwise, that put the character upright.

        Every drawing comes out at the same size and contrast, whatever the font
        size, the text colour or the background: two of them are compared with
        likeness(). None when nothing is drawn there.
        """
        ink, cut = self._tallest_shape(bbox, turns)
        if cut:
            # Some fonts lie about their height: the digit sticks out of its box.
            x0, y0, x1, y1 = bbox
            dx, dy = ((x1 - x0) / 2, 0) if turns % 2 else (0, (y1 - y0) / 2)
            ink, cut = self._tallest_shape((x0 - dx, y0 - dy, x1 + dx, y1 + dy), turns)
        if ink is None or cut:
            return None
        small = cv2.resize(ink, _SIZE, interpolation=cv2.INTER_AREA).astype(float).ravel()
        small -= small.mean()
        norm = np.linalg.norm(small)
        return small / norm if norm else small      # a plain bar is like nothing: 0

    def _tallest_shape(self, bbox, turns: int) -> tuple[np.ndarray | None, bool]:
        """The ink of the tallest shape in `bbox`, and whether the box cuts it.

        The tallest is the digit: an underline or the edge of the next character
        can also be inside the box.
        """
        x0, y0, x1, y1 = (max(round(v * self._zoom), 0) for v in bbox)  # none left of the page
        crop = self._gray[y0:y1, x0:x1]
        if not crop.size or crop.size > _MAX_CROP or self._pixels_left <= 0:
            return None, False
        self._pixels_left -= max(crop.size, 2_000)
        if self._pixels_left <= 0:
            logger.warning("digit_shapes: too many digits to look at on one page, the rest is not")
        crop = np.ascontiguousarray(np.rot90(crop, turns))
        background = int(np.median(np.concatenate([crop[0], crop[-1]])))
        ink = cv2.absdiff(crop, background)
        if ink.max() < _MIN_CONTRAST:
            return None, False
        count, _labels, stats, _centers = cv2.connectedComponentsWithStats(
            (ink > 0.4 * ink.max()).astype(np.uint8))
        if count < 2:                               # 0 is the background
            return None, False
        x, y, width, height, _area = max(stats[1:], key=lambda s: s[cv2.CC_STAT_HEIGHT])
        return ink[y:y + height, x:x + width], y == 0 or y + height == len(crop)


def likeness(first: np.ndarray, second: np.ndarray) -> float:
    """1.0 for the same drawing, around 0 for unrelated ones."""
    return float(first @ second)


@lru_cache(maxsize=1)
def _reference_digits() -> np.ndarray:
    """The ten digits as the PDF standard fonts draw them, one per row."""
    rows = []
    with fitz.open() as doc:
        for name in _REFERENCE_FONTS:
            page = doc.new_page()
            for i, digit in enumerate(_DIGITS):
                page.insert_text((50 + 40 * i, 100), digit, fontname=name, fontsize=20)
            image = PageImage(page)
            rows += [image.digit((45 + 40 * i, 80, 70 + 40 * i, 106)) for i in range(10)]
    return np.array(rows)


def _scores(drawing: np.ndarray) -> np.ndarray:
    """How much the drawing looks like each of the ten digits."""
    return (_reference_digits() @ drawing).reshape(len(_REFERENCE_FONTS), 10).max(axis=0)


def is_a_digit(drawing: np.ndarray) -> bool:
    """False for a logo, a banner, a digit half covered by something."""
    return bool(_scores(drawing).max() >= _MIN_LIKENESS)


def reads_as_another(drawing: np.ndarray, digit: str) -> str | None:
    """The digit the drawing shows when it is clearly not `digit`, else None.

    Example:
        the drawing of a 9 declared as "1" -> "9"
        the drawing of a 1 declared as "1" -> None
    """
    scores = _scores(drawing)
    best = int(scores.argmax())
    if not is_a_digit(drawing) or scores[best] - scores[int(digit)] < MISREAD_MARGIN:
        return None
    return str(best)
