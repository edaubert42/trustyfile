"""
Which digit does a drawing look like?

A PDF font tells software which character each drawing stands for, and that
declaration can be false. This module looks at the drawing itself: it renders
one digit of the page and compares it with the ten digits of the standard
fonts. Used by font_swaps.py.

Measured on ~1,480 installed fonts: a digit reads as another one by
MISREAD_MARGIN in about 1% of the cases, nearly always a "1" (with or without
its foot) in a thin italic.
"""
from functools import lru_cache

import cv2
import fitz  # PyMuPDF
import numpy as np

_RENDER_PIXELS = 100            # longest side of the rendered character
_SIZE = (16, 24)                # width, height every drawing is brought to
_MIN_INK = 100                  # contrast with the background, out of 255
# Two cuts of one digit (aligned or proportional figures) score above this,
# two different digits of a text font below it.
SAME_DRAWING = 0.85
# How much more a drawing must look like another digit than like its own.
MISREAD_MARGIN = 0.1

_REFERENCE_FONTS = ("helv", "hebo", "tiro", "tibo", "cour", "cobo")
_DIGITS = "0123456789"


def digit_drawing(page: "fitz.Page", bbox) -> np.ndarray | None:
    """The character inside `bbox` (as displayed), cropped to its ink.

    Every drawing comes out at the same size, whatever the font size, the text
    colour or the background. None when nothing is drawn there.
    """
    box = fitz.Rect(bbox)
    if box.is_empty or box.is_infinite:
        return None
    zoom = _RENDER_PIXELS / max(box.width, box.height)
    pixmap = page.get_pixmap(clip=box, matrix=fitz.Matrix(zoom, zoom),
                             colorspace=fitz.csGRAY, annots=False)
    if not pixmap.w or not pixmap.h:
        return None
    gray = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.h, pixmap.stride)[:, :pixmap.w]
    background = int(np.median(np.concatenate([gray[0], gray[-1]])))
    ink = cv2.absdiff(gray, background)
    # The tallest shape is the digit: an underline or the edge of the next
    # character can also be inside the box.
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(
        (ink > _MIN_INK).astype(np.uint8))
    if count < 2:                                # 0 is the background
        return None
    x, y, width, height, _area = max(stats[1:], key=lambda s: s[cv2.CC_STAT_HEIGHT])
    return cv2.resize(ink[y:y + height, x:x + width], _SIZE, interpolation=cv2.INTER_AREA)


def likeness(first: np.ndarray, second: np.ndarray) -> float:
    """1.0 for the same drawing, around 0 for unrelated ones."""
    a, b = (d.astype(float) - d.mean() for d in (first, second))
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / norm if norm else 0.0


@lru_cache(maxsize=1)
def _reference_digits() -> dict[str, list[np.ndarray]]:
    """The ten digits as the PDF standard fonts draw them."""
    references: dict[str, list[np.ndarray]] = {digit: [] for digit in _DIGITS}
    with fitz.open() as doc:
        for name in _REFERENCE_FONTS:
            page = doc.new_page()
            for i, digit in enumerate(_DIGITS):
                x = 50 + 40 * i
                page.insert_text((x, 100), digit, fontname=name, fontsize=20)
                references[digit].append(digit_drawing(page, (x - 5, 80, x + 20, 106)))
    return references


def reads_as_another(drawing: np.ndarray, digit: str) -> str | None:
    """The digit the drawing shows when it is clearly not `digit`, else None.

    Example:
        the drawing of a 9 declared as "1" -> "9"
        the drawing of a 1 declared as "1" -> None
    """
    scores = {other: max(likeness(drawing, reference) for reference in references)
              for other, references in _reference_digits().items()}
    best = max(scores, key=scores.get)
    return best if scores[best] - scores[digit] >= MISREAD_MARGIN else None
