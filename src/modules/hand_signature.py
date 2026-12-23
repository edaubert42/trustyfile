"""
Shared helper (structure + overlay): is this ink the signature the page asks for?

A pen stroke on a page is either somebody writing on a finished document, or
the signature the document was made to receive: a quote signed on a tablet,
a contract. The second one sits next to a line such as "Bon pour accord",
is drawn with a thin dark pen and crosses no figure.
"""

import re
from typing import NamedTuple

import fitz  # PyMuPDF

# A short line that asks for a signature. In a longer one the word belongs to
# a sentence ("La signature du contrat vaut acceptation des conditions").
_PLACE = re.compile(
    r"\bsignatures?\b|\bsignataires?\b|\bsigned\s+by\b|\bsign\s+here\b|\bbon\s+pour\s+accord\b"
    r"|\blu\s+et\s+approuv[ée]|\bparaphes?\b|\binitials\b", re.I)
_PLACE_MAX_CHARS = 60
# The instruction that quotes what to write before signing is often longer:
# "Signature précédée de la mention « Lu et approuvé, bon pour accord »".
_MENTION = re.compile(r"\bmention\b.{0,20}?\b(?:lu\s+et\s+approuv[ée]|bon\s+pour\s+accord\b)", re.I)

# People sign under the line or at its right, sometimes across it (points).
_LEFT, _ABOVE, _RIGHT, _BELOW = 40, 20, 180, 110

MAX_PEN_WIDTH = 4        # a wider stroke hides what is under it
MAX_LIGHTNESS = 0.6      # so does white or pale ink
MIN_HEIGHT = 8           # flatter than that, it strikes a line out or underlines it


class Ink(NamedTuple):
    """One pen stroke: where it is, how wide, its colour (grey or RGB, 0 to 1)."""

    rect: fitz.Rect
    width: float
    color: tuple


def ink_strokes(annot: fitz.Annot) -> list[Ink]:
    """Return the pen strokes of an ink annotation, one per line drawn.

    The rectangle of the annotation has a margin: a flat line in it looks 10
    points high. The points of the stroke give its real height.

    Example:
        a line struck out from (100, 100) to (200, 101) -> [Ink(Rect(100, 100, 200, 101), 1.3, (0, 0, 0))]
    """
    width, color = annot.border.get("width") or 0, tuple(annot.colors.get("stroke") or ())
    rects = [fitz.Rect(min(x for x, _ in line), min(y for _, y in line), max(x for x, _ in line), max(y for _, y in line))
             for line in annot.vertices or [] if line]
    return [Ink(rect, width, color) for rect in rects or [annot.rect]]


def _is_dark_pen(ink: Ink) -> bool:
    """Tell a pen from an eraser.

    Example:
        1.3 pt, dark blue -> True;  12 pt, white -> False
    """
    if len(ink.color) not in (1, 3):         # CMYK counts the other way round: 0 is white
        return False
    return ink.width <= MAX_PEN_WIDTH and sum(ink.color) / len(ink.color) <= MAX_LIGHTNESS


def _signature_places(page: fitz.Page) -> list[fitz.Rect]:
    """Return the areas around the lines of the page that ask for a signature.

    Such a line is short, or quotes the mention to write before signing.

    Example:
        "Bon pour accord :" at (330, 600) -> [Rect(290, 580, 600, 720)]
    """
    places = []
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if _MENTION.search(text) or (len(text) <= _PLACE_MAX_CHARS and _PLACE.search(text)):
                x0, y0, x1, y1 = line["bbox"]
                places.append(fitz.Rect(x0 - _LEFT, y0 - _ABOVE, x1 + _RIGHT, y1 + _BELOW))
    return places


def without_signatures(page: fitz.Page, inks: list[Ink]) -> list[Ink]:
    """Return the pen strokes that are not a signature in its place.

    The strokes of one place are judged together: the flat flourish under a
    name is part of the signature, alone it would strike a line out.

    Example:
        a stroke under "Bon pour accord" -> [];  the same over "1 840,00" -> [stroke]
    """
    if not inks:
        return []
    # One point wider: a perfectly flat stroke has an empty rectangle, which crosses nothing
    figures = [fitz.Rect(word[:4]) for word in page.get_text("words") if re.search(r"\d", word[4])]
    signatures = []
    for place in _signature_places(page):
        inside = [ink for ink in inks if place.contains(ink.rect)]
        if inside and all(_is_dark_pen(ink) and not any((ink.rect + (-1, -1, 1, 1)).intersects(f) for f in figures) for ink in inside) \
                and max(ink.rect.y1 for ink in inside) - min(ink.rect.y0 for ink in inside) >= MIN_HEIGHT:
            signatures += inside
    return [ink for ink in inks if ink not in signatures]
