"""
Texts of a page that a clip hides entirely.

A layout program can place an old PDF in a frame and crop it: its text stays in the
page and nobody sees it. A text trace lists it like any other, while the text MuPDF
extracts leaves it out.

This says that a text is hidden, not that it is harmless: hiding a value this way
before typing another one over it is also a forgery.
"""

import fitz  # PyMuPDF

# /ActualText says what to read, not what is drawn: a page could use it to pass a
# text for a hidden one.
_FLAGS = fitz.TEXT_MEDIABOX_CLIP | fitz.TEXT_PRESERVE_WHITESPACE | fitz.mupdf.FZ_STEXT_IGNORE_ACTUALTEXT


class ShownText:
    """The characters of a page that are not clipped away, and their place.

    Example:
        shown = ShownText(page)
        [span for span in page.get_texttrace() if not any(char in shown for char in span["chars"])]
        # the texts nobody sees because of a clip
    """

    def __init__(self, page: "fitz.Page") -> None:
        self._places = {(char["c"], round(10 * char["origin"][0]), round(10 * char["origin"][1]))
                        for block in page.get_text("rawdict", flags=_FLAGS)["blocks"]
                        for line in block.get("lines", []) for span in line["spans"]
                        for char in span["chars"]}

    def __contains__(self, char: tuple) -> bool:
        """`char`: (code, glyph, origin, bbox), as in the "chars" of a text trace."""
        x, y = round(10 * char[2][0]), round(10 * char[2][1])           # a tenth of a point
        return any((chr(char[0]), x + dx, y + dy) in self._places for dx in (-1, 0, 1) for dy in (-1, 0, 1))
