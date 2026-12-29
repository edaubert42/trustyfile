"""A text in a font the file only names, among texts whose font it describes.

A program that lays a page out puts its fonts in the file, or at least their
description. An editor that has not the font of the page types the new name in
one of the standard fonts every reader is supposed to have (Helvetica, Times):
the file then holds the word "Helvetica" and nothing else.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.font_names import extract_base_font_name, font_family
from src.modules.layout.chunks import MAX_CHUNKS, SAID, upright_pages
from src.modules.run_checks import finding

CODE = "LAYOUT_VALUE_APART"
STANDARD = {"helvetica", "times", "courier", "arial"}       # the families an editor falls back to
MAX_USES = 12               # texts in such a family: more, and the program chose it
MAX_CHARACTERS = 50_000     # of one page
MIN_LENGTH = 3              # letters and digits: not a bullet, nor a currency
SAME_SIZE = 0.15            # points
SAME_LINE = 1.2             # points between two baselines
SAME_EDGE = 1.6             # points between two left, or two right, edges
WORD_GAP = 0.6              # of the size: more, and it is another text
NEXT_WORD = 1.2             # of the size, between two fonts of one sentence
NEXT_ROW = 3.0              # of the size, between two rows of a column or of an address
_BOLD, _ITALIC, _FIXED_PITCH = 16, 2, 8         # flags of MuPDF
_FIXED_PITCH_NAME = re.compile(r"letter ?gothic|cour|mono(?!type)|consol|typewriter", re.I)      # not all of them say it
_CELL = re.compile(r"[\d\s.,/€$£%+-]*\d[\d\s.,/€$£%+-]*(?:EUR|USD|GBP|CHF)?")      # a quantity, an amount, a date
# Printed afterwards by those who file the document
_STAMP = re.compile(r"\b(?:duplicat[ae]?|copie|copy|page \d)", re.I)


@dataclass
class _Text:
    """One text of the page, in one font."""
    text: str
    left: float
    right: float
    base: float
    size: float
    font: str
    look: tuple[bool, bool, bool]           # bold, italic, fixed pitch


def _look(font: str, flags: int) -> tuple[bool, bool, bool]:
    """Bold, italic, fixed pitch.

    Example:
        >>> _look("LetterGothic,Bold", 0)
        (True, False, True)
    """
    return (bool(flags & _BOLD) or "bold" in font.lower(), bool(flags & _ITALIC),
            bool(flags & _FIXED_PITCH or _FIXED_PITCH_NAME.search(font)))


def _texts(page: fitz.Page) -> list[_Text]:
    """The visible horizontal texts of a page, letter by letter: MuPDF gives several lines, or half a word, in one piece.

    Nothing for a page of more than MAX_CHARACTERS.

    Example:
        "Banc " and "en hêtre" drawn one after the other in Arial 10 -> one text
    """
    spans = page.get_texttrace()[:MAX_CHUNKS]
    if sum(len(span["chars"]) for span in spans) > MAX_CHARACTERS:
        return []
    fields = [tuple(widget.rect) for widget in page.widgets()]
    texts: list[_Text] = []
    for span in spans:
        x, y = span["chars"][0][2]
        if (span["type"] == 3 or abs(span["dir"][0] - 1) > 0.01
                or any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in fields)):
            continue
        font, size, look, last = extract_base_font_name(span["font"])[0], span["size"], _look(span["font"], span["flags"]), texts[-1] if texts else None
        for code, _glyph, (left, base), box in span["chars"]:
            if chr(code).isspace():
                continue
            gap = left - last.right if last else 0
            if (last and (last.font, last.look) == (font, look) and abs(last.base - base) < 1
                    and abs(last.size - size) < SAME_SIZE and -1 < gap < WORD_GAP * size):
                last.text += (" " if gap > 0.15 * size else "") + chr(code)
                last.right = box[2]
            else:
                last = _Text(chr(code), left, box[2], base, size, font, look)
                texts.append(last)
    return texts


def _named_only(page: fitz.Page) -> set[str]:
    """The standard fonts of a page the file only names, without any description.

    The value of a form field, once the form is flattened, is honestly in such a font.

    Example:
        Roboto in the file, "Helvetica" just named -> {"Helvetica"}
    """
    doc, fields = page.parent, {}           # number of an object -> whether it draws a form field
    named, described = set(), set()
    for xref, _ext, kind, name, _ref, _encoding, user in page.get_fonts(full=True):
        only_named = kind in ("Type1", "TrueType") and font_family(name) in STANDARD and doc.xref_get_key(xref, "FontDescriptor")[0] == "null"
        if only_named and user:
            if user not in fields:
                fields[user] = b"/Tx BMC" in (doc.xref_stream(user) or b"")
            only_named = not fields[user]
        (named if only_named else described).add(extract_base_font_name(name)[0])
    return named - described


def _same_role(text: _Text, other: _Text) -> bool:
    """True when both are rows of a column, cells of a row, or parts of a sentence, of the same look.

    A label is not enough: a server that fills in a template prints "Client :" in
    one font and every name in another.

    Examples:
        "Banc en hêtre" above "Tabouret haut", same left edge -> True
        "Banc en hêtre" and "317,40" on one row -> True
        "Camille Renaudin" after "Client :", or after "Madame" -> False
    """
    if other.look != text.look or abs(other.size - text.size) >= SAME_SIZE:
        return False
    if abs(other.base - text.base) < SAME_LINE:
        before, after = text.left - other.right, other.left - text.right
        return bool(_CELL.fullmatch(other.text)
                    or -1 < before < NEXT_WORD * text.size and re.search(r" .*[a-zà-ÿ,(]$", other.text)
                    or -1 < after < NEXT_WORD * text.size and re.match(r"[a-zà-ÿ,.;)]", other.text))
    aligned = min(abs(other.left - text.left), abs(other.right - text.right)) < SAME_EDGE
    return aligned and abs(other.base - text.base) < NEXT_ROW * text.size


def check_font_not_in_file(doc: fitz.Document) -> Flag | None:
    """kind "font": one text in a font the file only names, its neighbours in one it describes.

    A server that fills in a template, or a program with two fonts, does the same: it asks
    for a check and weighs nothing (scoring.WEIGHTLESS_KINDS).

    Example:
        an address in Roboto whose first line, the name, is in Helvetica
    """
    read = [(page, named, _texts(page)) for page in upright_pages(doc) if (named := _named_only(page))]
    uses = Counter(font_family(text.font) for _page, named, texts in read for text in texts if text.font in named)
    for page, named, texts in read:
        others = [text for text in texts if text.font not in named and re.search(r"\w", text.text)]
        for text in texts:
            if (text.font in named and uses[font_family(text.font)] <= MAX_USES and len(re.findall(r"[^\W_]", text.text)) >= MIN_LENGTH
                    and not SAID.search(text.text) and not _STAMP.search(text.text)
                    and any(_same_role(text, other) for other in others)):
                return replace(finding(CODE, "font", text.text, page.number), severity="medium")
    return None


CHECKS = (check_font_not_in_file,)
