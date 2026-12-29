"""A text that does not share the font object of the texts around it.

A program that lays a page out puts its fonts in the file, or at least their
description. An editor that has not the font of the page types the new name in
one of the standard fonts every reader is supposed to have (Helvetica, Times):
the file then holds the word "Helvetica" and nothing else.

Another editor puts its font in the file: a similar one, or its own copy of the font of
the page, and the eye sees nothing. That font writes the new text after all the rest, and
is numbered after all the rest: a program that starts a new font at the end of its page
(Word, InDesign) numbers it with the others.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import repeat, takewhile

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.font_names import extract_base_font_name, font_family
from src.modules.layout.chunks import MAX_CHUNKS, SAID, upright_pages
from src.modules.run_checks import finding
from src.modules.text_operators import INVISIBLE, copy_of_each_character, text_operations

CODE = "LAYOUT_VALUE_APART"
STANDARD = {"helvetica", "times", "courier", "arial"}       # the families an editor falls back to
MAX_USES = 12               # texts in such a family, or at the end of the page: more, and the program chose it
MAX_CHARACTERS = 50_000     # of one page
MAX_OBJECTS = 5_000         # read to know where the fonts of a page end in the file
MIN_LENGTH = 3              # letters and digits: not a bullet, nor a currency
SAME_SIZE = 0.15            # points
SAME_LINE = 1.2             # points between two baselines
SAME_EDGE = 1.6             # points between two left, or two right, edges
WORD_GAP = 0.6              # of the size: more, and it is another text
BLANK = 0.15                # of the size: less, and two letters are of one word
NEXT_WORD = 1.2             # of the size, between two fonts of one sentence
NEXT_ROW = 3.0              # of the size, between two rows of a column or of an address
_REFERENCE = re.compile(r"(\d{1,10}) \d+ R\b")
_BOLD, _ITALIC, _FIXED_PITCH = 16, 2, 8         # flags of MuPDF
_FIXED_PITCH_NAME = re.compile(r"letter ?gothic|cour|mono(?!type)|consol|typewriter", re.I)      # not all of them say it
# A quantity, an amount, a date. "*+" never gives back what it read: a long number is read once.
_CELL = re.compile(r"[\s.,/€$£%+-]*+\d[\d\s.,/€$£%+-]*+(?:EUR|USD|GBP|CHF)?")
# Printed afterwards by those who file the document
_STAMP = re.compile(r"\b(?:duplicat[ae]?|copie|copy|page \d|bon pour|comptabilis)", re.I)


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
    copy: int = 0                           # object number of the font, when it was asked for


def _look(font: str, flags: int) -> tuple[bool, bool, bool]:
    """Bold, italic, fixed pitch.

    Example:
        >>> _look("LetterGothic,Bold", 0)
        (True, False, True)
    """
    return (bool(flags & _BOLD) or "bold" in font.lower(), bool(flags & _ITALIC),
            bool(flags & _FIXED_PITCH or _FIXED_PITCH_NAME.search(font)))


def _texts(page: fitz.Page, spans: list[dict], copies: Iterable[int] = repeat(0)) -> list[_Text]:
    """The visible horizontal texts of a page, letter by letter: MuPDF gives several lines, or half a word, in one piece.

    Nothing for a page of more than MAX_CHARACTERS. `copies` has the font of each letter of
    `spans`: a text is in one copy, and the letters without one are left out.

    Example:
        "Banc " and "en hêtre" drawn one after the other in Arial 10 -> one text
    """
    if sum(len(span["chars"]) for span in spans) > MAX_CHARACTERS:
        return []
    fields = [tuple(widget.rect) for widget in page.widgets()]
    texts: list[_Text] = []
    copies = iter(copies)
    for span in spans:
        letters = list(zip(span["chars"], copies))
        x, y = span["chars"][0][2]
        if (span["type"] == 3 or abs(span["dir"][0] - 1) > 0.01
                or any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in fields)):
            continue
        font, size, look, last = extract_base_font_name(span["font"])[0], span["size"], _look(span["font"], span["flags"]), texts[-1] if texts else None
        for (code, _glyph, (left, base), box), copy in letters:
            if chr(code).isspace():
                continue
            gap = left - last.right if last else 0
            if (last and (last.font, last.look, last.copy) == (font, look, copy) and abs(last.base - base) < 1
                    and abs(last.size - size) < SAME_SIZE and -1 < gap < WORD_GAP * size):
                last.text += (" " if gap > BLANK * size else "") + chr(code)
                last.right = box[2]
            else:
                last = _Text(chr(code), left, box[2], base, size, font, look, copy)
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
                    or -1 < before < NEXT_WORD * text.size and " " in other.text[:-1] and re.match(r"[a-zà-ÿ,(]", other.text[-1])
                    or -1 < after < NEXT_WORD * text.size and re.match(r"[a-zà-ÿ,.;)]", other.text))
    aligned = min(abs(other.left - text.left), abs(other.right - text.right)) < SAME_EDGE
    return aligned and abs(other.base - text.base) < NEXT_ROW * text.size


def _may_be_retyped(text: _Text, others: list[_Text]) -> bool:
    """True for a text of some length, not a label nor a stamp, with one of `others` in the same role."""
    return (len(re.findall(r"[^\W_]", text.text)) >= MIN_LENGTH and not text.text.endswith(":") and not SAID.search(text.text) and not _STAMP.search(text.text)
            and any(_same_role(text, other) for other in others))


def check_font_not_in_file(doc: fitz.Document) -> Flag | None:
    """kind "font": one text in a font the file only names, its neighbours in one it describes.

    A server that fills in a template, or a program with two fonts, does the same: it asks
    for a check and weighs nothing (scoring.WEIGHTLESS_KINDS).

    Example:
        an address in Roboto whose first line, the name, is in Helvetica
    """
    read = [(page, named, _texts(page, page.get_texttrace()[:MAX_CHUNKS])) for page in upright_pages(doc) if (named := _named_only(page))]
    uses = Counter(font_family(text.font) for _page, named, texts in read for text in texts if text.font in named)
    for page, named, texts in read:
        others = [text for text in texts if text.font not in named and re.search(r"\w", text.text)]
        for text in texts:
            if text.font in named and uses[font_family(text.font)] <= MAX_USES and _may_be_retyped(text, others):
                return replace(finding(CODE, "font", text.text, page.number), severity="medium")
    return None


def _parts(fonts: list[int]) -> list[int]:
    """For each letter, the part of the page it is in: a part starts where no font used so far is used again.

    Example:
        >>> _parts([5, 6, 5, 8, 8, 9])
        [0, 0, 0, 1, 1, 2]
    """
    last = {font: place for place, font in enumerate(fonts)}
    parts, part, end = [], 0, 0
    for place, font in enumerate(fonts):
        if place > end:
            part += 1
        end = max(end, last[font])
        parts.append(part)
    return parts


def _cuts_a_word(text: _Text, other: _Text) -> bool:
    """True when one goes on where the other stops: a program changed copy in the middle of a word.

    Example:
        "l'I" and "nstitut" side by side, without a blank -> True
    """
    first, second = sorted((text, other), key=lambda piece: piece.left)
    return (abs(first.base - second.base) < SAME_LINE and abs(second.left - first.right) < BLANK * text.size
            and first.text[-1].isalnum() and second.text[0].isalnum())


def _drawn_once(spans: list[dict]) -> list[dict]:
    """The visible pieces of text, each once: MuPDF gives twice what is filled, then outlined to look bold."""
    filled, outlined = 0, 1
    return [span for before, span in zip([None, *spans], spans) if span["type"] != INVISIBLE
            and not (before and (before["type"], span["type"]) == (filled, outlined)
                     and [char[:3] for char in before["chars"]] == [char[:3] for char in span["chars"]])]


def _last_object(doc: fitz.Document, fonts: set[int]) -> int:
    """The highest number among these fonts and what they need: description, widths, file.

    Example:
        fonts 5 and 9, the description of 5 is object 12 and its file object 13 -> 13
    """
    seen, todo = set(fonts), list(fonts)
    while todo and len(seen) < MAX_OBJECTS:
        for number in map(int, _REFERENCE.findall(doc.xref_object(todo.pop(), compressed=True))):
            if number not in seen and 0 < number < doc.xref_length():
                seen.add(number)
                todo.append(number)
    return max(seen)


def check_added_font(doc: fitz.Document) -> Flag | None:
    """kind "added": a few texts at the end of the page, in a font added to the file after its other fonts.

    A server that fills in a template does the same. It often writes after a label on the same
    line, or writes a lot, and one that adds a title, a date or a number writes on the first or the
    last line of the page, or outside: none of these count. A value put under its label by a server is reported all the same, so
    this asks for a check and weighs nothing either.

    Not seen: a text written before the end of the page, or in a font object of the page; a file
    whose objects were numbered again afterwards.

    Example:
        a table in Calibri, and the name of one product in Arial or in another Calibri, written last
    """
    for page in upright_pages(doc):
        operations = text_operations(doc, page)
        if not operations or not _parts([operation.font for operation in operations])[-1]:
            continue                                    # most pages stop here
        spans = _drawn_once(page.get_texttrace())
        fonts = list(takewhile(bool, copy_of_each_character(page, spans, operations)))     # then the form fields
        part = dict(zip(fonts, _parts(fonts)))          # a font is in one part only
        texts = _texts(page, spans, fonts)
        for end in sorted({part[text.copy] for text in texts}, reverse=True):       # the last part, the last two...
            last = [text for text in texts if part[text.copy] >= end]
            if len(last) > MAX_USES:
                break
            before = [text for text in texts if part[text.copy] < end and re.search(r"\w", text.text)]
            if not before or min(text.copy for text in last) < _last_object(doc, {text.copy for text in before}):
                continue
            top, bottom = min(text.base for text in before), max(text.base for text in before)
            for text in last:
                if (top + SAME_LINE < text.base < bottom - SAME_LINE and _may_be_retyped(text, before)
                        and not any(_cuts_a_word(text, other) for other in before)):
                    return replace(finding(CODE, "added", text.text, page.number), severity="medium")
    return None


def check_retyped(doc: fitz.Document) -> Flag | None:
    """One finding at most: a font the file only names is often added last too."""
    return check_font_not_in_file(doc) or check_added_font(doc)


CHECKS = (check_retyped,)
