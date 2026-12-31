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

import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache
from itertools import repeat, takewhile

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.font_names import extract_base_font_name, font_family
from src.modules.layout.chunks import MAX_CHUNKS, SAID, upright_pages
from src.modules.shared.run_checks import finding
from src.modules.shared.text_operators import INVISIBLE, copy_of_each_character, text_operations

logger = logging.getLogger(__name__)

CODE = "LAYOUT_VALUE_APART"
STANDARD = {"helvetica", "times", "courier", "arial"}       # the families an editor falls back to
MAX_USES = 12               # texts in such a family, or at the end of the page: more, and the program chose it
MAX_CHARACTERS = 50_000     # of one page
MAX_OBJECTS = 5_000         # read to know where the fonts of a page end in the file
MIN_LENGTH = 3              # letters and digits: not a bullet, nor a currency
MAX_LENGTH = 60             # characters: a name, a date, a product. Longer, and it is a note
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
# With its cents: not a date, a page nor a reference
_AMOUNT = re.compile(r"(?!\d\d?\.\d\d?\.\d\d$)[-+(€$£ ]*+\d[\d ., ']*[.,]\d\d(?:[ )€$£+-]|EUR|USD|GBP|CHF)*")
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


def _field_fonts(page: fitz.Page) -> set[int]:
    """The fonts that draw the value of a form field: once the form is flattened, they are honestly apart."""
    fonts = page.get_fonts(full=True)
    fields = {form for form in {font[-1] for font in fonts} - {0} if b"/Tx BMC" in (page.parent.xref_stream(form) or b"")}
    return {font[0] for font in fonts if font[-1] in fields}


def _named_only(page: fitz.Page) -> set[str]:
    """The standard fonts of a page the file only names, without any description.

    Example:
        Roboto in the file, "Helvetica" just named -> {"Helvetica"}
    """
    names = {xref: (kind, name) for xref, _ext, kind, name, *_ in page.get_fonts(full=True)}
    named = {xref for xref, (kind, name) in names.items() if kind in ("Type1", "TrueType") and font_family(name) in STANDARD
             and page.parent.xref_get_key(xref, "FontDescriptor")[0] == "null"}
    if named:
        named -= _field_fonts(page)
    described = {extract_base_font_name(name)[0] for xref, (_kind, name) in names.items() if xref not in named}
    return {extract_base_font_name(names[xref][1])[0] for xref in named} - described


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
    return (len(text.text) <= MAX_LENGTH and len(re.findall(r"[^\W_]", text.text)) >= MIN_LENGTH and not text.text.endswith(":")
            and not SAID.search(text.text) and not _STAMP.search(text.text)
            and any(_same_role(text, other) for other in others))


def _listed(texts: Iterable[str]) -> list[str]:
    """Each text once; none when they are many or long: a finding that lists none is not excused.

    Example:
        >>> _listed(["Mme Durand", "14/11/2026", "Mme Durand"])
        ['Mme Durand', '14/11/2026']
    """
    texts = list(dict.fromkeys(texts))
    return [] if len(texts) > MAX_USES or any(len(text) > MAX_LENGTH for text in texts) else texts


def _retyped(kind: str, found: _Text, page: int, written: list[_Text]) -> Flag:
    """The finding quotes one text. `written`: all those that may be of the same hand, on every page (_listed).

    twod_doc/signed_text.py reads them: a signed name says nothing of the amount written beside it.
    """
    flag = finding(CODE, kind, found.text, page)
    return replace(flag, severity="medium", details={**flag.details, "written": _listed(text.text for text in written)})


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
                written = [text for _page, named, texts in read for text in texts
                           if text.font in named and uses[font_family(text.font)] <= MAX_USES]
                return _retyped("font", text, page.number, written)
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


def _references(doc: fitz.Document) -> Callable[[int], set[int]]:
    """Reads the objects named by an object, each once: a hostile one can name 200 000 of them."""
    length = doc.xref_length()
    return cache(lambda number: {found for found in map(int, set(_REFERENCE.findall(doc.xref_object(number, compressed=True))))
                                 if 0 < found < length})


def _last_object(references: Callable[[int], set[int]], fonts: set[int]) -> int:
    """The highest number among these fonts and what they need: description, widths, file.

    Example:
        fonts 5 and 9, the description of 5 is object 12 and its file object 13 -> 13
    """
    seen, todo = set(fonts), list(fonts)
    while todo and len(seen) < MAX_OBJECTS:
        new = references(todo.pop()) - seen
        seen |= new
        todo += new
    return max(seen)


def _inside_the_page(text: _Text, before: list[_Text]) -> bool:
    """True unless it is on the first or the last line, or outside. A line with a number is a row: the total may be the last one.

    Example:
        ", le 3 mars 2026" after the last words of the page -> False
        "4 447,20" after "Total à payer", at the end of the page -> True
    """
    bases = [other.base for other in before]
    return min(bases) + SAME_LINE < text.base < max(bases) - SAME_LINE or any(
        abs(other.base - text.base) < SAME_LINE and (_CELL.fullmatch(text.text) or _CELL.fullmatch(other.text)) for other in before)


def _same_column(text: _Text, other: _Text) -> bool:
    """True for the same look and size, and the same left or right edge."""
    return (other.look == text.look and abs(other.size - text.size) < SAME_SIZE
            and min(abs(other.left - text.left), abs(other.right - text.right)) < SAME_EDGE)


def _added_row(last: list[_Text], before: list[_Text]) -> _Text | None:
    """The label of a row added to a table, wherever it is, or its amount when only numbers were written.

    Its amount stands under two others, and another of its texts under a text of their rows: a
    footer with a date and "1 / 3" has no amount, a table with its titles alone has no row.
    A line that says it was paid or received, or a stamp of the books, is written afterwards: not a row.

    Example:
        "Banc en hêtre", "1", "317,40" on one line, under two rows of that table -> "Banc en hêtre"
    """
    for amount in last:
        above = [text for text in before if text.base < amount.base and _AMOUNT.fullmatch(text.text)
                 and _same_column(amount, text)] if _AMOUNT.fullmatch(amount.text) else []
        if len(above) < 2:
            continue
        line = [text for text in last if text is not amount and abs(text.base - amount.base) < SAME_LINE]
        if any(SAID.match(text.text) or _STAMP.search(text.text) for text in line):      # "Virement reçu" is a row
            continue
        rows = {round(text.base) + step for text in above for step in (-1, 0, 1)}
        beside = [text for text in before if round(text.base) in rows and not _same_column(amount, text)]
        if any(_same_column(text, other) for text in line for other in beside):
            return next((text for text in line if not _CELL.fullmatch(text.text)), amount)
    return None


def check_added_font(doc: fitz.Document) -> Flag | None:
    """kind "added": a few texts at the end of the page, in a font added to the file after its other fonts.

    A server that fills in a template does the same. It often writes after a label on the same
    line, or writes a lot, and one that adds a title, a date or a number writes on the first or the
    last line of the page, or outside: none of these count. A value put under its label by a server
    is reported all the same, so this asks for a check and weighs nothing either. A row added
    to a table counts wherever it is.

    Not seen: a text written before the end of the page, or in a font object of the page; a file
    whose objects were numbered again afterwards.

    Example:
        a table in Calibri, and the name of one product in Arial or in another Calibri, written last
    """
    references = _references(doc)
    first, written = None, {}       # the text quoted and its page; every text written at the end of a page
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
            if not before or min(text.copy for text in last) < _last_object(references, {text.copy for text in before}):
                continue
            fields = _field_fonts(page)
            found = _added_row([text for text in last if text.copy not in fields], before) or next(
                (text for text in last if text.copy not in fields and _inside_the_page(text, before)
                 and _may_be_retyped(text, before) and not any(_cuts_a_word(text, other) for other in before)), None)
            if found:       # go on: another text may be in an earlier part, or on another page
                first = first or (found, page.number)
                written.update({(page.number, text.left, text.base): text for text in last})
    return _retyped("added", *first, list(written.values())) if first else None


def check_retyped(doc: fitz.Document) -> Flag | None:
    """One finding at most: a font the file only names is often added last too.

    It lists the texts of both checks: a signed name seen by one says nothing of a date seen by the other.

    Example:
        a name in a font only named, a date in a font added last -> "font", written: the name and the date
    """
    named = check_font_not_in_file(doc)
    if not named:
        return check_added_font(doc)
    try:
        added = check_added_font(doc)
    except Exception as exc:        # keep the first finding, with nothing to excuse it
        logger.warning("layout: check_added_font failed: %s", exc)
        return replace(named, details={**named.details, "written": []})
    if not added:
        return named
    ours, theirs = named.details["written"], added.details["written"]
    written = _listed(ours + theirs) if ours and theirs else []
    return replace(named, details={**named.details, "written": written})


CHECKS = (check_retyped,)
