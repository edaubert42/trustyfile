"""
A page written by two programs: some text comes from another one than the rest.

A page is drawn by one or several pieces of content. Each starts with a small
dictionary that gives its length and its compression:

    << /Length 812 /Filter /FlateDecode >>      written by one program
    << /Filter /FlateDecode /Length 812 >>      written by another

The order means nothing to a reader, and one program always writes the same one. An
editor or a script that types over a page adds its own piece and copies the others as
they were: the page then holds both orders.

Not proof: software also adds to finished pages, honestly. What it adds is put where there
is room, when a value typed again follows the lines and the columns of the page. So only
these texts count: in the margin column of the page, next to a text on the same line, an
amount on the same line as a text, under or above a text that starts or ends at the same
place, or an IBAN. And these say nothing:
- what is written above or below the text of the page, or in its margins: a page number,
  an envelope id, a letterhead;
- a letterhead drawn before the rest of the page;
- a tilted text;
- a line with a word of _STAMP_RE and the lines next to it, unless they hold an amount;
- pages of one file that differ from one another: merged files.

When the second program writes no such text, what it draws on the lines of the page is
looked at (see page_drawings).

Not seen: a page rewritten in one piece (erasing with PyMuPDF does it), an editor that
writes in the same order as the issuer's software, a text typed on a scan or longer than
the rest of the page.
"""

import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

import fitz

from src.models import Flag
from src.modules.shared.iban import extract_iban
from src.modules.structure.page_drawings import MAX_SHAPES, drawings, drawn_on_lines, union_box

logger = logging.getLogger(__name__)

MAX_PAGES = 50
MAX_PIECES = 1_000
# Texts read in one file, every page together: about one second.
MAX_SPANS = 20_000
# Texts and shapes of one file, before its shapes are read one by one.
MAX_DRAWN = 20_000
# The top and the bottom of the page, where software adds its numbers.
_MARGIN = 0.06
# In points: two texts on the same line or in the same column, and close to each other.
# Measured by typing on real documents: a wider reach adds stamps, not forged values.
_SAME, _CLOSE = 1.5, 30.0
_AMOUNT_RE = re.compile(r"\d[.,]\d\d(?!\d)")
# "12.12.2026", "12.12.26", "2026.12.12": their dots are not those of an amount.
_DOTTED_DATE_RE = re.compile(r"\b(?:\d{1,2}\.\d{1,2}\.(?:\d{4}|\d\d)|\d{4}\.\d{1,2}\.\d{1,2})\b")
# The lines of one stamp are this close.
_STAMP_HEIGHT = 40
_STAMP_RE = re.compile(
    r"\b(?:pay[ée]e?s?|paid|r[ée]gl[ée]e?s?|acquitt[ée]e?s?|encaiss[ée]e?s?|comptabilis[ée]e?s?|valid[ée]e?s?|"
    r"bon (?:[àa]|pour) (?:payer|paiement|accord)|re[çc]ue? le|received|approved|copie|copy|duplicat[ae]|annul[ée]e?s?|"
    r"cancell?ed|visa|imputation|virement effectu[ée]|conforme [àa] l.original|lu et approuv[ée]|"
    r"sign[ée]e? (?:[ée]lectroniquement )?(?:par|le|by)|signed|signature|page \d+)\b"
    r"|^\d{1,3} ?(?:/|sur|of) ?\d{1,3}$", re.IGNORECASE)


# A text and its box.
Line = tuple[str, tuple[float, float, float, float]]


class Span(NamedTuple):
    """A text drawn in one go, seen in the direction it is read.

    `level` is the height of its line, `start` and `end` its place on that line.
    """
    text: str
    bbox: tuple[int, int, int, int]
    direction: tuple[int, int]
    level: float
    start: float
    end: float
    size: float

    @property
    def place(self) -> tuple[float, float, float, float]:
        """Its box on the line, from the size of the letters: some fonts declare a huge height."""
        return self.start, self.level - 0.9 * self.size, self.end, self.level + 0.2 * self.size


def _runs(chars: Iterable[tuple], direction: tuple[int, int], size: float) -> Iterator[list[tuple]]:
    """The letters drawn in one go, cut at each new line and each new column.

    A program can draw a whole table in one go: its texts are then far apart.
    """
    dx, dy = direction
    run: list[tuple] = []
    level = end = 0.0
    for char in chars:
        (x, y), (x0, y0, x1, y1) = char[2:4]
        height, places = dx * y - dy * x, (dx * x0 + dy * y0, dx * x1 + dy * y1)
        if run and (abs(height - level) > 1 or abs(min(places) - end) > size):
            yield run
            run = []
        run.append(char)
        level, end = height, max(places)
    if run:
        yield run


def _spans(page: fitz.Page) -> Counter[Span]:
    """The texts a reader can see on the page. The text layer of a scan is not one."""
    found: Counter[Span] = Counter()
    for span in page.get_texttrace():
        # The second is the font of ticks and arrows, written "3" or "4" in the file.
        if span["type"] == 3 or "Dingbats" in span["font"]:
            continue
        dx, dy = direction = tuple(round(part) for part in span["dir"])
        # The box of a letter is as high as the letter is drawn. The size of the font can be scaled afterwards.
        x0, y0, x1, y1 = span["chars"][0][3]
        size = abs(dx * (y1 - y0) - dy * (x1 - x0))
        for run in _runs(span["chars"], direction, size):
            text = "".join([chr(char[0]) for char in run])
            if text.strip():
                whole = len(run) == len(span["chars"])
                bbox = span["bbox"] if whole else union_box(char[3] for char in run)
                x, y = run[0][2]
                ends = sorted((dx * bbox[0] + dy * bbox[1], dx * bbox[2] + dy * bbox[3]))
                found[Span(text, tuple(round(side) for side in bbox), direction, round(dx * y - dy * x, 1),
                           round(ends[0], 1), round(ends[1], 1), round(size, 1))] += 1
    return found


def _pieces(doc: fitz.Document, page: fitz.Page) -> dict[bool, list[int]]:
    """The compressed pieces of the page, by what they write first: the length, or not.

    Example:
        An invoice with a line typed over it -> {False: [5], True: [31]}.
    """
    found: dict[bool, list[int]] = {}
    for xref in page.get_contents()[:MAX_PIECES]:
        keys = doc.xref_get_keys(xref)
        if "Filter" in keys and "Length" in keys:
            found.setdefault(keys.index("Length") < keys.index("Filter"), []).append(xref)
    return found


def _without(path: str, number: int, pieces: list[int], read: Callable[[fitz.Page], Counter]) -> Counter:
    """What `read` finds on the page once these pieces are taken out."""
    with fitz.open(path) as doc:
        page = doc[number]
        rest = " ".join(f"{xref} 0 R" for xref in page.get_contents() if xref not in pieces)
        doc.xref_set_key(page.xref, "Contents", f"[{rest}]")
        return read(doc[number])


def _lines(spans: Iterable[Span]) -> list[tuple[str, list[Span]]]:
    """The spans of each line and their text, whose letters may be drawn one by one."""
    rows: list[list[Span]] = []
    for span in sorted(spans, key=lambda span: span.level):
        if not rows or span.level - rows[-1][-1].level > 2:
            rows.append([])
        rows[-1].append(span)
    lines = []
    for row in rows:
        row.sort(key=lambda span: span.start)
        text, end = "", 0.0
        for span in row:
            text += (" " if span.start - end > 1 else "") + span.text
            end = span.end
        # Letters the font gives no meaning to.
        lines.append((re.sub("\ufffd+", "…", " ".join(text.split())), row))
    return lines


def _has_amount(text: str) -> bool:
    """An amount is written in the text, dotted dates aside.

    Example:
        "Net payé : 1 200,00" -> True; "Reçu le 12.12.2026" -> False.
    """
    return bool(_AMOUNT_RE.search(_DOTTED_DATE_RE.sub(" ", text)))


def _follows(text: str, row: list[Span], kept: list[Span]) -> bool:
    """The line continues a line of the page, or starts or ends in one of its columns.

    Example:
        "14/12/2026" after "Date :", 1 200,00 under 850,00 -> True; a stamp in a free space -> False.
    """
    level, start, end = row[0].level, row[0].start, row[-1].end
    # Most lines of the page start there. The label of an amount can be far on its left.
    margin = Counter(round(span.start) for span in kept).most_common(1)[0][0]
    return abs(start - margin) <= _SAME or any(
        abs(span.level - level) <= _SAME
        and (_has_amount(text) or max(span.start - end, start - span.end) <= _CLOSE)
        or abs(span.level - level) <= _CLOSE and min(abs(span.start - start), abs(span.end - end)) <= _SAME
        for span in kept)


def _among_the_text(page: fitz.Page, kept: list[Span]) -> tuple[float, float]:
    """The first and the last level that are neither around the text of the page nor in its margins."""
    direction = kept[0].direction
    x0, y0, x1, y1 = page.rect * page.derotation_matrix
    edges = sorted((direction[0] * y - direction[1] * x for x, y in ((x0, y0), (x1, y1))))
    margin = _MARGIN * (edges[1] - edges[0])
    return (max(min(span.level for span in kept), edges[0] + margin) - 1,
            min(max(span.level for span in kept), edges[1] - margin) + 1)


def _added_lines(page: fitz.Page, added: Counter[Span], kept: list[Span]) -> list[Line]:
    """The added lines that follow the lines and the columns of the page."""
    top, bottom = _among_the_text(page, kept)

    def counts(text: str, row: list[Span]) -> bool:
        if not top <= row[0].level <= bottom or not re.search(r"\d|[^\W\d_]{2}|…", text):
            return False
        # "Net payé : 1 200,00" is a line of the page. "Bon pour accord" is not, nor the name under it.
        stamp = (any(abs(row[0].level - level) <= _STAMP_HEIGHT for level in stamps)
                 and not _has_amount(text))
        return bool(not stamp and _follows(text, row, kept) or extract_iban(text))

    lines = _lines(span for span in added if span.direction == kept[0].direction)
    stamps = [row[0].level for text, row in lines if _STAMP_RE.search(text)]
    return [(text, union_box(span.bbox for span in row)) for text, row in lines if counts(text, row)]


def _drawn_lines(page: fitz.Page, path: str, new: list[int], kept: list[Span]) -> list[Line]:
    """The lines of the page on which the second program draws."""
    top, bottom = _among_the_text(page, kept)
    ground = _without(path, page.number, new, drawings)
    drawn = drawings(page) - ground
    if len(drawn) > MAX_SHAPES:
        return []
    lines = [(text, [(span.text, span.place) for span in row])
             for text, row in _lines(kept) if top <= row[0].level <= bottom]
    return drawn_on_lines(drawn, list(ground), lines, kept[0].direction)


def _second_writer(doc: fitz.Document, path: str, number: int, every: Counter[Span],
                   pieces: dict[bool, list[int]]) -> tuple[list[int], Counter[Span], list[Span]] | None:
    """The pieces of the program that wrote the least, its texts, and the texts of the other one."""
    page = doc[number]
    parts = [(every - _without(path, number, xrefs, _spans), xrefs) for xrefs in pieces.values()]
    parts.sort(key=lambda part: sum(len(span.text) for span in part[0].elements()))
    (added, new), (_, old) = parts
    order = {xref: place for place, xref in enumerate(page.get_contents())}
    rest = every - added
    if not rest or max(map(order.get, new)) < min(map(order.get, old)):
        return None
    direction = Counter(span.direction for span in rest).most_common(1)[0][0]
    return new, added, [span for span in rest if span.direction == direction]


def _first_page(doc: fitz.Document, path: str) -> tuple[int, bool, list[Line]] | None:
    """The first page written by two programs, and what the second one wrote: drawings (True) or texts."""
    read = shapes = 0
    for number in range(min(len(doc), MAX_PAGES)):
        pieces = _pieces(doc, doc[number])
        if len(pieces) < 2:
            continue
        every = _spans(doc[number])
        read += every.total()
        if read > MAX_SPANS:
            return None
        if not (second := _second_writer(doc, path, number, every, pieces)):
            continue
        new, added, kept = second
        if lines := _added_lines(doc[number], added, kept):
            return number, False, lines
        if shapes <= MAX_DRAWN:
            # One shape can have a hundred thousand sides.
            page = doc[number]
            streams = {*page.get_contents(), *(form[0] for form in page.get_xobjects())}
            size = sum(len(doc.xref_stream(xref) or b"") for xref in streams)
            shapes += len(page.get_bboxlog()) + size // 16
        if shapes <= MAX_DRAWN and (lines := _drawn_lines(doc[number], path, new, kept)):
            return number, True, lines
    return None


def check_page_writers(pdf_path: str) -> list[Flag]:
    """STRUCT_PAGE_TWO_WRITERS: one flag, for the first page written by two programs.

    Example:
        An invoice whose IBAN was typed again with a script -> critical, details
        {"text": "FR76 3000 6000 ...", "instances": [{"page": 0, "bbox": (77, 511, 230, 523), "text": ...}]}.
    """
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass:
                return []
            found = _first_page(doc, pdf_path)
    except Exception:  # a broken file: the other checks say so
        logger.debug("page writers: %s could not be read", pdf_path, exc_info=True)
        return []
    if not found:
        return []
    number, drawn, lines = found
    text = " / ".join(dict.fromkeys(text for text, _ in lines))
    text = text if len(text) <= 100 else text[:99].rstrip() + "…"
    what = "a drawing on this line does" if drawn else "this text does"
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="STRUCT_PAGE_TWO_WRITERS",
        message=f"Two programs wrote page {number + 1}: {what} not come from the same one as the rest: {text}",
        details={"text": text, "drawn": drawn, "page_number": number + 1, "instances": [
            {"page": number, "text": text, "bbox": bbox} for text, bbox in lines[:20]]},
    )]
