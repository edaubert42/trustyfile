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

Not seen: a page rewritten in one piece (erasing with PyMuPDF does it), an editor that
writes in the same order as the issuer's software, a text typed on a scan or longer than
the rest of the page, and what is drawn without any text (a cover, a line, an image).
"""

import logging
import re
from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

import fitz

from src.models import Flag
from src.modules.iban import extract_iban

logger = logging.getLogger(__name__)

MAX_PAGES = 50
MAX_PIECES = 1_000
# Texts read in one file, every page together: about one second.
MAX_SPANS = 30_000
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


def _span(text: str, bbox: tuple[float, ...], direction: tuple[float, float], origin: tuple[float, float]) -> Span:
    dx, dy = (round(part) for part in direction)
    x0, y0, x1, y1 = bbox
    ends = sorted((dx * x0 + dy * y0, dx * x1 + dy * y1))
    return Span(text, tuple(round(side) for side in bbox), (dx, dy),
                round(dx * origin[1] - dy * origin[0], 1), round(ends[0], 1), round(ends[1], 1))


def _spans(page: fitz.Page) -> Counter[Span]:
    """The texts a reader can see on the page. The text layer of a scan is not one."""
    return Counter(
        _span(text, span["bbox"], span["dir"], span["chars"][0][2])
        for span in page.get_texttrace() if span["type"] != 3
        if (text := "".join(chr(char[0]) for char in span["chars"])).strip())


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


def _written_by(path: str, number: int, pieces: list[int], every: Counter[Span]) -> Counter[Span]:
    """What disappears from the page without these pieces."""
    with fitz.open(path) as doc:
        page = doc[number]
        rest = " ".join(f"{xref} 0 R" for xref in page.get_contents() if xref not in pieces)
        doc.xref_set_key(page.xref, "Contents", f"[{rest}]")
        return every - _spans(doc[number])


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


def _added_lines(page: fitz.Page, added: Counter[Span], rest: Counter[Span]) -> list[tuple[str, list[Span]]]:
    """The added lines that follow the lines and the columns of the page."""
    direction = Counter(span.direction for span in rest).most_common(1)[0][0]
    kept = [span for span in rest if span.direction == direction]
    x0, y0, x1, y1 = page.rect * page.derotation_matrix
    edges = sorted(_span("", (x, y, x, y), direction, (x, y)).level for x, y in ((x0, y0), (x1, y1)))
    margin = _MARGIN * (edges[1] - edges[0])
    top = max(min(span.level for span in kept), edges[0] + margin) - 1
    bottom = min(max(span.level for span in kept), edges[1] - margin) + 1

    def counts(text: str, row: list[Span]) -> bool:
        if not top <= row[0].level <= bottom or not re.search(r"\d|[^\W\d_]{2}|…", text):
            return False
        # "Net payé : 1 200,00" is a line of the page. "Bon pour accord" is not, nor the name under it.
        stamp = (any(abs(row[0].level - level) <= _STAMP_HEIGHT for level in stamps)
                 and not _has_amount(text))
        return bool(not stamp and _follows(text, row, kept) or extract_iban(text))

    lines = _lines(span for span in added if span.direction == direction)
    stamps = [row[0].level for text, row in lines if _STAMP_RE.search(text)]
    return [(text, row) for text, row in lines if counts(text, row)]


def _second_writer(doc: fitz.Document, path: str, number: int, every: Counter[Span],
                   pieces: dict[bool, list[int]]) -> list[tuple[str, list[Span]]]:
    """The lines of the page that another program wrote."""
    parts = [(_written_by(path, number, xrefs, every), xrefs) for xrefs in pieces.values()]
    parts.sort(key=lambda part: sum(len(span.text) for span in part[0].elements()))
    (added, new), (_, old) = parts
    order = {xref: place for place, xref in enumerate(doc[number].get_contents())}
    rest = every - added
    if not added or not rest or max(map(order.get, new)) < min(map(order.get, old)):
        return []
    return _added_lines(doc[number], added, rest)


def _first_page(doc: fitz.Document, path: str) -> tuple[int, list[tuple[str, list[Span]]]] | None:
    """The first page written by two programs, and the lines of the second one."""
    read = 0
    for number in range(min(len(doc), MAX_PAGES)):
        pieces = _pieces(doc, doc[number])
        if len(pieces) < 2:
            continue
        every = _spans(doc[number])
        read += every.total()
        if read > MAX_SPANS:
            return None
        if lines := _second_writer(doc, path, number, every, pieces):
            return number, lines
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
    number, lines = found
    text = " / ".join(text for text, _ in lines)
    text = text if len(text) <= 100 else text[:99].rstrip() + "…"
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="STRUCT_PAGE_TWO_WRITERS",
        message=f"Two programs wrote page {number + 1}: this text does not come from the same one as the rest: {text}",
        details={"text": text, "page_number": number + 1, "instances": [
            {"page": number, "text": text, "bbox": tuple(
                side(values) for side, values in zip((min, min, max, max), zip(*(span.bbox for span in row))))}
            for text, row in lines[:20]]},
    )]
