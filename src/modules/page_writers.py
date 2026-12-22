"""
A page written by two programs: some text comes from another one than the rest.

A page is drawn by one or several pieces of content. Each starts with a small
dictionary that gives its length and its compression:

    << /Length 812 /Filter /FlateDecode >>      written by one program
    << /Filter /FlateDecode /Length 812 >>      written by another

The order means nothing to a reader, and one program always writes the same one. An
editor or a script that types over a page adds its own piece and copies the others as
they were: the page then holds both orders.

Not proof: software also adds to finished pages, honestly. So these say nothing:
- what is written above or below the text of the page, or in its margins: a page number,
  an envelope id, a letterhead;
- a letterhead drawn before the rest of the page;
- a stamp: a tilted text, or a line with a word of _STAMP_RE and the lines next to it;
- pages of one file that differ from one another: merged files.

Not seen: a page rewritten in one piece, an editor that writes in the same order as the
issuer's software, a text typed on a scan, and what is drawn without any text (a cover,
a line, an image).
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass

import fitz

from src.models import Flag
from src.modules.iban import extract_iban

logger = logging.getLogger(__name__)

MAX_PAGES = 50
MAX_PIECES = 1_000
# The top and the bottom of the page, where software adds its numbers.
_MARGIN = 0.06
# The lines of one stamp are this close, in points.
_STAMP_HEIGHT = 40
_STAMP_RE = re.compile(
    r"\b(?:pay[ée]e?s?|paid|r[ée]gl[ée]e?s?|acquitt[ée]e?s?|encaiss[ée]e?s?|comptabilis[ée]e?s?|bon [àa] payer|re[çc]ue? le|"
    r"received|copie|copy|duplicat[ae]|annul[ée]e?s?|cancell?ed|bon pour accord|lu et approuv[ée]|sign[ée]e? (?:par|le|by)|"
    r"signed|signature|page \d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Span:
    """A text drawn in one go. `level` is its height on the page, along the lines."""
    text: str
    bbox: tuple[int, int, int, int]
    direction: tuple[int, int]

    @property
    def level(self) -> float:
        (dx, dy), (x0, y0, x1, y1) = self.direction, self.bbox
        return (dx * (y0 + y1) - dy * (x0 + x1)) / 2


def _spans(page: fitz.Page) -> Counter[Span]:
    """The texts a reader can see on the page. The text layer of a scan is not one."""
    return Counter(
        Span(text, tuple(round(side) for side in span["bbox"]), tuple(round(part) for part in span["dir"]))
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


def _text(row: list[Span]) -> str:
    """The text of one line, whose letters may be drawn one by one."""
    text, right = "", 0
    for span in sorted(row, key=lambda span: span.bbox):
        text += (" " if span.bbox[0] - right > 1 else "") + span.text
        right = span.bbox[2]
    # Letters the font gives no meaning to.
    return re.sub("\ufffd+", "…", " ".join(text.split()))


def _lines(spans: Counter[Span]) -> list[tuple[str, list[Span]]]:
    """The spans of one height, and their text."""
    rows: dict[int, list[Span]] = {}
    for span in sorted(spans, key=lambda span: (span.level, span.bbox)):
        near = next((level for level in rows if abs(level - span.level) <= 3), round(span.level))
        rows.setdefault(near, []).append(span)
    return [(_text(row), row) for row in rows.values()]


def _added_lines(page: fitz.Page, added: Counter[Span], rest: Counter[Span]) -> list[tuple[str, list[Span]]]:
    """The added lines that are among the text of the page, and are not a stamp."""
    direction = Counter(span.direction for span in rest.elements()).most_common(1)[0][0]
    levels = [span.level for span in rest if span.direction == direction]
    corners = [Span("", (x, y, x, y), direction).level for x, y in (page.rect.tl, page.rect.br)]
    margin = _MARGIN * abs(corners[1] - corners[0])
    top, bottom = max(min(levels), min(corners) + margin), min(max(levels), max(corners) - margin)
    lines = _lines(Counter({span: n for span, n in added.items() if span.direction == direction}))
    stamps = [row[0].level for text, row in lines if _STAMP_RE.search(text)]
    return [
        (text, row) for text, row in lines
        if top <= row[0].level <= bottom and (re.search(r"\d|[^\W\d_]{2}", text))
        and (extract_iban(text) or all(abs(row[0].level - stamp) > _STAMP_HEIGHT for stamp in stamps))]


def _second_writer(doc: fitz.Document, path: str, number: int) -> list[tuple[str, list[Span]]]:
    """The lines of the page that another program wrote."""
    page = doc[number]
    pieces = _pieces(doc, page)
    if len(pieces) < 2:
        return []
    every = _spans(page)
    parts = [(_written_by(path, number, xrefs, every), xrefs) for xrefs in pieces.values()]
    parts.sort(key=lambda part: sum(len(span.text) for span in part[0].elements()))
    (added, new), (_, old) = parts
    order = page.get_contents()
    rest = every - added
    if not added or not rest or max(map(order.index, new)) < min(map(order.index, old)):
        return []
    return _added_lines(page, added, rest)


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
            for number in range(min(len(doc), MAX_PAGES)):
                if lines := _second_writer(doc, pdf_path, number):
                    break
            else:
                return []
    except Exception:  # a broken file: the other checks say so
        logger.debug("page writers: %s could not be read", pdf_path, exc_info=True)
        return []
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
