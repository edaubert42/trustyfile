"""
A text the file keeps out of sight, and that the page contradicts.

Whoever changes a value on the page forgets that the file can write it a second time:
a line of text switched off in the drawing instructions, the text for screen readers,
the data of an XFA form, a custom property, an earlier title.

Not proof: the sentence says what the file holds, never that it is forged.

Not read here:
- the title or the bookmark in use: a small company that starts from last month's Word
  file leaves the number of another invoice there, honestly.
- a screen reader text tied to a drawing: a logo or outlined letters have one, and
  their words are nowhere in the text of the page.
"""

import logging
import re
from collections.abc import Iterator
from decimal import Decimal

import fitz

from src.models import Flag
from src.modules.acrobat_edit import MAX_PAGES, content_streams, tokenize
from src.modules.content import extract_all_invoice_references
from src.modules.form_fields import numbers
from src.modules.payslip import visual_lines
from src.modules.pdf_objects import reachable, read_objects, references
from src.modules.text_operators import string_bytes
from src.modules.visible_total import Reading, read_totals

logger = logging.getLogger(__name__)

# Above it, comparing with every page is slow, and a value has too many places to be.
MAX_COMPARED_PAGES = 50

_SHOW_TEXT = (b"Tj", b"TJ", b"'", b'"')
# "3 400,00", "15/10/2026", "21000": three digits or more, else it is everywhere.
_VALUE_RE = re.compile(r"(?<!\d)\d{1,3}(?:[\s.,']\d{3})+(?:[.,]\d\d)?(?!\d)|\d+(?:[-./,]\d+)*")
_WORD_RE = re.compile(r"\w+(?:[-/.]\w+)*")
_XML_VALUE_RE = re.compile(r"<(?:[\w-]{1,40}:)?([\w.-]{1,60})(?:\s[^<>]{0,200})?>([^<]{1,40})</")
# "MontantTTC" is two words, "NetAPayer" three.
_WORD_START_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[\W_]+")


def _plain(text: str) -> str:
    """Letters and digits only: "1 200,00" and "1200.00" become the same."""
    return "".join(c for c in text.lower() if c.isalnum())


def _switched_off(stream: bytes) -> Iterator[str | None]:
    """The texts drawn by commented-out instructions. None: written in glyph numbers.

    Example:
        >>> list(_switched_off(b"% BT (Total 80) Tj ET\\nBT (Total 90) Tj ET"))
        ['Total 80']
    """
    if not any(b"T" in line.partition(b"%")[2] for line in stream.splitlines()):
        return
    tokens = tokenize(stream)
    # A comment is what lies between two tokens; after ID, it is an image.
    edges = [(b"", 0)] + [(stream[token.start:token.end], token.end) for token in tokens]
    starts = [token.start for token in tokens] + [len(stream)]
    for (word, end), start in zip(edges, starts):
        if b"%" not in stream[end:start] or word == b"ID":
            continue
        comment = re.sub(rb"(?m)^\s*%+", b"", stream[end:start].replace(b"\r", b"\n"))
        text = b""
        for token in tokenize(comment):
            piece = comment[token.start:token.end]
            if token.kind == "string":
                text += string_bytes(piece)
            elif piece in _SHOW_TEXT:
                shown = text.decode("latin-1")
                if text:
                    yield shown if shown.isprintable() else None
                text = b""


def _unlinked_texts(doc: fitz.Document, objects: list[str]) -> Iterator[str]:
    """Screen reader texts whose element holds nothing of the page (no /K)."""
    for xref, body in enumerate(objects):
        if "/ActualText" in body and doc.xref_get_key(xref, "S")[0] == "name" \
                and doc.xref_get_key(xref, "K")[0] == "null":
            kind, text = doc.xref_get_key(xref, "ActualText")
            if kind == "string":
                yield text


def _stored_values(doc: fitz.Document) -> Iterator[tuple[str, str, str]]:
    """Place, name and value of the custom properties and of the XFA form's data."""
    kind, info = doc.xref_get_key(-1, "Info")
    if kind == "xref":
        xref = int(info.split()[0])
        for name in doc.xref_get_keys(xref):
            yield "property", name, doc.xref_get_key(xref, name)[1]
    for name, value in _XML_VALUE_RE.findall(doc.get_xml_metadata() or ""):
        yield "property", name, value
    kind, xfa = doc.xref_get_key(doc.pdf_catalog(), "AcroForm/XFA")
    if kind == "xref" and not doc.xref_is_stream(int(xfa.split()[0])):
        xfa = doc.xref_object(int(xfa.split()[0]))
    for xref in references(xfa):
        data = (doc.xref_stream(xref) or b"") if doc.xref_is_stream(xref) else b""
        # The template holds the default values, only the data is what was typed.
        _, found, typed = data.decode("utf-8", "ignore").partition("datasets")
        for name, value in _XML_VALUE_RE.findall(typed if found else ""):
            yield "form data", name, value


def _other_totals(doc: fitz.Document, path: str, page: str) -> Iterator[tuple[str, str]]:
    """Stored amounts named as the total to pay, when the page prints another one."""
    printed: set[Reading] | None = None
    for place, name, value in _stored_values(doc):
        label = _WORD_START_RE.sub(" ", name).strip()
        for amount in sorted(numbers(value))[:1]:
            kinds = {reading.kind for reading in read_totals(f"{label} : {amount:.2f}")}
            if not amount or not kinds & {"to pay", "total"}:
                continue
            if printed is None:
                printed = read_totals("\n".join(visual_lines(path) or []))
            same = {reading for reading in printed
                    if any(abs(abs(Decimal(str(reading.value))) - abs(one)) < Decimal("0.01")
                           for one in numbers(value))}
            # A bare "total" may be the net one, which is not among the totals read.
            elsewhere = kinds == {"total"} and _plain(f"{amount:.2f}") in page
            if any(reading.kind == "to pay" for reading in printed) and not same and not elsewhere:
                yield place, f"{label} {value.strip()}"


def _earlier_titles(doc: fitz.Document, objects: list[str]) -> Iterator[str]:
    """Titles of the metadata blocks that nothing uses any more."""
    live = reachable(objects, doc.xref_object(-1, compressed=True))
    for xref, body in enumerate(objects):
        if xref in live:
            continue
        if "/Metadata" in body and doc.xref_is_stream(xref):
            data = (doc.xref_stream(xref) or b"").decode("utf-8", "ignore")
            title = data.partition("<dc:title>")[2].partition("</dc:title>")[0]
            yield re.sub(r"<[^<>]*>", " ", title[:2000])
        elif "/Title" in body and "/Producer" in body:
            yield doc.xref_get_key(xref, "Title")[1]


def _other_invoices(title: str, printed: set[str]) -> list[str]:
    """Numbers of the title written like the invoice number of the page.

    Example:
        >>> _other_invoices("Facture FA-2026-0987 (3 pages)", {"FA-2026-1042"})
        ['FA-2026-0987']
    """
    def shape(number: str) -> str:
        return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", number))

    shapes = {shape(number) for number in printed}
    return [word for word in _WORD_RE.findall(title) if shape(word) in shapes]


def _contradictions(doc: fitz.Document, path: str) -> Iterator[tuple[str, str | None]]:
    """Place and text of everything the file keeps and the page does not show."""
    texts = [page.get_text() for page in doc]
    page = _plain(" ".join(texts))
    if not page:        # a scan: nothing to compare with
        return
    for number in range(min(len(doc), MAX_PAGES)):
        for _, stream in content_streams(doc, doc[number]):
            for text in _switched_off(stream):
                if text is None or _plain(text) not in page:
                    yield "drawing", text
    objects = read_objects(doc)
    for text in _unlinked_texts(doc, objects):
        values = [value for value in _VALUE_RE.findall(text) if len(_plain(value)) >= 3]
        if any(_plain(value) not in page for value in values):
            yield "screen reader text", text
    yield from _other_totals(doc, path, page)
    printed = {number for number, _, family in extract_all_invoice_references(" ".join(texts))
               if family == "invoice"}
    current = _plain((doc.metadata.get("title") or "") + (doc.get_xml_metadata() or ""))
    for title in _earlier_titles(doc, objects) if printed else ():
        if any(_plain(number) not in page + " " + current for number in _other_invoices(title, printed)):
            yield "earlier title", title


def check_kept_text(pdf_path: str) -> list[Flag]:
    """STRUCT_KEPT_TEXT_DIFFERS: one flag, for the first text found.

    Example:
        A page that totals 2 400,00 and a property MontantTTC (1200.00) -> critical,
        details {"place": "property", "text": "Montant TTC 1200.00"}.
    """
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass or len(doc) > MAX_COMPARED_PAGES:
                return []
            place, text = next(_contradictions(doc, pdf_path), (None, None))
    except Exception:  # a broken file: the other checks say so
        logger.debug("kept text: %s could not be read", pdf_path, exc_info=True)
        return []
    if place is None:
        return []
    text = " ".join((text or "").split())[:100]
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="STRUCT_KEPT_TEXT_DIFFERS",
        message=f"The file keeps a text the page does not show ({place}): {text or 'not readable'}",
        details={"place": place, "text": text},
    )]
