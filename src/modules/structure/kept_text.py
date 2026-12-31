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
- a screen reader text where only words changed: its numbers and dates are compared.
- a field named with more than the total ("MontantTTCAcompte", "MontantTTC_1"): it may
  hold a deposit, or one line of the invoice.
"""

import logging
import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from functools import cached_property
from itertools import islice

import fitz

from src.models import Flag
from src.modules.shared.content_stream import MAX_PAGES, MAX_STREAM_BYTES, content_streams, tokenize
from src.modules.content import extract_all_invoice_references
from src.modules.structure.form_fields import numbers
from src.modules.shared.page_rows import visual_lines
from src.modules.shared.pdf_objects import reachable, read_objects, references
from src.modules.shared.text_operators import string_bytes
from src.modules.shared.total_labels import BARE_TOTAL_LABELS, GRAND_TOTAL_LABELS, VAT_WORDS
from src.modules.shared.visible_total import _TOTAL_LABEL_WORDS, read_totals

logger = logging.getLogger(__name__)

# Above it, comparing with every page is slow, and a value has too many places to be.
MAX_COMPARED_PAGES = 50
# Different fields of a form, or properties. A real form has a few hundred.
MAX_STORED_VALUES = 5_000

_SHOW_TEXT = (b"Tj", b"TJ", b"'", b'"')
# "3 400,00", "1'200.00", "15/10/2026", "21000". Not across lines: those are two cells.
_VALUE_RE = re.compile(
    "(?<!\\d)\\d{1,3}(?:[ \u00a0\u2009\u202f.,']\\d{3})+(?:[.,]\\d\\d)?(?!\\d)|\\d+(?:[-./,]\\d+)*")
# "2024", "20261015": the year of a model, the day of a scan.
_YEAR_OR_DAY_RE = re.compile(r"(?:19|20)\d\d(?:(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))?")
# <pdfx:MontantTTC>1200</pdfx:MontantTTC>, or the same thing as pdfx:MontantTTC="1200".
_XML_VALUE_RE = re.compile(r"<(?:[\w-]{1,40}:)?([\w.-]{1,60})(?:\s[^<>]{0,200})?>([^<]{1,40})</")
_XML_ATTRIBUTE_RE = re.compile(r"\s(?:[\w-]{1,40}:)?([\w.-]{1,60})=[\"']([^\"'<]{1,40})[\"']")
# "MontantTTC" is two words, "NetAPayer" three.
_WORD_START_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[\W_]+")
# The words a field may be named with and still hold the total to pay.
_TOTAL_NAME_WORDS = _TOTAL_LABEL_WORDS | set(" ".join(GRAND_TOTAL_LABELS + BARE_TOTAL_LABELS).split())


def _plain(text: str) -> str:
    """Letters and digits only: "1 200,00" and "1200.00" become the same."""
    return "".join(c for c in text.lower() if c.isalnum())


def _values(text: str) -> list[str]:
    """The numbers, dates and references of three digits or more: shorter, they are everywhere."""
    return [value for value in _VALUE_RE.findall(text.replace("\u2019", "'")) if len(_plain(value)) >= 3]


def _readings(value: str) -> set[str | Decimal]:
    """The ways to compare a value: its characters, and its amount when it is one.

    Example:
        >>> _readings("1'200.00") & _readings("1 200")
        {Decimal('1200.00')}
    """
    return {_plain(value), *(round(abs(number), 2) for number in numbers(value))}


def _names_only_the_total(label: str) -> bool:
    """False when a field name says more than the total: a deposit, a line number, the VAT.

    Example:
        >>> [_names_only_the_total(name) for name in ("Montant TTC", "Montant TTC Acompte", "Montant TTC 1", "Total TTC TVA")]
        [True, False, False, False]
    """
    words = set(label.lower().split())
    # "Total Incl VAT" is the total, "Total TTC TVA" may be the VAT in it.
    return words <= _TOTAL_NAME_WORDS and not ("ttc" in words and words & VAT_WORDS)


class _Pages:
    """What a reader sees on all the pages."""

    def __init__(self, doc: fitz.Document, path: str):
        self.path = path
        self.text = "\n".join(page.get_text() for page in doc)
        self.plain = _plain(self.text)

    @cached_property
    def rows(self) -> list[str]:
        """The visual rows: a label and its amount are often two cells."""
        return visual_lines(self.path) or []

    @cached_property
    def values(self) -> set[str | Decimal]:
        found = set(re.findall(r"\d+", self.text))
        for value in _values(self.text) + _values("\n".join(self.rows)):
            # "3 200,00" may be a quantity, then a price.
            found |= _readings(value) | _readings(re.sub(r"^\d+\D", "", value))
        return found

    def show(self, text: str) -> bool:
        """The words and the values are on the page. "1 200,00" is not in "11 200,00"."""
        return _plain(text) in self.plain and self.show_values(text)

    def show_values(self, text: str) -> bool:
        # Long numbers are cut anywhere: "FR7630006000...", "FR76 3000 6000 ...".
        return all(_readings(value) & self.values or (len(_plain(value)) > 8 and _plain(value) in self.plain)
                   for value in _values(text))

    @cached_property
    def to_pay(self) -> list[str]:
        """The rows that print a total to pay."""
        return [row.lower() for row in self.rows if any(one.kind == "to pay" for one in read_totals(row))]

    def total_differs(self, label: str, amounts: set[Decimal]) -> bool:
        """The page prints a total to pay, and it is not the one stored under this label."""
        if not self.to_pay or not amounts & self.values:
            return bool(self.to_pay)
        # Printed somewhere, maybe as a deposit or a line: only the same label can tell.
        # "Net à payer TTC" is what is left to pay, not the "Total TTC": "ttc" comes last.
        word = next((word for word in ("payer", "due", "ttc") if word in label.lower().split()), None)
        same = [row for row in self.to_pay if word and word in row]
        return bool(same) and not any(amounts & _readings(value) for row in same for value in _values(row))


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
        comment = b"\n".join(line.lstrip(b"% \t") for line in stream[end:start].splitlines() if line.strip())
        text = bytearray()
        for token in tokenize(comment):
            piece = comment[token.start:token.end]
            if token.kind == "string":
                text += string_bytes(piece)
            elif piece in _SHOW_TEXT:
                shown = text.decode("cp1252", "replace")
                if text:
                    yield shown if shown.isprintable() and "\ufffd" not in shown else None
                text = bytearray()


def _unlinked_texts(doc: fitz.Document, objects: list[str]) -> Iterator[str]:
    """Screen reader texts whose element holds nothing of the page (no /K)."""
    for xref, body in enumerate(objects):
        if "/ActualText" in body and doc.xref_get_key(xref, "S")[0] == "name" \
                and doc.xref_get_key(xref, "K")[0] == "null":
            kind, text = doc.xref_get_key(xref, "ActualText")
            if kind == "string":
                yield text


def _xml_values(xml: str) -> Iterator[tuple[str, str]]:
    xml = xml.replace("<![CDATA[", "").replace("]]>", "")
    yield from _XML_VALUE_RE.findall(xml)
    yield from _XML_ATTRIBUTE_RE.findall(xml)


def _stored_values(doc: fitz.Document) -> Iterator[tuple[str | int, str, str, str]]:
    """Source, place, name and value of the custom properties and of the XFA form's data.

    The source is the dictionary or stream that holds them: a name found several
    times in one source is a field repeated on each line.
    """
    kind, info = doc.xref_get_key(-1, "Info")
    if kind == "xref":
        xref = int(info.split()[0])
        for name in doc.xref_get_keys(xref):
            kind, value = doc.xref_get_key(xref, name)
            if kind == "xref":
                value = doc.xref_object(int(value.split()[0])).strip("()")
            yield "info", "property", name, value
    for name, value in _xml_values(doc.get_xml_metadata() or ""):
        yield "xmp", "property", name, value
    kind, xfa = doc.xref_get_key(doc.pdf_catalog(), "AcroForm/XFA")
    if kind == "xref" and not doc.xref_is_stream(int(xfa.split()[0])):
        xfa = doc.xref_object(int(xfa.split()[0]))
    for xref in references(xfa):
        data = (doc.xref_stream(xref) or b"") if doc.xref_is_stream(xref) else b""
        if len(data) > MAX_STREAM_BYTES:
            continue
        # The template holds the default values, only the data is what was typed.
        xml = data.replace(b"\x00", b"").decode("utf-8", "ignore")     # UTF-16 too
        _, found, typed = xml.partition("datasets")
        for name, value in _xml_values(typed if found else ""):
            yield xref, "form data", name, value


def _other_totals(doc: fitz.Document, pages: _Pages) -> Iterator[tuple[str, str]]:
    """Stored amounts named as the total to pay, when the page prints another one."""
    found = Counter(_stored_values(doc))
    in_source: Counter = Counter()
    for (source, _, name, _), count in found.items():
        in_source[source, name] += count
    repeated = {name for (_, name), count in in_source.items() if count > 1}
    stored = list(islice(dict.fromkeys(key[1:] for key in found), MAX_STORED_VALUES))
    times = Counter(name for _, name, _ in stored)
    for place, name, value in stored:
        amounts = {round(abs(number), 2) for number in numbers(value)} - {0}
        label = _WORD_START_RE.sub(" ", name).strip()
        if not amounts or not _names_only_the_total(label):
            continue
        kinds = {reading.kind for reading in read_totals(f"{label} : 1.00")}
        # A bare "total" is also the total of each line, or a number of articles.
        if kinds == {"total"} and (times[name] > 1 or not re.search(r"[.,]\d\d", value)):
            continue
        # One field per line: its amounts are those of the lines, not the total to pay.
        if name in repeated and amounts & pages.values:
            continue
        if kinds & {"to pay", "total"} and pages.total_differs(label, amounts):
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

    The title is often the name of a file.

    Example:
        >>> _other_invoices("Microsoft Word - Facture_FA-2026-0987.docx", {"FA-2026-1042"})
        ['FA-2026-0987']
    """
    shapes = {re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", number)) for number in printed}
    found = []
    for shape in shapes:
        same = re.escape(shape).replace("A", "[A-Za-z]").replace("9", r"\d")
        # A whole number: "1042" is neither in "21042" nor in "1042-3".
        found += re.findall(rf"(?<![A-Za-z0-9])(?<!\d[-/.]){same}(?![A-Za-z0-9]|[-/.]\d)", title)
    return [number for number in found if not _YEAR_OR_DAY_RE.fullmatch(number)]


def _contradictions(doc: fitz.Document, path: str) -> Iterator[tuple[str, str | None]]:
    """Place and text of everything the file keeps and the page does not show."""
    pages = _Pages(doc, path)
    if not pages.plain:        # a scan: nothing to compare with
        return
    for number in range(min(len(doc), MAX_PAGES)):
        for _, stream in content_streams(doc, doc[number]):
            for text in _switched_off(stream):
                if text is None or not pages.show(text):
                    yield "drawing", text
    objects = read_objects(doc)
    for text in _unlinked_texts(doc, objects):
        if not pages.show_values(text):
            yield "screen reader text", text
    yield from _other_totals(doc, pages)
    printed = {number for number, _, family in extract_all_invoice_references(pages.text) if family == "invoice"}
    current = _plain((doc.metadata.get("title") or "") + (doc.get_xml_metadata() or ""))
    for title in _earlier_titles(doc, objects) if printed else ():
        if any(_plain(number) not in pages.plain + " " + current for number in _other_invoices(title, printed)):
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
        message=f"The file keeps a text that does not match the page ({place}): {text or 'not readable'}",
        details={"place": place, "text": text},
    )]
