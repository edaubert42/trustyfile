"""
What the programs of the issuer leave in a file, and that looks like an edit.

First, a later date set by the server that delivers the file.

A bank keeps the statements its printing software made. When a customer downloads
one, months later, the server passes it through iText (permissions, encryption),
which adds "modified using iText" to the producer and moves the modification date.
Others use "3-Heights PDF Security", which puts its own name in place of the producer:
company registers do, days after they made the extract.
Nothing on the page changed, yet that date alone makes an issued document SUSPICIOUS.

Limits: a program written with iText can replace the stream of a page instead of
adding one, and the mark of these tools can be typed in by hand. Whoever does that can
as well set the modification date back, which leaves no finding either.

Then, the name of Adobe's library in a file made in one go (`made_in_one_go`).
"""

import logging
import re
from dataclasses import replace
from pathlib import Path

import fitz  # PyMuPDF

from src.dates import parse_xmp_date, seconds_between
from src.extractors.pdf_extractor import parse_pdf_date
from src.models import Flag
from src.modules.shared.pdf_objects import find_eof_positions

logger = logging.getLogger(__name__)

# iText 5.4 and later sign the file they write: "%iText-5.5.10" before the last startxref.
_ITEXT_WROTE_LAST = re.compile(rb"%iText-\S+\s+startxref\s+\d+\s+%%EOF\s*\Z")
# The whole producer, and the way this tool ends a file: one key per line, the identifier in capitals.
# A library may keep the producer when it writes the file again (pypdf does), not this ending.
_SECURITY_TOOL = re.compile(r"3-Heights\S* PDF Security (?:Shell|API|Service) [\d.]+(?: \(http[^()]*\))?")
_SECURITY_END = re.compile(
    rb"trailer(\r?\n)<<\1/Size \d+\1(?:/Root \d+ 0 R\1/Info \d+ 0 R|/Info \d+ 0 R\1/Root \d+ 0 R)\1"
    rb"/ID \[<[0-9A-F]+> ?<[0-9A-F]+>\]\1>>\1startxref\1\d+\1%%EOF\1\Z")
# The three dates of an XMP packet, as an attribute or as an element ("xap" before 2004).
_XMP_DATE = re.compile(r"""(?<!/)(?:xmp|xap):(Create|Modify|Metadata)Date(?:\s*=\s*["']([^"']*)|>\s*([^<]*))""")
_SAME_SAVE_S = 2


def _last_writer(data: bytes, producer: str) -> str | None:
    """The delivery tool that wrote the file last, by its name and by its bytes."""
    if "modified using iText" in producer and _ITEXT_WROTE_LAST.search(data[-200:]):
        return "iText"
    if _SECURITY_TOOL.fullmatch(producer.strip()) and _SECURITY_END.search(data[-400:]):
        return "3-Heights PDF Security"
    return None


def delivered_by(pdf_path: str, producer: str | None) -> str | None:
    """The tool that wrote the file last, in one save, and added nothing to its pages.

    What these tools add to a page goes in a stream of its own next to the original
    one, in an annotation, or in a form field: one stream and neither of the two
    others means that the page is the one the tool received. A file MuPDF has to
    repair was not left as the tool wrote it.

    Example:
        "PrintServer 4.1; modified using iText 5.5.10", one stream per page -> "iText"
        the same file with an amount written by iText -> None (two streams)
    """
    try:
        data = Path(pdf_path).read_bytes()
        tool = _last_writer(data, producer or "")
        if not tool or len(find_eof_positions(data)) != 1:
            return None
        with fitz.open(pdf_path) as doc:
            untouched = not doc.is_repaired and all(
                len(page.get_contents()) <= 1 and page.first_annot is None and page.first_widget is None
                for page in doc)
            return tool if untouched else None
    except Exception as exc:
        logger.debug("delivery not readable: %s", exc)
        return None


def explain_delivery(flags: list[Flag], pdf_path: str, producer: str | None) -> list[Flag]:
    """Lower META_DOCUMENT_MODIFIED to "low" when the date is the one of a delivery.

    Example:
        [META_DOCUMENT_MODIFIED high], a statement iText delivered -> [META_DOCUMENT_MODIFIED low]
    """
    tool = delivered_by(pdf_path, producer) if flags else None
    if not tool:
        return flags
    return [replace(f, severity="low", message=f"{f.message} (saved again by {tool}, which added nothing to the pages)",
                    details={**(f.details or {}), "delivered_by": tool})
            if f.code == "META_DOCUMENT_MODIFIED" else f for f in flags]


def made_in_one_go(doc: fitz.Document) -> bool:
    """True when the file records no save after its creation, by all of its five dates.

    The programs of some issuers (a bank, a payroll service) call Adobe's library
    while they make the file: its name in the XMP is then not the one of an editor.
    Acrobat, used on a finished file, writes the date of that save in /Info and in
    the XMP. A date that is missing, or an XMP that cannot be read, proves nothing.

    Limits: a program that changes a page and keeps the dates leaves no trace here.
    Acrobat gives new dates to the pages it extracts to a new file.

    Example:
        created at 10:00:00, saved at 10:00:01 in /Info and in the XMP -> True
        created at 10:00:00, saved at 10:03:20 -> False
    """
    info = doc.metadata or {}
    try:
        text = doc.get_xml_metadata() or ""
    except Exception as exc:  # /Metadata that is not a stream
        logger.debug("XMP not readable: %s", exc)
        return False
    xmp = [(kind, attribute or element) for kind, attribute, element in _XMP_DATE.findall(text)]
    created = parse_pdf_date(info.get("creationDate"))
    later = [parse_pdf_date(info.get("modDate")), *(parse_xmp_date(day) for _, day in xmp)]
    gaps = [seconds_between(created, date) for date in later]
    return len({kind for kind, _ in xmp}) == 3 and all(gap is not None and gap <= _SAME_SAVE_S for gap in gaps)
