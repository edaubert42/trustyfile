"""
A later date set by the server that delivers the file, not by someone who edited it.

A bank keeps the statements its printing software made. When a customer downloads
one, months later, the server passes it through iText (permissions, encryption),
which adds "modified using iText" to the producer and moves the modification date.
Others use "3-Heights PDF Security", which puts its own name in place of the producer:
company registers do, days after they made the extract.
Nothing on the page changed, yet that date alone makes an issued document SUSPICIOUS.

Limits: a program written with iText can replace the stream of a page instead of
adding one, and the mark of these tools can be typed in by hand. Whoever does that can
as well set the modification date back, which leaves no finding either.
"""

import logging
import re
from dataclasses import replace
from pathlib import Path

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.pdf_objects import find_eof_positions

logger = logging.getLogger(__name__)

# iText 5.4 and later sign the file they write: "%iText-5.5.10" before the last startxref.
_ITEXT_WROTE_LAST = re.compile(rb"%iText-\S+\s+startxref\s+\d+\s+%%EOF\s*\Z")
# The whole producer, and the way this tool ends a file: one key per line, the identifier in capitals.
# A library may keep the producer when it writes the file again (pypdf does), not this ending.
_SECURITY_TOOL = re.compile(r"3-Heights\S* PDF Security (?:Shell|API|Service) [\d.]+(?: \(http[^()]*\))?")
_SECURITY_END = re.compile(
    rb"trailer(\r?\n)<<\1/Size \d+\1(?:/Root \d+ 0 R\1/Info \d+ 0 R|/Info \d+ 0 R\1/Root \d+ 0 R)\1"
    rb"/ID \[<[0-9A-F]+> ?<[0-9A-F]+>\]\1>>\1startxref\1\d+\1%%EOF\1\Z")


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
