"""
A later date set by the server that delivers the file, not by someone who edited it.

A bank keeps the statements its printing software made. When a customer downloads
one, months later, the server passes it through iText (permissions, encryption),
which adds "modified using iText" to the producer and moves the modification date.
Nothing on the page changed, yet that date alone makes an issued document SUSPICIOUS.

Limits: a program written with iText can replace the stream of a page instead of
adding one, and iText's mark can be typed in by hand. Whoever does that can as well
set the modification date back, which leaves no finding either.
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


def is_itext_delivery(pdf_path: str, producer: str | None) -> bool:
    """Whether iText wrote the file last, in one save, and added nothing to its pages.

    What iText adds to a page goes in a stream of its own next to the original
    one, in an annotation, or in a form field: one stream and neither of the two
    others means that the page is the one iText received. A file MuPDF has to
    repair was not left as iText wrote it.

    Example:
        "PrintServer 4.1; modified using iText 5.5.10", one stream per page -> True
        the same file with an amount written by iText -> False (two streams)
    """
    if "modified using iText" not in (producer or ""):
        return False
    try:
        data = Path(pdf_path).read_bytes()
        if len(find_eof_positions(data)) != 1 or not _ITEXT_WROTE_LAST.search(data[-200:]):
            return False
        with fitz.open(pdf_path) as doc:
            return not doc.is_repaired and all(
                len(page.get_contents()) <= 1 and page.first_annot is None and page.first_widget is None
                for page in doc)
    except Exception as exc:
        logger.debug("iText delivery not readable: %s", exc)
        return False


def explain_delivery(flags: list[Flag], pdf_path: str, producer: str | None) -> list[Flag]:
    """Lower META_DOCUMENT_MODIFIED to "low" when the date is the one of an iText delivery.

    Example:
        [META_DOCUMENT_MODIFIED high], a statement iText delivered -> [META_DOCUMENT_MODIFIED low]
    """
    if not flags or not is_itext_delivery(pdf_path, producer):
        return flags
    return [replace(f, severity="low", message=f.message + " (saved again by iText, which added nothing to the pages)",
                    details={**(f.details or {}), "itext_delivery": True})
            if f.code == "META_DOCUMENT_MODIFIED" else f for f in flags]
