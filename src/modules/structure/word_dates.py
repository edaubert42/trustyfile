"""
The dates of a Word document copied into the PDF made from it, not an edit of the PDF.

Billing software fills a Word template and has Aspose.Words write the PDF. The PDF
then carries the dates of the Word document: created the day the template was, last
modified the day it was filled. The PDF itself was written once.

Limits: a file without its two identifiers is still reported, for want of proof. A
Word document changed before the export has a later date too: it cannot be told
from the template of an honest invoice, filled in the same way.
"""

import logging
import re
from dataclasses import replace
from pathlib import Path

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.pdf_objects import find_eof_positions

logger = logging.getLogger(__name__)


def has_word_dates(pdf_path: str, producer: str | None, creator: str | None) -> bool:
    """Whether Aspose.Words wrote the file from a Word document and nobody saved it again.

    A PDF has two identifiers, equal in a new file; a program that saves it again
    changes the second one.

    Example:
        "Aspose.Words for .NET 21.5.0", one save, /ID [<A1> <A1>] -> True
        the same file saved by Acrobat, /ID [<A1> <7F>] -> False
    """
    if not (producer or "").startswith("Aspose.Words") or "Word" not in (creator or ""):
        return False
    try:
        if len(find_eof_positions(Path(pdf_path).read_bytes())) != 1:
            return False
        with fitz.open(pdf_path) as doc:
            identifiers = re.findall(r"<(\w+)>", doc.xref_get_key(-1, "ID")[1])
            return not doc.is_repaired and len(identifiers) == 2 and identifiers[0] == identifiers[1]
    except Exception as exc:
        logger.debug("Aspose.Words file not readable: %s", exc)
        return False


def explain_word_dates(flags: list[Flag], pdf_path: str, producer: str | None, creator: str | None) -> list[Flag]:
    """Lower META_DOCUMENT_MODIFIED to "low" when both dates are those of the Word document.

    Example:
        [META_DOCUMENT_MODIFIED high], an invoice Aspose.Words wrote once -> [META_DOCUMENT_MODIFIED low]
    """
    if not flags or not has_word_dates(pdf_path, producer, creator):
        return flags
    return [replace(f, severity="low", message=f.message + " (dates of the Word document, copied by Aspose.Words)",
                    details={**(f.details or {}), "word_dates": True})
            if f.code == "META_DOCUMENT_MODIFIED" else f for f in flags]
