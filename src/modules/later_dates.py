"""
Dates written in the file after its last recorded save.

Whoever edits a PDF can put its creation and modification dates back, and forgets
the ones kept elsewhere: on a page, in the private data of an editor, next to an
attached file, in an older information block, in the XMP history. A date later than
the last save the file declares says that it was changed since.

Not proof: a tool can change a file and leave its dates alone, honestly.

Not read here: the notes a reader adds (see check_hidden_annotations), and the date
of a signature, which is always written after the last save.
"""

import logging
import re
from collections.abc import Iterator
from datetime import datetime, timedelta

import fitz

from src.dates import parse_xmp_date
from src.extractors.pdf_extractor import parse_pdf_date
from src.models import Flag
from src.modules.pdf_objects import read_objects

logger = logging.getLogger(__name__)

# Time zones left out or misread explain a day, not two.
TOLERANCE = timedelta(days=2)
# "D:1970..." is a clock that was never set, "D:19104..." a year 2000 bug: no save date.
FIRST_PDF_YEAR = 1993

_DATE_RE = re.compile(r"/(LastModified|SourceModified|ModDate|CreationDate)\s*\((D:\d[^)]{0,30})\)")
_XMP_SAVED_RE = re.compile(r"\b(?:xmp|xap):(?:Create|Modify|Metadata)Date\b[\s=>\"']+([^<\"']{10,40})")
_XMP_STEP_RE = re.compile(r"\bstEvt:when\b[\s=>\"']+([^<\"']{10,40})")


def _place(key: str, body: str) -> str | None:
    """Where a date is kept, from its key and the object that holds it. None: not read.

    Example:
        >>> _place("ModDate", "<</Type/EmbeddedFile/Params<</Size 9/ModDate(D:2026)>>>>")
        'attachment'
    """
    if key == "LastModified":
        return "page"
    if key == "SourceModified":
        return "source"
    if "/Rect" in body:  # a note, a link, a form field
        return None
    return "attachment" if "/Size" in body or "/EF" in body or "/EmbeddedFile" in body else "old information"


def _dates_inside(doc: fitz.Document, xmp: str) -> Iterator[tuple[datetime, str]]:
    """Every date kept outside of the information block, and its place."""
    kind, info = doc.xref_get_key(-1, "Info")
    current = int(info.split()[0]) if kind == "xref" else 0
    for xref, body in enumerate(read_objects(doc)):
        for key, value in _DATE_RE.findall(body):
            place = _place(key, body)
            if place and not (xref == current and key in ("ModDate", "CreationDate")):
                if date := parse_pdf_date(value):
                    yield date, place
    for value in _XMP_STEP_RE.findall(xmp):
        if date := parse_xmp_date(value):
            yield date, "history"


def check_later_dates(pdf_path: str) -> list[Flag]:
    """STRUCT_DATE_AFTER_LAST_SAVE: one flag, for the latest date.

    Example:
        Saved on 5 January, a page last modified on 26 January -> critical,
        details {"place": "page", "date": "2026-01-26", "last_save": "2026-01-05", "days": 21}.
    """
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass:
                return []
            xmp = doc.get_xml_metadata() or ""
            saved = [parse_pdf_date(doc.metadata.get(key)) for key in ("creationDate", "modDate")]
            saved += [parse_xmp_date(value) for value in _XMP_SAVED_RE.findall(xmp)]
            last = max((date for date in saved if date), default=None)
            if last is None or last.year < FIRST_PDF_YEAR:
                return []
            date, place = max(_dates_inside(doc, xmp), default=(last, ""))
    except Exception:  # a broken file: the other checks say so
        logger.debug("later dates: %s could not be read", pdf_path, exc_info=True)
        return []
    if date - last <= TOLERANCE:
        return []
    days = (date - last).days
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="STRUCT_DATE_AFTER_LAST_SAVE",
        message=f"The file holds a date ({date.date()}, {place}) {days} days after "
                f"its last recorded save ({last.date()})",
        details={"place": place, "date": str(date.date()), "last_save": str(last.date()), "days": days},
    )]
