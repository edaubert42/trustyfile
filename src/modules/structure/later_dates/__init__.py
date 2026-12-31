"""
What is later in the file than its last recorded save.

Whoever edits a PDF, or makes one for a day long gone, can put its creation and
modification dates back, and forgets the ones kept elsewhere: on a page, in the
private data of an editor, next to an attached file, in an older information block,
in the XMP history. Nor does anyone think of the parts the file is made of: its
fonts and colour profiles were built on a day (parts.py), the software it names
came out on another (software.py).

Not proof: a tool can change a file, or print an old document again, and leave its
dates alone, honestly.

Not read here: the notes a reader adds (see check_hidden_annotations), and the date
of a signature, which is always written after the last save.
"""

import logging
import re
from collections.abc import Iterator
from datetime import datetime, timedelta

import fitz

from src.dates import parse_xmp_date, to_naive_utc
from src.extractors.pdf_extractor import parse_pdf_date
from src.models import Flag
from src.modules.structure.later_dates.parts import built_dates
from src.modules.structure.later_dates.software import BEFORE_RELEASE, software_releases
from src.modules.shared.pdf_objects import read_objects

logger = logging.getLogger(__name__)

# Time zones left out or misread explain a day, not two.
TOLERANCE = timedelta(days=2)
# "D:1970..." is a clock that was never set, "D:19104..." a year 2000 bug: no save date.
FIRST_PDF_YEAR = 1993
# What build tools write to make the same file twice (ReportLab "invariant", Bazel): it says
# nothing of the day the file was made, so its parts and its software may be younger.
PLACEHOLDERS = (datetime(2000, 1, 1), datetime(2010, 1, 1))

_DATE_RE = re.compile(r"/(LastModified|SourceModified|ModDate|CreationDate)\s*\((D:\d[^)]{0,30})\)")
_XMP_SAVED_RE = re.compile(r"\b(?:xmp|xap):(?:Create|Modify|Metadata)Date\b[\s=>\"']+([^<\"']{10,40})")
_XMP_SOFTWARE_RE = re.compile(r"\b(?:CreatorTool|Producer|softwareAgent)\b[\s=>\"']+([^<\"']{4,120})")
_XMP_STEP_RE = re.compile(r"\bstEvt:when\b[\s=>\"']+([^<\"']{10,40})")


def _place(body: str) -> str | None:
    """What the /ModDate or /CreationDate of an object is about. None: not read.

    Example:
        >>> _place("<</Type/EmbeddedFile/Params<</Size 9/ModDate(D:2026)>>>>")
        'attachment'
    """
    if "/Rect" in body:  # a note, a link, a form field
        return None
    return "attachment" if "/Size" in body or "/EF" in body or "/EmbeddedFile" in body else "old information"


def _dates_inside(doc: fitz.Document, objects: list[str], xmp: str) -> Iterator[tuple[datetime, str]]:
    """Every date kept outside of the information block, and its place."""
    kind, info = doc.xref_get_key(-1, "Info")
    current = int(info.split()[0]) if kind == "xref" else 0
    for xref, body in enumerate(objects):
        found = set(_DATE_RE.findall(body))
        places = {"LastModified": "page", "SourceModified": "source"}
        if found and xref != current:
            places["ModDate"] = places["CreationDate"] = _place(body)
        for key, value in found:
            if places.get(key) and (date := parse_pdf_date(value)):
                yield date, places[key]
    for value in _XMP_STEP_RE.findall(xmp):
        if date := parse_xmp_date(value):
            yield date, "history"


def _later(doc: fitz.Document, last: datetime) -> tuple[datetime, str, str] | None:
    """The latest thing in the file after its last save: its date, its place, its name."""
    xmp, objects = doc.get_xml_metadata() or "", read_objects(doc)
    names = "\n".join([doc.metadata.get("producer") or "", doc.metadata.get("creator") or "", *_XMP_SOFTWARE_RE.findall(xmp)])
    found = [(to_naive_utc(date), place, "") for date, place in _dates_inside(doc, objects, xmp)]
    if last not in PLACEHOLDERS:
        # A date to come is a clock that was wrong when the font was built
        found += [part for part in built_dates(doc, objects, xmp) if part[0] <= datetime.now() + TOLERANCE]
        found += [(date, "software", name) for date, name in software_releases(names) if date - last > BEFORE_RELEASE]
    return max((thing for thing in found if thing[0] - last > TOLERANCE), default=None)


def check_later_dates(pdf_path: str) -> list[Flag]:
    """STRUCT_DATE_AFTER_LAST_SAVE: one flag, for the latest date.

    Examples:
        Saved on 5 January, a page last modified on 26 January -> critical,
        details {"place": "page", "name": "", "date": "2026-01-26", "last_save": "2026-01-05", "days": 21}.
        Saved in 2015 by "Microsoft® Word 2021" -> critical,
        details {"place": "software", "name": "Microsoft® Word 2021", "date": "2021-10-05", ...}.
    """
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass:
                return []
            saved = [parse_pdf_date(doc.metadata.get(key)) for key in ("creationDate", "modDate")]
            saved += [parse_xmp_date(value) for value in _XMP_SAVED_RE.findall(doc.get_xml_metadata() or "")]
            last = max((to_naive_utc(date) for date in saved if date), default=None)
            later = _later(doc, last) if last and last.year >= FIRST_PDF_YEAR else None
    except Exception:  # a broken file: the other checks say so
        logger.debug("later dates: %s could not be read", pdf_path, exc_info=True)
        return []
    if not later:
        return []
    date, place, name = later
    name = name.encode("utf-8", "ignore").decode()  # half a character, from a broken string
    days = (date - last).days
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="STRUCT_DATE_AFTER_LAST_SAVE",
        message=f"The file holds a date ({date.date()}, {f'{place} {name}'.strip()}) {days} days after "
                f"its last recorded save ({last.date()})",
        details={"place": place, "name": name, "date": str(date.date()), "last_save": str(last.date()), "days": days},
    )]
