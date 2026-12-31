"""
What Acrobat added to the page and says so: a "COPIE" watermark, blacked-out zones.

An accountant marks the duplicate of an invoice, a tenant hides an account
number before sending a statement. The file was then saved again by Acrobat,
days after its creation: two findings that, beside any other one, make an issued
document SUSPICIOUS. Both are true, and both are explained by what the page shows.

How each one is recognised (Acrobat 2023, files made with the real program):
    watermark   a form XObject labelled /PieceInfo /ADBE_CompoundType /Private
                /Watermark, with the time it was laid. It explains the last
                save only when both times agree.
    redaction   a form XObject whose /Matrix moves its /BBox to the origin,
                holding black upright rectangles and nothing else. The text under
                it is gone. The form carries no name and no date: it counts only
                when the file says Acrobat saved it, or an issuer's black logo
                would excuse a save by any editor. A logo of black rectangles in
                a file Acrobat saved later is still taken for a redaction.

One mark that says anything else (an amount, "payé", an IBAN, a white box, a
replacement text) and nothing is explained: that is how these two tools forge.

Limit: an edit that left no trace, made before the mark, is not seen. That is
why the mark caps the band at REVIEW (scoring.UNVERIFIED_ORIGIN_CODES).
"""

import logging
import re
from dataclasses import replace
from datetime import datetime, timedelta

import fitz  # PyMuPDF

from src.dates import to_naive_utc
from src.extractors.pdf_extractor import parse_pdf_date
from src.models import Flag
from src.modules.shared.content_stream import page_form_xrefs
from src.modules.shared.run_checks import finding

logger = logging.getLogger(__name__)

CODE = "STRUCT_ACROBAT_MARK"
# "PAYÉ" is not one of them: written on an unpaid invoice, it is the forgery.
COPY_WORDS = frozenset({"copie", "copy", "duplicata", "duplicate", "confidentiel", "confidential"})
# From the mark to the save that keeps it: the time to look at the result.
MAX_GAP = timedelta(minutes=30)
# Every page has to be read: a mark on a page left out could say anything.
MAX_PAGES = 200
_NUMBER = re.compile(r"-?\d*\.?\d+")


def _numbers(doc: fitz.Document, xref: int, key: str) -> list[float]:
    """The numbers of an array of an object, [] when it has none."""
    kind, value = doc.xref_get_key(xref, key)
    return [float(n) for n in _NUMBER.findall(value)] if kind == "array" else []


def _is_redaction(doc: fitz.Document, form: int) -> bool:
    """Whether the form is laid out as Acrobat's redaction tool does it.

    Example:
        /BBox [97.85 698.47 240.63 712.3] /Matrix [1 0 0 1 -97.85 -698.47] -> True
    """
    box, matrix = _numbers(doc, form, "BBox"), _numbers(doc, form, "Matrix")
    return (len(box) == 4 and len(matrix) == 6 and matrix[:4] == [1, 0, 0, 1] and any(box[:2])
            and all(abs(corner + move) < 0.01 for corner, move in zip(box, matrix[4:])))


def _is_box(item: tuple) -> bool:
    """Whether a piece of a drawing is a rectangle, or an upright side of one.

    Example:
        ("re", rect, 1) -> True; a curve or a slanted line, as in a logo -> False
    """
    if item[0] == "l":
        start, end = item[1], item[2]
        return abs(start.x - end.x) < 0.01 or abs(start.y - end.y) < 0.01
    return item[0] == "re"


def _alone(doc: fitz.Document, form: int) -> fitz.Page:
    """A new page of `doc` (in memory, never saved) that draws this form only."""
    number = doc.new_page().number
    contents = doc.get_new_xref()
    doc.update_object(contents, "<<>>")
    doc.update_stream(contents, b"/Mark Do")
    page_xref = doc.page_xref(number)
    doc.xref_set_key(page_xref, "Resources", f"<</XObject<</Mark {form} 0 R>>>>")
    doc.xref_set_key(page_xref, "Contents", f"{contents} 0 R")
    return doc.load_page(number)


def _harmless(doc: fitz.Document, form: int, is_watermark: bool, saved: datetime) -> tuple[str, str] | None:
    """(kind, text) of a mark that changes nothing of what the page says, else None.

    Example:
        The watermark "COPIE" laid 2 s before the save -> ("copy_mark", "COPIE")
        The watermark "PAYÉ LE 12/12/2026" -> None
    """
    page = _alone(doc, form)
    drawn = {what for what, _ in page.get_bboxlog()}    # "fill-text", "fill-path", "fill-image"...
    if is_watermark:
        text = page.get_text(clip=fitz.INFINITE_RECT()).strip()
        laid = parse_pdf_date(doc.xref_get_key(form, "PieceInfo/ADBE_CompoundType/LastModified")[1])
        in_time = laid and abs(to_naive_utc(laid) - to_naive_utc(saved)) <= MAX_GAP
        return ("copy_mark", text) if in_time and drawn == {"fill-text"} and text.lower() in COPY_WORDS else None
    boxes = all(not any(shape["fill"] or (1,)) and all(map(_is_box, shape["items"]))
                for shape in page.get_drawings())
    return ("blackout", "") if drawn == {"fill-path"} and boxes else None


def find_harmless_marks(pdf_path: str, saved: datetime | None) -> dict[tuple[str, str], int]:
    """Acrobat's marks and their first page, {} as soon as one of them is not harmless.

    Args:
        pdf_path: Path of the PDF.
        saved: The last save the file declares (/ModDate).

    Example:
        An invoice marked "COPIE" on its two pages -> {("copy_mark", "COPIE"): 0}
    """
    marks: dict[tuple[str, str], int] = {}
    if saved is None:
        return marks
    try:
        with fitz.open(pdf_path) as doc:
            if len(doc) > MAX_PAGES:
                return {}
            first_page: dict[int, int] = {}
            for page in doc:
                for form in page_form_xrefs(doc, page):
                    first_page.setdefault(form, page.number)
            for form, number in first_page.items():
                label = doc.xref_get_key(form, "PieceInfo/ADBE_CompoundType/Private")[1]
                if label != "/Watermark" and not _is_redaction(doc, form):
                    continue
                mark = _harmless(doc, form, label == "/Watermark", saved)
                if mark is None:
                    return {}
                marks.setdefault(mark, number)
    except Exception as exc:  # a file that cannot be read explains nothing
        logger.warning("acrobat marks not readable: %s", exc)
        return {}
    return marks


def _by_acrobat(flag: Flag) -> bool:
    """Whether the flag says the file was saved by Acrobat."""
    return (flag.code == "STRUCT_XMP_EDITOR_MISMATCH"
            and (flag.details or {}).get("detected_editor") == "Adobe Acrobat")


def _explained(flag: Flag) -> bool:
    """Whether the flag says no more than "Acrobat saved this file later"."""
    return flag.code == "META_DOCUMENT_MODIFIED" or _by_acrobat(flag)


def explain_last_save(flags: list[Flag], pdf_path: str, saved: datetime | None) -> list[Flag]:
    """Grade "low" the later save that a harmless mark explains, and name the mark.

    New flags are built, the ones received are not modified.

    Example:
        [META_DOCUMENT_MODIFIED high], a "COPIE" watermark on the page
        -> [META_DOCUMENT_MODIFIED low, STRUCT_ACROBAT_MARK medium]
    """
    if not any(_explained(f) and f.severity != "low" for f in flags):
        return flags
    marks = find_harmless_marks(pdf_path, saved)
    if not any(map(_by_acrobat, flags)):
        marks.pop(("blackout", ""), None)   # nothing says the black boxes are Acrobat's
    if not marks:
        return flags
    return ([replace(f, severity="low", message=f.message + " (explained by a mark laid in Acrobat)")
             if _explained(f) else f for f in flags]
            + [replace(finding(CODE, kind, text, page), severity="medium") for (kind, text), page in marks.items()])
