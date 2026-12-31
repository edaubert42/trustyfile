"""
A PDF turned into an editable document, then exported again by OnlyOffice.

To change a PDF in a word processor, OnlyOffice first turns it into a document. To keep
each line as wide as it was, it gives almost every line its own space between letters,
or takes the smallest one off (-0.05 point), and these spaces stay in the PDF exported
at the end. A document written in a word processor has none, or the same one everywhere
(a title with wide letters). A spreadsheet places its letters one by one: unevenly, or
with one space for each font and size. So the spaces are compared within a font and size.

Measured 2026-12-31 on what OnlyOffice 10 exports: 37 of 37 PDFs turned into a document
and back are seen, and none of 88 Word files of the web (public docx-corpus). An 89th was
itself a converted PDF: 1,478 text boxes, 44 different spaces.

Known limit: a document whose own style takes 0.05 point off every letter, or a sheet all
in Consolas 11, looks the same as a converted PDF. So the file is only to be checked.
"""
import logging
import statistics
from collections import defaultdict

import fitz  # PyMuPDF

from src.models import Flag

logger = logging.getLogger(__name__)

CODE = "PROVENANCE_PDF_CONVERTED"
MAX_PAGES = 3
MIN_LETTERS = 5             # gaps between letters of a line, to know its space
EVEN = 0.6                  # of these gaps are the same, or the letters were placed one by one
UNIT = 0.05                 # points: a twentieth, the smallest space of a word processor
MIN_SHARE = 0.5             # of the lines have a space
MIN_SPACES = 3              # different spaces in one font and size


def _letter_space(span: dict) -> float | None:
    """Points added between two letters of a line: 0.0 when uneven, None when it is too short to tell.

    The middle value, so that a pair the font itself brings closer ("AV") does not count.

    Example:
        "TOTAL TTC" typed with letters 2 points apart -> 2.0
    """
    gaps = [after[2][0] - before[2][0] - (before[3][2] - before[3][0])      # start to start, less the letter
            for before, after in zip(span["chars"], span["chars"][1:]) if 32 not in (before[0], after[0])]
    if len(gaps) < MIN_LETTERS or span["dir"] != (1, 0):
        return None
    space = statistics.median(gaps)
    even = sum(abs(gap - space) <= 0.02 for gap in gaps) >= EVEN * len(gaps)
    return round(space, 2) if even else 0.0


def check_converted_pdf(pdf_path: str, producer: str | None) -> list[Flag]:
    """Flag a file exported by OnlyOffice whose lines were made wider or narrower one by one.

    Never raises: a file that cannot be read gives no flag.
    """
    if not (producer or "").startswith("ONLYOFFICE"):
        return []
    try:
        with fitz.open(pdf_path) as doc:
            found = [((span["font"], round(span["size"], 1)), _letter_space(span)) for page in doc.pages(0, min(doc.page_count, MAX_PAGES))
                     for span in page.get_texttrace()]
    except Exception as exc:
        logger.warning("converted_pdf: could not read %s: %s", pdf_path, exc)
        return []
    lines = [(style, space) for style, space in found if space is not None]
    spaced = [space for _, space in lines if abs(space) >= UNIT]
    if not spaced or len(spaced) < MIN_SHARE * len(lines):
        return []
    by_style = defaultdict(set)
    for style, space in lines:
        if abs(space) >= UNIT:
            by_style[style].add(space)
    if max(map(len, by_style.values())) < MIN_SPACES and statistics.mode(spaced) != -UNIT:
        return []
    return [Flag(
        severity="medium", code=CODE,
        message=f"A PDF turned into a document, then exported by OnlyOffice: {len(spaced)} of {len(lines)} lines have their own letter space",
        details={"detected_tool": "OnlyOffice", "spaces": len(set(spaced)), "spaced_lines": len(spaced), "lines": len(lines)})]
