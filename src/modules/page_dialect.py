"""
Page dialect: was the page written by the software the file names?

Each PDF generator draws its pages in its own way: the first operators, the
spacing, the names of the fonts. Chrome opens a page with
".24 0 0 -.24 0 842 cm", TCPDF with "0.57 w 0 J 0 j [] 0 d 0 G 0 g". This
writing survives what changes the metadata or saves the file again, since those
tools copy the page as it is.

A file is reported when BOTH hold:
  - the program it names always draws its own pages, and its writing is on no
    page of the file;
  - the writing of another program is recognised.
An unknown writing is never reported: it can be a version not seen here.

Measured on 7808 PDFs of the web (public research corpus of 2021), 2026-12-26,
half of them kept apart while the patterns were written: 3022 name a program of
_OWN, 60 are reported. 58 are advertising pages made by TCPDF or Dompdf under a
made-up name, 2 were written again by PDFium. None is accused wrongly.

Left out on purpose:
  - macOS ("Quartz PDFContext"): it can add its name to a file without drawing
    the page again ("AppendMode");
  - libraries that take pages in from other files (iText, PDFBox, pdf-lib...);
  - Acrobat: publishers use it to make a Word file accessible, which writes the
    page again. src/modules/acrobat_edit.py reads its real edits;
  - ReportLab as the program named: 2 files on the web are too few to learn
    from, and the test documents drawn by PyMuPDF carry that name.
"""
import logging
import re

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.acrobat_edit import content_streams

logger = logging.getLogger(__name__)

CODE = "PROVENANCE_PAGE_OTHER_WRITER"
MAX_PAGES = 20

# A number of a content stream: "-12.5", ".24". Bounded, so that a page made of
# one endless number cannot slow the search down.
_NUMBER = rb"-?(?:\d{1,7}(?:\.\d{0,20})?|\.\d{1,20})"


def _writing(pattern: bytes) -> re.Pattern[bytes]:
    """Compile a pattern in which N stands for a number."""
    return re.compile(pattern.replace(b"N", _NUMBER))


# TCPDF, FPDF, mPDF and Dompdf share code and are often built on each other: one
# family, never set against itself.
_PHP = "TCPDF/FPDF/Dompdf"

# Programs that write an existing page again. PDFium (behind several editors that
# run in a browser) names its settings "FXE1"; text-replacing scripts put each
# number on a line of its own. They keep a part of the first writing: read first.
_REWRITERS: dict[str, re.Pattern[bytes]] = {
    "PDFium": _writing(rb"/FXE\d+ gs\b"),
    "a text-replacing script": _writing(rb"N\nN\nN\nN\nN\nN\ncm\n"),
}
# Generator -> what only it writes in a page. Tools that clean a file (mutool)
# write "W*" and "n" on two lines: a cleaned page is taken for no other program.
_GENERATORS: dict[str, re.Pattern[bytes]] = {
    "Chrome": _writing(rb"\.\d{1,20} 0 0 -\.\d{1,20} N N cm\nq\nN N N N re\nW\* n\n"),
    "Qt/wkhtmltopdf": _writing(rb"/GSa gs /CSp cs /CSp CS\n"),
    "LibreOffice": _writing(rb"0\.1 w\n(?:/Artifact BMC\n)?q N N N N re\nW\* n\n"),
    "Microsoft Office": _writing(rb"BT\r\n/F\d+ N Tf\r\nN N N N N N Tm\r\n"),
    "Microsoft Print to PDF": _writing(rb"\d\.\d{6} 0\.0{6} 0\.0{6} -\d\.\d{6} N N cm\n"),
    _PHP: _writing(rb"N w \d J \d j \[\] 0 d N G N g\n|[02] J\n(?:0 j\n)?N w\n(?:BT /F|N G\n)"
                   rb"|BT N N Td /F\d+ N Tf  \["),
    "ReportLab": _writing(rb"1 0 0 1 0 0 cm  BT /F\d+ N Tf N TL ET"),
    "jsPDF": _writing(rb"^N w\n0 G\n"),
    "PyMuPDF": _writing(rb"\nq\nBT\n1 0 0 1 N N Tm\n/[^\s/]{1,60} N Tf \[<[0-9a-f]+>\]TJ\nET\nQ\n"),
}

# Producer -> generator, and how it writes, older versions included. Wider than
# _GENERATORS: here a doubt must acquit.
_OWN: tuple[tuple[re.Pattern[str], str, re.Pattern[bytes]], ...] = tuple(
    (re.compile(producer, re.I), program, _writing(writing)) for producer, program, writing in (
        (r"^skia/pdf", "Chrome", rb"(?:\.\d{1,20}|1) 0 0 -(?:\.\d{1,20}|1) N N cm\n"),
        (r"^qt \d|^wkhtmltopdf", "Qt/wkhtmltopdf", rb"/GSa gs /CSp cs /CSp CS\n"),
        (r"^(?:libre|open)office", "LibreOffice", rb"0\.1 w\n|0 w\r?\nq |q N N N N re\s+W\* n\n"),
        (r"^microsoft®? (?:office )?(?:word|excel|powerpoint)", "Microsoft Office",
         rb"BT\r?\n/F\d+ N Tf\r?\nN N N N N N Tm\r?\n"),
        (r"^microsoft: print to pdf", "Microsoft Print to PDF", rb"\d\.\d{6} 0\.0{6} 0\.0{6} -\d\.\d{6} N N cm\n"),
        (r"^(?:gpl|afpl|esp) ghostscript", "Ghostscript", rb"q N 0 0 N 0 0 cm\n"),
        (r"^(?:tcpdf|fpdf|mpdf|dompdf)", _PHP, rb"BT /F\d+ N Tf ET\n|BT N N Td "),
        (r"^weasyprint", "WeasyPrint", rb"1 0 0 -1 0 N cm\n"),
    )
)


def other_page_writer(pdf_path: str, producer: str | None) -> dict[str, str] | None:
    """Say who wrote the pages, when it is not the software named.

    "kind" is "generator" (another program made the page) or "rewritten" (an
    existing page was written again). None when the pages agree with the
    Producer, or when nothing can be said.

    Example:
        A page made by ReportLab in a file that names Microsoft Word:
            {"kind": "generator", "found": "ReportLab", "declared": "Microsoft Office"}
    """
    stated = (producer or "").strip()
    named = next((rest for pattern, *rest in _OWN if pattern.search(stated)), None)
    if named is None:
        return None
    generator, own = named
    found = None
    with fitz.open(pdf_path) as doc:
        for page in doc.pages(0, min(doc.page_count, MAX_PAGES)):
            streams = dict(content_streams(doc, page))
            # Its forms count too: a letterhead tool can put the whole first page in one.
            if any(own.search(stream) for stream in streams.values()):
                return None
            if found is None:
                drawn = b"\n".join(streams[xref] for xref in page.get_contents() if xref in streams)
                found = _writer_of(drawn, generator)
    return {"kind": found[0], "found": found[1], "declared": generator} if found else None


def _writer_of(page: bytes, named: str) -> tuple[str, str] | None:
    """(kind, program) of the writer of a page, leaving out the generator that the file names."""
    for program, writing in _REWRITERS.items():
        if writing.search(page):
            return "rewritten", program
    for program, writing in _GENERATORS.items():
        if program != named and writing.search(page):
            return "generator", program
    return None


def check_page_dialect(pdf_path: str, producer: str | None) -> list[Flag]:
    """Flag a file whose pages were written by another program than the one named.

    Never raises: a file that cannot be read gives no flag.
    """
    try:
        writer = other_page_writer(pdf_path, producer)
    except Exception as exc:
        logger.warning("page_dialect: could not read %s: %s", pdf_path, exc)
        return []
    if writer is None:
        return []
    return [Flag(
        severity="high",
        code=CODE,
        message=f"The metadata names {writer['declared']}, but the page was written by {writer['found']}",
        details=writer,
    )]
