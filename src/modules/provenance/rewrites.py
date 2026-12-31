"""
A file saved again by a library or an editor after the software it names had written it.
"""

import re

from src.models import Flag
from src.modules.provenance.fingerprint import Classification

# -----------------------------------------------------------------------------
# Rewrite engines (2026-11-13)
# -----------------------------------------------------------------------------
# Libraries that write a whole PDF again in one pass. They never put their own
# name in the Producer field: the copy keeps the Producer of the file it came
# from. So when the bytes are theirs and the Producer names something else, the
# file was written a second time after the named software produced it. That
# one pass is also how a forger wipes an edit's traces (date gap, XMP packet,
# earlier revisions), see tests/test_corpus_rewrite.py.
#
# The rule reads the bytes, never the Producer's good faith: a file that says
# "PyMuPDF" or names nothing is treated like one under an unknown name. The
# Producer is free text, so an exemption for "honest" names would be a
# one-line way around the rule.
#
# These entries match on the header bytes alone (the converter flags above
# need the trailer too). Measured on the local corpus, 2026-11-13: of 176
# legitimate files, 0 start with PyMuPDF's bytes and 1 with qpdf's (a notice
# exported from Chrome, not an issued document); after a rewrite, 12 of 12
# forged copies do.
#
# Structural tool (key of the signature table) -> name shown to the reader.
REWRITE_ENGINES: dict[str, str] = {"pymupdf": "PyMuPDF", "qpdf": "qpdf", "pdftk": "pdftk"}

# Engines whose rewrite of a KNOWN tool's file counts as a provenance break
# (PROVENANCE_FILE_REWRITTEN, SUSPICIOUS on an issued document). qpdf and pdftk
# are left out on purpose: they are a routine last step in legitimate pipelines
# (web optimisation, password removal, OCRmyPDF, filled forms), so they only cap
# the band at REVIEW (PROVENANCE_WRITER_UNVERIFIED).
_BREAKING_REWRITE_ENGINES = frozenset({"pymupdf"})

# Libraries behind browser-based editors that also generate honest documents
# (point-of-sale receipts, scanner exports). Only a contradiction counts: no
# PROVENANCE_WRITER_UNVERIFIED for them. Measured 2026-12: 0 of 211 legit
# files have their bytes under an incompatible known Producer.
#
# Structural tool -> (name shown to the reader, writers compatible with it).
# Chromium and Skia ship PDFium, so their names do not contradict its bytes.
# PDFium comes from Foxit's code and inherited its header bytes, so Foxit's
# name does not contradict them either.
_CONTRADICTION_ENGINES: dict[str, tuple[str, frozenset[str]]] = {
    "pdf_lib": ("pdf-lib", frozenset({"pdf-lib"})),
    "pdfium": ("PDFium", frozenset({"pdfium", "chromium", "skia", "foxit"})),
}

# Names that only the program's own PDF export writes: Word, Excel, LibreOffice, a
# browser... never print through Ghostscript under them. Left out: what a PDF printer
# (PDFCreator, Bullzip, PDF24) copies from a print job ("PScript5.dll", "Microsoft Word").
_OWN_EXPORT_RE = re.compile(
    r"Microsoft® |Acrobat PDFMaker|(?:Writer|Calc|Impress|Pages|Numbers)$|LibreOffice \d|"
    r"Crystal Reports$|Powered By Crystal|Adobe Illustrator [\w. ]+\((?:Windows|Macintosh)\)|"
    r"wkhtmltopdf|Mozilla/|Chromium$|Skia/PDF")

# Software that writes PDF files with its own writer, never through MuPDF or
# qpdf. A Producer naming one of these on a file laid out by a rewrite engine
# is a contradiction, not a guess. A name outside this list ("Acme Billing
# 2.1") proves nothing: an application built on PyMuPDF may sign its files
# with its own name, and those cannot be told apart from a rewritten copy.
KNOWN_WRITERS: tuple[str, ...] = (
    # Adobe, Microsoft, office suites
    "adobe", "acrobat", "distiller", "microsoft", "libreoffice", "openoffice",
    # Browsers and operating systems
    "skia", "chromium", "quartz", "qt", "wkhtmltopdf", "cairo", "pdfium",
    # Server-side libraries behind billing software
    "itext", "itextsharp", "reportlab", "fop", "pdfbox", "jasperreports",
    "weasyprint", "tcpdf", "fpdf", "dompdf", "mpdf", "pdfkit", "pdflib",
    "pdf-lib", "aspose", "pdfsharp", "migradoc", "openpdf", "pypdf",
    "abcpdf", "windev", "typst", "prince",
    # TeX
    "pdftex", "xetex", "luatex", "latex",
    # Converters and editors (they have their own flags; listed so that the
    # rewrite is seen too)
    "ghostscript", "pdftools", "foxit", "nitro", "canva", "ilovepdf",
    "smallpdf", "sejda",
    # E-invoice toolkits and business suites
    "intarsys", "mustangproject", "sap", "sage", "oracle", "quickbooks", "xero",
    # Report generators, layout software and PDF printers. Each measured on 14,240
    # honest public files (2026-12-30): 8 files or more under its name, and at most
    # one with the bytes of a rewrite engine. Left out: EO.Pdf (it ships PDFium)
    # and the scanners (PFU, Ricoh, Konica Minolta), which write with PDFium.
    "crystal reports", "powered by crystal", "activereports", "developer express",
    "dynapdf", "amyuni", "quarkxpress", "corel", "antenna house", "prawn", "pdfplot",
    "pdfcreator", "bullzip", "dopdf", "primopdf", "pdffactory", "pdf architect",
    "nuance", "scansoft",
)
# One regex, whole words only: "sage" must not match inside "message".
_KNOWN_WRITER_RE = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(w) for w in KNOWN_WRITERS) + r")(?![a-z])"
)

# Master PDF Editor writes its name and version on the second line of each file it
# saves ("%MPE4.3", "%MPE-5.43", "%%MPE3.52") and leaves the Producer as it was.
_MASTER_PDF_EDITOR_RE = re.compile(rb"%PDF-\d\.\d\s+%{1,2}MPE-?\d")

# What pdftk writes when it joins pages: its own name, and that of its copy of iText.
# Such a file hides nothing. Unlike PyMuPDF, pdftk never makes a document itself.
_PDFTK_OWN_NAMES = ("pdftk", "itext-paulo")


def _named_known_writer(claimed: str) -> str | None:
    """Return the known PDF writer named in a Producer/Creator string, if any.

    Args:
        claimed: Producer and Creator joined, already casefolded.

    Examples:
        >>> _named_known_writer("adobe pdf library 19.8 acrobat pdfmaker 19")
        'adobe'
        >>> _named_known_writer("qt 4.8.7 wkhtmltopdf 0.12.6")
        'qt'
        >>> _named_known_writer("acme billing 2.1") is None
        True
        >>> _named_known_writer("message router") is None   # "sage" inside a word
        True
    """
    match = _KNOWN_WRITER_RE.search(claimed)
    return match.group(1) if match else None


def _build_contradiction_flags(cls: Classification, producer: str | None,
                               creator: str | None) -> list[Flag]:
    """Flag pdf-lib or PDFium bytes under another known writer's Producer.

    Only the Producer is read: the Creator names the authoring application,
    which may honestly differ from the library that wrote the file.

    Examples:
        >>> cls = Classification("pdf_lib", "native_generator", 1.0, ("header_magic",))
        >>> [f.code for f in _build_contradiction_flags(cls, "ReportLab PDF Library", None)]
        ['PROVENANCE_FILE_REWRITTEN']
        >>> _build_contradiction_flags(cls, "Acme Billing 2.1", "Microsoft Word")
        []
    """
    engine, compatible = _CONTRADICTION_ENGINES[cls.tool]
    named = _KNOWN_WRITER_RE.findall((producer or "").casefold())
    if not named or compatible.intersection(named):
        return []
    return [_rewritten_flag(cls, engine, producer.strip(), {
        "structural_tool": cls.tool, "engine": engine,
        "claimed_producer": producer, "claimed_creator": creator,
        "matched_features": list(cls.matched_features), "known_writer": named[0],
    })]


def _rewritten_flag(cls: Classification, engine: str, stated: str,
                    details: dict) -> Flag:
    """Build the PROVENANCE_FILE_REWRITTEN flag shared by every engine."""
    return Flag(
        severity="high",
        code="PROVENANCE_FILE_REWRITTEN",
        message=(f"The metadata names '{stated}', but the file was written "
                 f"by {engine}: it was written again after it was produced"),
        details=details,
    )


def _build_ghostscript_flags(cls: Classification, producer: str | None,
                             creator: str | None) -> list[Flag]:
    """Flag Ghostscript's bytes under the name of a program that exports its own PDF files.

    Most honest files written by Ghostscript come from a PDF printer; those names prove
    nothing. REVIEW at most: Ghostscript is also used to make a file smaller.

    Examples:
        >>> cls = Classification("ghostscript", "optimizer", 1.0, ("header_magic",))
        >>> flag = _build_ghostscript_flags(cls, "GPL Ghostscript 9.50", "Writer")[0]
        >>> flag.code, flag.details["reason"], flag.details["first_writer"]
        ('PROVENANCE_WRITER_UNVERIFIED', 'rewritten', 'Writer')
        >>> _build_ghostscript_flags(cls, "GPL Ghostscript 9.05", "PDFCreator Version 1.7.1")
        []
    """
    names = [(n or "").strip() for n in (creator, producer)]
    first = next((n for n in names if _OWN_EXPORT_RE.match(n)), None)
    if first is None:
        return []
    return [Flag(
        severity="low",
        code="PROVENANCE_WRITER_UNVERIFIED",
        message=(f"The file was written by Ghostscript, but it names '{first}', which writes "
                 f"its own PDF files, so its origin cannot be verified"),
        details={"structural_tool": cls.tool, "engine": "Ghostscript",
                 "claimed_producer": producer, "claimed_creator": creator,
                 "matched_features": list(cls.matched_features),
                 "first_writer": first, "reason": "rewritten"},
    )]


def build_rewrite_flags(cls: Classification, producer: str | None,
                        creator: str | None) -> list[Flag]:
    """Flag a file whose bytes were laid out by a rewrite engine.

    pdf-lib and PDFium follow _build_contradiction_flags. Decision table for a
    REWRITE_ENGINES tool (PyMuPDF, qpdf or pdftk), where every file gets one flag,
    except one that says pdftk wrote it:

      PyMuPDF + Producer/Creator names a KNOWN_WRITERS tool
          -> PROVENANCE_FILE_REWRITTEN (high). That tool did not write these
             bytes: the file was written again afterwards.
      anything else
          -> PROVENANCE_WRITER_UNVERIFIED (low). The origin cannot be checked.
             details["reason"] says why:
               "rewritten"     qpdf or pdftk under a known tool's name: a certain
                               rewrite, by a tool legitimate pipelines also use
               "unknown_name"  a name that cannot be checked against the bytes
                               (an app built on the library, or a rewrite)
               "no_name"       no Producer and no Creator at all

    Ghostscript follows _build_ghostscript_flags.

    The band consequences live in src/scoring.py (PROVENANCE_BREAK_CODES and
    UNVERIFIED_ORIGIN_CODES); this function only states what the file shows.

    Args:
        cls: Result of classify() for the file.
        producer: The /Producer metadata string, or None.
        creator: The /Creator metadata string, or None.

    Returns:
        A list holding zero or one Flag.

    Examples:
        >>> cls = Classification("pymupdf", "native_generator", 1.0, ("header_magic",))
        >>> [f.code for f in build_rewrite_flags(cls, "Adobe PDF Library 19.8", None)]
        ['PROVENANCE_FILE_REWRITTEN']
        >>> flag = build_rewrite_flags(cls, "Acme Billing 2.1", None)[0]
        >>> flag.code, flag.details["reason"]
        ('PROVENANCE_WRITER_UNVERIFIED', 'unknown_name')
        >>> word = Classification("microsoft_word", "office", 1.0, ("header_magic",))
        >>> build_rewrite_flags(word, "Microsoft Word", None)
        []
    """
    if cls.confidence < 1.0:
        return []
    if cls.tool in _CONTRADICTION_ENGINES:
        return _build_contradiction_flags(cls, producer, creator)
    if cls.tool == "ghostscript":
        return _build_ghostscript_flags(cls, producer, creator)
    if cls.tool not in REWRITE_ENGINES:
        return []
    engine = REWRITE_ENGINES[cls.tool]
    claimed = f"{producer or ''} {creator or ''}".casefold().strip()
    stated = (producer or creator or "").strip()   # shown to the reader

    if cls.tool == "pdftk" and any(name in claimed for name in _PDFTK_OWN_NAMES):
        return []

    known = _named_known_writer(claimed)
    details = {"structural_tool": cls.tool, "engine": engine,
               "claimed_producer": producer, "claimed_creator": creator,
               "matched_features": list(cls.matched_features)}

    if known and cls.tool in _BREAKING_REWRITE_ENGINES:
        return [_rewritten_flag(cls, engine, stated,
                                {**details, "known_writer": known})]

    if known:
        reason = "rewritten"
    elif claimed:
        reason = "unknown_name"
    else:
        reason = "no_name"
    names = f"names '{stated}'" if stated else "names no software"
    return [Flag(
        severity="low",
        code="PROVENANCE_WRITER_UNVERIFIED",
        message=(f"The file was written by {engine}, a general-purpose PDF "
                 f"tool; its metadata {names}, so its origin cannot be verified"),
        details={**details, "reason": reason},
    )]


def check_editor_header(raw: bytes, producer: str | None, creator: str | None) -> list[Flag]:
    """Flag a file whose first lines name the PDF editor that saved it.

    Same finding as an editor named by the metadata: anyone may save an honest
    file with it, so the document is to be checked, not accused. When the metadata
    names the editor too, the metadata module has already said it.

    Examples:
        >>> [f.code for f in check_editor_header(b"%PDF-1.7\\r\\n%MPE4.3\\r\\n", "Skia/PDF m90", None)]
        ['META_PDF_EDITOR']
        >>> check_editor_header(b"%PDF-1.7\\n%\\xe2\\xe3\\xcf\\xd3\\n", "Skia/PDF m90", None)
        []
    """
    name = "Master PDF Editor"
    if not _MASTER_PDF_EDITOR_RE.match(raw) or name.lower() in f"{producer} {creator}".lower():
        return []
    return [Flag(severity="medium", code="META_PDF_EDITOR",
                 message=f"The first lines of the file name the PDF editor that saved it: {name}",
                 details={"producer": producer, "creator": creator, "detected_tool": name, "read_in": "header"})]
