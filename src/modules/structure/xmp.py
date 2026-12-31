"""
The software the XMP packet names, against the one the file declares: a hidden editor.
"""

import logging
import re

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.metadata.producers import HIGHLY_SUSPICIOUS_PRODUCERS
from src.modules.structure.delivery import made_in_one_go

logger = logging.getLogger(__name__)

# Known XMP toolkit signatures and what software they belong to
# The xmptk attribute in XMP metadata reveals which tool last wrote the XMP block
XMP_TOOLKIT_SIGNATURES = {
    "adobe xmp core": "Adobe Acrobat",
    "adobe xmp": "Adobe Acrobat",
    "microsoft": "Microsoft Office",
    "nitro": "Nitro PDF",
    "foxit": "Foxit PDF Editor",
    "pdflib": "PDFlib",
    "itext": "iText (Java PDF library)",
}

# Acrobat is built on Adobe's own C++ toolkit, whose version carries a "-c"
# build number: "5.6-c016", "9.1-c001". Its ports to other languages name Adobe
# as well, and every file their library writes carries that name: Java in iText
# ("5.1.0-jc003"), .NET in Spire.PDF ("6.1.10"). An invoice made by iText and
# never touched came out SUSPICIOUS, "modified with Adobe Acrobat" (2026-12-26).
_ACROBAT_TOOLKIT_RE = re.compile(r"-c\d", re.I)

# PDF libraries that ship a HARDCODED xmptk string in their XMP template, so
# every file they generate claims a toolkit they never ran. TCPDF embeds Adobe's
# 2009 XMP Core string verbatim in its source, which made the check below report
# "created by TCPDF but later modified with Adobe Acrobat" — at HIGH severity —
# for every TCPDF-generated PDF in existence (observed on the known-good
# i2d_NetpresseInvoice.pdf, where it was the document's only ledger entry).
#
# Matching the exact frozen string AND the library's own Producer keeps the
# detection intact: a real edit in Acrobat rewrites the XMP packet with Acrobat's
# current version string, which no longer matches this constant.
#
# Word for Microsoft 365 does the same on its own PDF export (2026-11-12): the
# ANTS 2D-Doc specs, exported from Word and never touched (dates 9 s apart),
# carry this exact string. Acrobat 2019 used it too, so a 2019 Acrobat edit of
# a Word file is missed here; the ModDate check still sees that edit.
XMP_TOOLKIT_LIBRARY_BOILERPLATE: dict[str, str] = {
    "adobe xmp core 4.2.1-c043 52.372728, 2009/01/18-15:08:04": "tcpdf",
    "adobe xmp core 5.6-c016 91.163616, 2018/10/29-16:58:49": "microsoft® word",
}

# Known scanner software signatures (in Producer or Creator fields)
# When a document comes from a scanner and is later opened in Acrobat,
# that's a normal workflow (scan → OCR or view in Acrobat), not tampering.
SCANNER_SIGNATURES = [
    "scansnap",       # Fujitsu ScanSnap
    "pfupdf",         # Fujitsu PFU PDF engine
    "scan",           # Generic "scan" in producer/creator
    "epson",          # Epson scanners
    "canon",          # Canon scanners
    "hp scan",        # HP scanners
    "brother",        # Brother scanners
    "xerox",          # Xerox scanners
    "konica",         # Konica Minolta
    "ricoh",          # Ricoh scanners
    "kyocera",        # Kyocera scanners
    "twain",          # TWAIN scanner interface
    "wia",            # Windows Image Acquisition (scanner)
    "naps2",          # NAPS2 scanning software
    "vuescan",        # VueScan scanning software
    "readiris",       # Readiris OCR/scanner software
    "abbyy",          # ABBYY FineReader (OCR/scan)
    "paperstream",    # Fujitsu PaperStream
]

# Interactive or consumer editors that may name themselves in the XMP fields
# pdf:Producer / xmp:CreatorTool. Each entry: (pattern searched in the XMP
# value, words that make /Info agree with it, name shown to the reader).
# Acrobat's PDFMaker (the Office plug-in) and Distiller are excluded: they
# CREATE files, they do not edit them.
XMP_DECLARED_EDITORS: list[tuple[re.Pattern, tuple[str, ...], str]] = [
    (re.compile(r"acrobat(?!\s*(?:pdfmaker|distiller))", re.I), ("adobe", "acrobat"),
     "Adobe Acrobat"),
    (re.compile(r"foxit", re.I), ("foxit",), "Foxit PDF Editor"),
    (re.compile(r"nitro", re.I), ("nitro",), "Nitro PDF"),
    (re.compile(r"sejda", re.I), ("sejda",), "Sejda"),
    (re.compile(r"ilovepdf", re.I), ("ilovepdf",), "iLovePDF"),
    (re.compile(r"smallpdf", re.I), ("smallpdf",), "Smallpdf"),
    (re.compile(r"pdf-?xchange editor", re.I), ("xchange",), "PDF-XChange Editor"),
    (re.compile(r"pdfelement", re.I), ("pdfelement",), "PDFelement"),
    (re.compile(r"pdfescape", re.I), ("pdfescape",), "PDFescape"),
    (re.compile(r"dochub", re.I), ("dochub",), "DocHub"),
    (re.compile(r"soda ?pdf", re.I), ("soda",), "Soda PDF"),
    (re.compile(r"pdf ?candy", re.I), ("candy",), "PDF Candy"),
    # The other online tools of metadata.HIGHLY_SUSPICIOUS_PRODUCERS
    *((re.compile(name, re.I), (name,), name) for name in (
        "lightpdf", "pdf24", "pdf2go", "combinepdf", "freepdfconvert",
        "raptorpdf", "qwikpdf", "fixmypdf", "cleanpdf")),
]

# pdf:Producer and xmp:CreatorTool, in attribute or element form (same two
# spellings, and same legacy "xap:" prefix, as xmp:CreateDate in xmp_dates.py).
_XMP_TOOL_FIELD_RE = re.compile(
    r"(pdf:Producer|(?:xmp|xap):CreatorTool)"
    r"(?:\s*=\s*[\"']([^\"']*)[\"']|>([^<]*)<)"
)


def _read_catalog_xmp(pdf_path: str) -> str:
    """Return the document-level XMP packet (catalog /Metadata), or "".

    get_xml_metadata() follows the catalog's /Metadata entry only, so the XMP
    embedded in images (a logo exported from Photoshop years ago) is never
    read: it says nothing about the document itself.

    Args:
        pdf_path: path to the PDF.

    Returns:
        The XMP text, "" when absent or when the file cannot be read.

    Example:
        >>> _read_catalog_xmp("/nonexistent.pdf")
        ''
    """
    try:
        doc = fitz.open(pdf_path)
        try:
            return doc.get_xml_metadata() or ""
        finally:
            doc.close()
    except Exception as e:
        # Never crash on a malformed PDF: no XMP read means no flag.
        logger.error(f"Error reading XMP metadata: {e}")
        return ""


def check_xmp_declared_editor(pdf_path: str, producer: str | None,
                              creator: str | None) -> list[Flag]:
    """Flag an editor named in the XMP that /Info does not mention.

    Complements the x:xmptk check: many editors write no toolkit attribute but
    still sign the XMP with pdf:Producer or xmp:CreatorTool.

    Args:
        pdf_path: path to the PDF.
        producer: Producer from /Info.
        creator: Creator from /Info.

    Returns:
        At most one STRUCT_XMP_EDITOR_MISMATCH flag, for the online editor if
        there is one: high, or medium when /Info names a scanner.

    Example:
        /Info says "wkhtmltopdf", XMP says <pdf:Producer>Nitro Pro</pdf:Producer>
        -> one high flag with details["detected_editor"] == "Nitro PDF".
    """
    info = f"{producer or ''} {creator or ''}".lower()
    flags = []
    for match in _XMP_TOOL_FIELD_RE.finditer(_read_catalog_xmp(pdf_path)):
        value = (match.group(2) or match.group(3) or "").strip()
        for pattern, info_words, editor in XMP_DECLARED_EDITORS:
            if pattern.search(value) and not any(w in info for w in info_words):
                flags.append(_xmp_editor_flag(producer, creator, editor, {
                    "xmp_field": match.group(1),
                    "xmp_value": value,
                }))
    return sorted(flags, key=lambda f: not f.details["online_editor"])[:1]


def _xmp_editor_flag(producer: str | None, creator: str | None, editor: str,
                     evidence: dict) -> Flag:
    """Build the STRUCT_XMP_EDITOR_MISMATCH flag, downgraded for scans.

    Args:
        producer: Producer from /Info.
        creator: Creator from /Info.
        editor: name of the editor the XMP reveals.
        evidence: what revealed it, merged into the flag details.

    Returns:
        A high flag, or a medium one when /Info names a scanner.

    Example:
        _xmp_editor_flag("ScanSnap", None, "Adobe Acrobat", {}).severity
        -> "medium"
    """
    original_tool = producer or creator or "unknown"

    # Scanning then opening in an editor (OCR, viewing) is a normal workflow.
    info = f"{(producer or '').lower()} {(creator or '').lower()}"
    is_scanner = any(sig in info for sig in SCANNER_SIGNATURES)

    if is_scanner:
        severity = "medium"
        message = f"Scanned document ({original_tool}) later opened in {editor}"
        explanation = (f"This document was created by a scanner ({original_tool}) and "
                       f"later opened in {editor}. This is a common workflow "
                       f"(scan → OCR or view in Acrobat) and is usually not suspicious.")
    else:
        severity = "high"
        message = f"Document created by {original_tool} but later modified with {editor}"
        explanation = (f"The XMP metadata reveals that {editor} was used to edit "
                       f"this document, even though the Producer field still says "
                       f"'{original_tool}'. This is a strong indicator of "
                       f"post-creation editing.")

    return Flag(
        severity=severity,
        code="STRUCT_XMP_EDITOR_MISMATCH",
        message=message,
        details={
            "original_producer": producer,
            "original_creator": creator,
            **evidence,
            "detected_editor": editor,
            "online_editor": editor.lower().replace(" ", "") in HIGHLY_SUSPICIOUS_PRODUCERS,
            "is_scanned": is_scanner,
            "explanation": explanation,
        },
    )


def check_xmp_toolkit_mismatch(pdf_path: str, producer: str | None, creator: str | None) -> list[Flag]:
    """
    Check if the XMP toolkit reveals a different editor than the Producer/Creator.

    PDF editors like Adobe Acrobat can modify a document without updating the
    Producer or Creator metadata fields. But they always leave their fingerprint
    in the XMP metadata block — specifically in the x:xmptk attribute.

    If the xmptk says "Adobe XMP Core" but the Producer says "wkhtmltopdf",
    it means someone opened the PDF in Acrobat and saved it.

    Args:
        pdf_path: Path to the PDF file
        producer: The Producer field from standard metadata
        creator: The Creator field from standard metadata

    Returns:
        List of flags if a mismatch is detected
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
        try:
            # Find the XMP metadata stream
            xmp_text = None
            xref_len = doc.xref_length()
            for xref in range(1, xref_len):
                try:
                    obj = doc.xref_object(xref)
                    if obj and '/Subtype /XML' in obj:
                        stream = doc.xref_stream(xref)
                        if stream:
                            xmp_text = stream.decode('utf-8', errors='replace')
                            break
                except Exception:
                    continue
            one_go = made_in_one_go(doc)
        finally:
            doc.close()

        if not xmp_text:
            return flags  # No XMP metadata found

        # Extract the xmptk (XMP Toolkit) value
        # Format: x:xmptk="Adobe XMP Core 5.6-c016 91.163616, 2018/10/29"
        import re as re_mod
        match = re_mod.search(r'x:xmptk="([^"]+)"', xmp_text)
        if not match:
            return flags

        xmptk = match.group(1)

        xmptk_lower = xmptk.lower()

        # A library's frozen boilerplate toolkit string is not evidence that the
        # named editor ever touched this file — see XMP_TOOLKIT_LIBRARY_BOILERPLATE.
        # The library is looked for in the XMP as well: a later tool (a stamp, a
        # merge) puts its own name in /Info and leaves the XMP as it was.
        producer_creator = f"{(producer or '').lower()} {(creator or '').lower()}"
        xmp_tools = " ".join((m.group(2) or m.group(3) or "").lower()
                             for m in _XMP_TOOL_FIELD_RE.finditer(xmp_text))
        for boilerplate, library in XMP_TOOLKIT_LIBRARY_BOILERPLATE.items():
            if boilerplate in xmptk_lower:
                if library in f"{producer_creator} {xmp_tools}":
                    return flags
                # TCPDF under another name. Word's string is the one of Adobe's library too.
                one_go = one_go and library != "tcpdf"

        # Check if the toolkit belongs to a known editor
        detected_editor = None
        for signature, editor_name in XMP_TOOLKIT_SIGNATURES.items():
            if signature in xmptk_lower:
                detected_editor = editor_name
                break

        if not detected_editor:
            return flags  # Unknown toolkit, can't determine mismatch
        if detected_editor == "Adobe Acrobat" and not _ACROBAT_TOOLKIT_RE.search(xmptk):
            return flags  # A port of Adobe's toolkit inside another library
        if detected_editor == "Adobe Acrobat" and one_go:
            return flags  # The program that made the file runs Adobe's library

        # Check if this editor is different from the Producer/Creator
        # If the Producer already says "Adobe", then Acrobat in xmptk is expected
        # No mismatch if producer/creator already mentions the same software
        editor_keywords = [detected_editor.lower().split()[0]]  # "adobe", "microsoft", etc.
        if detected_editor == "Adobe Acrobat":
            editor_keywords.append("acrobat")  # "Acrobat Distiller 20.0" is Adobe's too
        if any(keyword in producer_creator for keyword in editor_keywords):
            return flags  # No mismatch — same software

        # Mismatch detected!
        flags.append(_xmp_editor_flag(producer, creator, detected_editor,
                                      {"xmp_toolkit": xmptk}))

    except Exception as e:
        logger.error(f"Error checking XMP toolkit: {e}")

    return flags
