"""
The files attached to a PDF: a structured e-invoice is expected, another file is not.
"""

import logging

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.pdf_objects import attachment_info

logger = logging.getLogger(__name__)

# Filenames used by the EU e-invoice standards for their embedded XML payload.
# Their presence marks a legitimate structured e-invoice (see check_embedded_files).
_EINVOICE_XML_NAMES = frozenset({
    "factur-x.xml", "zugferd-invoice.xml", "xrechnung.xml", "order-x.xml", "cii.xml",
})
# "ubl" covers the OTHER EN 16931 syntax (OASIS UBL, used by Peppol), e.g.
# "UBL-Invoice-2.1.xml" — as legitimate an e-invoice payload as Factur-X CII.
_EINVOICE_XML_KEYWORDS = ("factur-x", "facturx", "zugferd", "xrechnung", "order-x", "ubl")


def is_einvoice_attachment(name: str) -> bool:
    """True if `name` is a recognised EU e-invoice XML payload (Factur-X etc.).

    Matches the standard filenames exactly, plus any *.xml whose name contains a
    known e-invoice keyword (covers vendor variants like 'ZUGFeRD-invoice.xml').
    """
    n = (name or "").lower()
    if not n.endswith(".xml"):
        return False
    return n in _EINVOICE_XML_NAMES or any(k in n for k in _EINVOICE_XML_KEYWORDS)


def check_embedded_files(pdf_path: str) -> list[Flag]:
    """
    Check for embedded files in the PDF.

    Embedded files can be used to hide:
    - Malware
    - Additional documents
    - Executable code

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of flags if embedded files found
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
        try:
            # Get embedded files
            embedded_count = doc.embfile_count()

            embedded_files = []
            for i in range(embedded_count):
                info = attachment_info(doc, i)
                embedded_files.append({
                    "name": info.get("name", "unknown"),
                    "size": info.get("size", 0),
                })
        finally:
            doc.close()

        if embedded_count > 0:
            # Classify each embedded file. IMPORTANT (security): the decision is
            # PER FILE, never per document — a recognised e-invoice XML excuses
            # only ITSELF, never other payloads riding along beside it. The threat
            # is hidden ACTIVE or OPAQUE content, so:
            #   - dangerous : active-content extensions -> always critical
            #   - einvoice  : the required Factur-X/ZUGFeRD/XRechnung XML -> never flagged
            #   - benign    : transparent doc/image companions (delivery note, logo) —
            #                 expected in an e-invoice, not flagged there
            #   - opaque    : archives / blobs / unknown types -> always surfaced
            # NOTE: extension-based typing can be spoofed (rename a blob to .pdf).
            # That residual is accepted: trustyfile never opens/executes attachments,
            # and every executable or opaque payload is still surfaced or blocked.
            # Pure executables: ~zero legit rate inside an invoice → critical.
            executable_extensions = ['.exe', '.js', '.jse', '.vbs', '.bat', '.cmd',
                                     '.ps1', '.dll', '.jar', '.scr', '.com', '.msi',
                                     '.hta', '.wsf', '.lnk']
            # Macro-enabled Office documents are common malware carriers, but
            # accounts-payable workflows DO attach legit macro spreadsheets
            # (reconciliation/order templates) → high, not critical
            # (2026-07 judge panel).
            macro_office_extensions = ['.docm', '.xlsm', '.xlsb', '.xlam', '.xltm',
                                       '.dotm', '.pptm', '.potm']
            dangerous_extensions = executable_extensions + macro_office_extensions
            benign_companion_extensions = ['.pdf', '.xml', '.txt', '.csv', '.png',
                                           '.jpg', '.jpeg', '.tif', '.tiff', '.gif']

            def _ext_in(name: str, exts: list) -> bool:
                return any(name.lower().endswith(ext) for ext in exts)

            dangerous_files = [f for f in embedded_files if _ext_in(f["name"], dangerous_extensions)]
            einvoice_files = [f for f in embedded_files if is_einvoice_attachment(f["name"])]
            companion_files = [f for f in embedded_files
                               if not _ext_in(f["name"], dangerous_extensions)
                               and not is_einvoice_attachment(f["name"])]

            if dangerous_files:
                # Executable/active content is dangerous regardless of any
                # factur-x.xml sitting next to it — the allowlist never excuses it.
                only_macro = all(_ext_in(f["name"], macro_office_extensions)
                                 for f in dangerous_files)
                flags.append(Flag(
                    severity="high" if only_macro else "critical",
                    code="STRUCT_EMBEDDED_FILES",
                    message=("PDF contains embedded macro-enabled Office file(s) (active content)"
                             if only_macro else
                             "PDF contains embedded executable files (malware risk!)"),
                    details={"file_count": len(dangerous_files), "files": dangerous_files,
                             "warning": "Embedded active content is dangerous."},
                ))
            elif einvoice_files:
                # Recognised structured e-invoice. Transparent document/image
                # companions are expected; only OPAQUE payloads are surfaced (low),
                # so a hidden blob can never ride along unflagged.
                opaque = [f for f in companion_files
                          if not _ext_in(f["name"], benign_companion_extensions)]
                if opaque:
                    flags.append(Flag(
                        severity="low",
                        code="STRUCT_EMBEDDED_FILES",
                        message=f"e-invoice carries {len(opaque)} opaque attachment(s)",
                        details={"file_count": len(opaque), "files": opaque,
                                 "warning": "Opaque (non-document) attachment in an e-invoice — review."},
                    ))
                else:
                    logger.info("e-invoice with recognised XML + document companions — not flagged")
            elif companion_files:
                # Non-e-invoice PDF with unexplained embedded files — original suspicion.
                flags.append(Flag(
                    severity="high",
                    code="STRUCT_EMBEDDED_FILES",
                    message=f"PDF contains {len(companion_files)} embedded file(s)",
                    details={"file_count": len(companion_files), "files": companion_files,
                             "warning": "Embedded files in invoices are suspicious."},
                ))

    except Exception as e:
        logger.error(f"Error checking embedded files: {e}")

    return flags
