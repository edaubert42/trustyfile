"""The entry points: scan a PDF, compare each 2D-Doc with its text, raise the flags."""


import logging

from src.models import Flag, ModuleResult
from src.modules.twod_doc import crypto as twod_doc_crypto
from src.modules.twod_doc.compare import verify_2d_doc_against_pdf
from src.modules.twod_doc.datamatrix import PYLIBDMTX_AVAILABLE
from src.modules.twod_doc.flags import _POSITIVE_CODES, _flags_from_verification, _signature_flags
from src.modules.twod_doc.model import TwoDocVerificationResult
from src.modules.twod_doc.scan import FITZ_AVAILABLE, fitz, scan_pdf_for_2d_doc
from src.modules.twod_doc.other_document import check_other_document


logger = logging.getLogger(__package__)


def verify_pdf_with_2d_doc(pdf_path: str) -> list[TwoDocVerificationResult]:
    """
    Complete verification: scan PDF for 2D-DOC and verify against visible text.

    This is the main entry point for document verification. It:
    1. Scans the PDF for 2D-DOC barcodes
    2. Extracts visible text from the PDF
    3. Compares each 2D-DOC against the visible text

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of TwoDocVerificationResult objects (one per 2D-DOC found)

    Example:
        >>> results = verify_pdf_with_2d_doc("avis_impot.pdf")
        >>> for result in results:
        ...     if not result.overall_match:
        ...         print("FRAUD DETECTED!")
    """
    if not FITZ_AVAILABLE:
        logger.error("PyMuPDF not available")
        return []

    # Step 1: Scan for 2D-DOC barcodes
    twod_docs = scan_pdf_for_2d_doc(pdf_path)
    if not twod_docs:
        logger.info("No 2D-DOC found in PDF")
        return []

    # Step 2: Extract visible text from PDF
    try:
        doc = fitz.open(pdf_path)
        try:
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
        finally:
            doc.close()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        return []

    # Step 3: Verify each 2D-DOC
    results = []
    for twod_doc in twod_docs:
        result = verify_2d_doc_against_pdf(twod_doc, full_text)
        results.append(result)

    return results


# =============================================================================
# SCORED MODULE WRAPPER (audit item 14)
# =============================================================================


def analyze_twod_doc(pdf_data, identity: bool = False) -> ModuleResult:
    """Scored module: cross-check 2D-Doc barcodes against the visible text.

    Neutral ("silence, not suspicion") whenever there is nothing to check:
    extraction failed, pylibdmtx missing, or no 2D-Doc present — most
    documents carry none, and absence is never evidence. A DataMatrix that
    fails 2D-Doc parsing is also NOT flagged (shipping labels are DataMatrix
    too; scan_pdf_for_2d_doc already drops non-2D-Doc payloads).

    Never raises: any scan failure degrades to a neutral low-confidence
    result (the analyzer's crash isolation is the backstop, not the plan).
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)
    if not PYLIBDMTX_AVAILABLE:
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)

    try:
        twod_docs = scan_pdf_for_2d_doc(pdf_data.file_path, identity=identity)
    except Exception as exc:
        logger.warning("twod_doc: scan failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)

    if not twod_docs:
        # Scanned and found nothing checkable — same convention as arithmetic.
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.3)

    pages = getattr(pdf_data, "text_by_page", []) or []
    text = "\n".join(pages)
    flags: list[Flag] = []
    signature_checks: list[dict] = []
    signed: list[dict] = []             # what each valid code signs (letter_template)
    for td in twod_docs:
        try:
            td_flags = _flags_from_verification(verify_2d_doc_against_pdf(td, text))
        except Exception as exc:
            logger.warning("twod_doc: verification failed: %s", exc)
            continue

        # Cryptographic layer: verify the barcode's ECDSA signature against
        # the committed ANTS certificate store (offline). Never raises.
        try:
            check = twod_doc_crypto.verify_twod_doc_signature(td)
            signature_checks.append({
                "ca_id": check.ca_id, "cert_id": check.cert_id,
                "status": check.status, "detail": check.detail,
            })
            td_flags.extend(_signature_flags(check, td_flags))
            if any(f.code == "TWOD_DOC_SIGNATURE_VALID" for f in td_flags):
                signed.append({"page": td.page, "values": [f.value for f in td.fields if f.value]})
        except Exception as exc:
            logger.warning("twod_doc: signature check failed: %s", exc)

        flags.extend(td_flags)

    # All the codes come from one page (the scan stops at the first that has some).
    # Types are numbered per perimeter, and only perimeter "01" is in our table.
    page = twod_docs[0].page
    other_document = check_other_document(
        [td.header.document_type for td in twod_docs if td.header.perimeter in (None, "01")],
        "".join(pages[page:page + 1]))
    if other_document:
        # A forger's own bill has a valid signature, their name and their address.
        flags, signed = [f for f in flags if f.code not in _POSITIVE_CODES] + other_document, []

    score = 100
    for f in flags:
        if f.code in _POSITIVE_CODES:
            continue
        score -= {"low": 5, "medium": 15, "high": 30, "critical": 50}.get(f.severity, 0)
    return ModuleResult(module="twod_doc", flags=flags, score=max(0, score),
                        confidence=1.0,
                        details={"signature_checks": signature_checks, "signed": signed})
