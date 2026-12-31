"""
Module C: Visual Analysis

This module analyzes visual elements of the PDF:
1. QR codes - decode and verify URLs match expected domain; payment codes
   must agree with the page (payment_qr.py), also those the file keeps in an
   image and no page shows (kept_payment_qr.py)
2. Watermarks - detect "SPECIMEN", "COPY", "DRAFT", etc.
3. Converter watermarks - visible "Created with iLovePDF" text
4. Leftovers of a generator - "null", "######", "«Adresse_2»" (leftovers.py)

How it works:
- Convert PDF pages to images using PyMuPDF
- Scan images for QR codes using OpenCV's QRCodeDetector
- Search text for watermark patterns
- Check if QR URLs match the document's claimed sender

One file per subject; this one runs the checks.
"""
import logging

from src.extractors.pdf_extractor import PDFData
from src.models import ModuleResult
from src.modules.visual.kept_payment_qr import check_kept_payment_qr
from src.modules.visual.leftovers import check_leftovers
from src.modules.visual.payment_qr import check_payment_qr
from src.modules.visual.qr_codes import (
    check_qr_amounts, check_qr_codes, extract_qr_codes_from_pdf, extract_sender_domains,
)
from src.modules.visual.watermarks import check_converter_watermarks

logger = logging.getLogger(__name__)

SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def analyze_visual(
    pdf_data: PDFData,
    expected_domains: list[str] | None = None,
    check_qr: bool = True,
) -> ModuleResult:
    """
    Analyze visual elements of the PDF.

    Args:
        pdf_data: Extracted PDF data
        expected_domains: Expected sender domains for QR code validation
        check_qr: Whether to check QR codes (slower, requires image processing)

    Returns:
        ModuleResult with score, flags, and confidence
    """
    all_flags = []
    full_text = "\n".join(pdf_data.text_by_page)

    # Check converter watermarks only (iLovePDF, trial version, etc.)
    # Status watermarks (COPY, SPECIMEN, DRAFT) are disabled because
    # these words appear too often in normal document text (e.g. "Duplicata"
    # on a driving license) causing false positives.
    all_flags.extend(check_converter_watermarks(full_text))
    all_flags.extend(check_leftovers(pdf_data))

    # Check QR codes
    if check_qr:
        try:
            qr_codes = extract_qr_codes_from_pdf(pdf_data.file_path)

            if qr_codes:
                # Try to auto-detect expected domains if not provided
                if not expected_domains:
                    expected_domains = extract_sender_domains(full_text)

                all_flags.extend(check_qr_codes(
                    qr_codes,
                    expected_domains=expected_domains,
                    document_text=full_text,
                ))
                all_flags.extend(check_qr_amounts(qr_codes, full_text))
                all_flags.extend(check_payment_qr(
                    [(qr.page, qr.data) for qr in qr_codes], full_text))
            all_flags.extend(check_kept_payment_qr(
                pdf_data.file_path, [qr.data for qr in qr_codes], full_text))

        except Exception as e:
            logger.warning(f"QR code detection failed: {e}")
            # Don't fail the whole module, just skip QR checking

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Calculate confidence
    # Higher confidence if we could check QR codes
    if check_qr:
        confidence = 0.9
    else:
        confidence = 0.7

    return ModuleResult(
        module="visual",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
