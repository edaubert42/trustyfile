"""
Module F: Embedded Images Analysis

This module analyzes images embedded in the PDF.

What we check:
1. EXIF metadata - Creation date, software, device info
2. Screenshot detection - Screen-sized dimensions, typical aspect ratios
3. Pasted amounts - An amount whose noise is not the noise of the scan around it

Why images matter for fraud detection:
- Screenshots of invoices instead of real PDFs
- Inconsistent image quality reveals editing

One file per kind of check; this one runs them.
"""
import logging

from src.extractors.pdf_extractor import PDFData
from src.models import ModuleResult
from src.modules.images.embedded_images import extract_images_from_pdf
from src.modules.images.exif import check_exif_metadata
from src.modules.images.image_count import check_image_count, check_no_images
from src.modules.images.pasted_amount import check_paste_artifacts
from src.modules.images.screenshot import check_image_only_pdf, check_screenshot_dimensions

logger = logging.getLogger(__name__)

SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def analyze_images(pdf_data: PDFData) -> ModuleResult:
    """
    Analyze images embedded in the PDF for signs of manipulation.

    Args:
        pdf_data: Extracted PDF data

    Returns:
        ModuleResult with score, flags, and confidence
    """
    all_flags = []

    # Extract images
    images = extract_images_from_pdf(pdf_data.file_path)

    # Get text length for context
    text_length = sum(len(page) for page in pdf_data.text_by_page)

    # Run checks
    all_flags.extend(check_screenshot_dimensions(images))
    all_flags.extend(check_image_count(images, pdf_data.page_count))
    all_flags.extend(check_no_images(images, text_length))
    all_flags.extend(check_image_only_pdf(images, text_length, pdf_data.page_count))

    # Paste detection (renders pages as images and analyzes them)
    try:
        all_flags.extend(check_paste_artifacts(pdf_data.file_path))
    except Exception as e:
        logger.warning(f"Paste detection failed: {e}")

    # EXIF checks (audit item 21) — never let a Pillow failure sink the module
    try:
        all_flags.extend(check_exif_metadata(pdf_data.file_path,
                                             pdf_data.metadata.creation_date))
    except Exception as e:
        logger.warning(f"EXIF analysis failed: {e}")

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Confidence based on what we could analyze
    if len(images) > 0:
        confidence = 0.8
    else:
        confidence = 0.5  # No images to analyze

    return ModuleResult(
        module="images",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
