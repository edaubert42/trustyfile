"""
Module D: Font Analysis

This module analyzes fonts used in the PDF to detect signs of editing.

What we check:
1. Font diversity - Too many different fonts suggests amateur editing
2. System fonts - Arial/Calibri in a supposedly professional invoice
3. Font consistency - Same text styled with different fonts
4. Subset fonts - Font names like ABCDEF+Arial indicate embedded subsets

Why fonts matter for fraud detection:
- Professional invoices use consistent, branded fonts
- When someone edits a PDF, they often use available system fonts
- Font mismatches reveal where text was added or modified

One file per subject; this one runs the checks.
"""
from src.extractors.pdf_extractor import PDFData
from src.models import ModuleResult
from src.modules.fonts.font_changes import check_midline_font_changes
from src.modules.fonts.font_choice import (
    check_font_diversity, check_font_embedding, check_mixed_subset_fonts, check_system_fonts,
)
from src.modules.fonts.font_list import extract_fonts_from_pdf
from src.modules.fonts.font_swaps import find_font_swaps

SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def analyze_fonts(pdf_data: PDFData) -> ModuleResult:
    """
    Analyze fonts used in the PDF for signs of manipulation.

    Args:
        pdf_data: Extracted PDF data

    Returns:
        ModuleResult with score, flags, and confidence
    """
    all_flags = []

    # Extract fonts
    fonts = extract_fonts_from_pdf(pdf_data.file_path)

    if not fonts:
        # No fonts found - might be image-only PDF
        return ModuleResult(
            module="fonts",
            flags=[],
            score=100,
            confidence=0.3,  # Low confidence - couldn't analyze
        )

    # Run checks
    all_flags.extend(check_font_diversity(fonts))
    all_flags.extend(check_system_fonts(fonts))
    all_flags.extend(check_font_embedding(fonts))
    all_flags.extend(check_mixed_subset_fonts(fonts))
    all_flags.extend(check_midline_font_changes(pdf_data.file_path))
    all_flags.extend(find_font_swaps(pdf_data.file_path))

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Confidence based on number of fonts analyzed
    if len(fonts) >= 3:
        confidence = 0.9
    elif len(fonts) >= 1:
        confidence = 0.7
    else:
        confidence = 0.3

    return ModuleResult(
        module="fonts",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
