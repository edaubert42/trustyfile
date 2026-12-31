"""
Module A: PDF Metadata Analysis

This module analyzes PDF metadata to detect signs of document manipulation.

What we check:
1. Producer/Creator software - Is it a known online converter?
2. Date consistency - Was the document modified long after creation?
3. Future dates - Is the creation date in the future? (clock manipulation)
4. Missing metadata - Professional documents usually have metadata

Severity levels:
- low: Minor concern, might be legitimate
- medium: Worth investigating
- high: Strong indicator of manipulation
- critical: Almost certainly manipulated

One file per subject; this one runs the checks.
"""
from src.extractors.pdf_extractor import PDFData
from src.models import Flag, ModuleResult
from src.modules.metadata.erased_names import earlier_names, erased_names_flag
from src.modules.metadata.file_dates import check_malformed_dates
from src.modules.metadata.missing import check_missing_metadata
from src.modules.metadata.producers import check_producer, check_virtual_printer

# How many points to deduct for each severity level
SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def check_erased_names(pdf_data: PDFData) -> list[Flag]:
    """
    Judge the software an earlier version of the file names, when the last one hides it.

    Example:
        A file made by iLovePDF, whose metadata were then erased with exiftool:
        [META_NAMES_ERASED, META_ONLINE_CONVERTER]
    """
    producer, creator = pdf_data.metadata.producer, pdf_data.metadata.creator
    try:
        earlier = earlier_names(pdf_data.file_path, producer, creator)
    except OSError:
        return []
    if earlier is None:
        return []
    known = {flag.code for flag in check_producer(producer, creator)}
    found = [flag for flag in check_producer(*earlier) if flag.code not in known]
    for flag in found:
        flag.details["read_in"] = "earlier version"
    return [erased_names_flag(producer, creator, earlier), *found]


def analyze_metadata(pdf_data: PDFData) -> ModuleResult:
    """
    Main function: Analyze PDF metadata for signs of manipulation.

    This is the entry point called by the main analyzer.
    It runs all checks and combines results into a ModuleResult.

    Args:
        pdf_data: Extracted PDF data from pdf_extractor

    Returns:
        ModuleResult with score, flags, and confidence

    Example:
        >>> from src.extractors.pdf_extractor import extract_pdf_data
        >>> pdf_data = extract_pdf_data("invoice.pdf")
        >>> result = analyze_metadata(pdf_data)
        >>> print(f"Score: {result.score}, Flags: {len(result.flags)}")
    """
    all_flags = []

    # Run all checks
    all_flags.extend(check_producer(
        pdf_data.metadata.producer,
        pdf_data.metadata.creator,
    ))

    all_flags.extend(check_virtual_printer(
        pdf_data.metadata.producer,
        pdf_data.metadata.creator,
    ))

    all_flags.extend(check_erased_names(pdf_data))

    # Date checks (creation vs modification gap) are now in structure module
    # because they relate to document modifications, not metadata quality

    all_flags.extend(check_missing_metadata(pdf_data.raw_metadata))
    all_flags.extend(check_malformed_dates(pdf_data.raw_metadata))

    # PyMuPDF had to REPAIR the file structure to open it. Sloppy producers
    # emit malformed PDFs, but hand-edited bytes are the classic cause —
    # a medium note (2026-07 audit: the extractor computed this signal and
    # nothing consumed it).
    if getattr(pdf_data, "is_repaired", False):
        all_flags.append(Flag(
            severity="medium",
            code="META_DOCUMENT_REPAIRED",
            message="PDF structure was broken and had to be repaired to open",
            details={"explanation": "The file's internal structure did not parse "
                                    "cleanly — either a sloppy generator or "
                                    "hand-edited file bytes."},
        ))

    # Calculate score: start at 100, subtract points for each flag
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]

    # Score can't go below 0
    score = max(0, score)

    # Calculate confidence
    # High confidence if we have metadata to analyze
    # Low confidence if metadata is missing (we can't say much)
    has_producer = bool(pdf_data.metadata.producer or pdf_data.metadata.creator)
    has_dates = bool(pdf_data.metadata.creation_date)

    if has_producer and has_dates:
        confidence = 1.0  # We have everything we need
    elif has_producer or has_dates:
        confidence = 0.7  # Partial information
    else:
        confidence = 0.3  # Very little to analyze

    return ModuleResult(
        module="metadata",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
