"""
Module B: Content Analysis

This module analyzes the TEXT content of a PDF to detect:
1. Impossible dates (February 30, future dates for old invoices)
2. Anachronisms (service date after invoice date)
3. Duplicate or inconsistent amounts
4. Suspicious patterns in reference numbers
5. Missing or invalid legal mentions (SIRET, VAT, RCS)

How it works:
- Extract all dates from the text
- Try to identify what each date represents (invoice date, service date, due date)
- Check if the dates make logical sense together
- Look for amount inconsistencies
- Extract and validate French company legal information
"""

from src.extractors.pdf_extractor import PDFData
from src.models import ModuleResult
from src.modules.content.amount_words import check_amount_in_words
from src.modules.content.amounts import check_duplicate_amounts, extract_amounts
from src.modules.content.bank_account import check_foreign_iban, check_iban_validity, french_issuer
from src.modules.content.check_digits import (
    is_valid_french_vat, is_valid_iban, is_valid_nir, is_valid_rib, is_valid_siren, is_valid_siret,
    rib_key, validate_french_vat, validate_rib_key, validate_siren_checksum, validate_siret_checksum)
from src.modules.content.company_ids import (
    check_legal_mentions, extract_french_vat, extract_rcs, extract_siren, extract_siret)
from src.modules.content.creation_date import check_date_vs_creation
from src.modules.content.date_checks import check_date_logic, check_future_document_date, check_impossible_dates
from src.modules.content.date_formats import (
    find_abbreviated_month_dates, find_french_dates, find_numeric_dates, parse_french_date)
from src.modules.content.dates import (
    ExtractedDate, _has_own_date_label, extract_dates_from_text, fold_accents, identify_date_type)
from src.modules.content.nir import check_nir_validity, extract_nir
from src.modules.content.references import (
    check_reference_consistency, check_reference_date_match, extract_all_invoice_references,
    extract_date_from_reference, extract_invoice_reference)

# Point deductions for each severity
SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def analyze_content(pdf_data: PDFData) -> ModuleResult:
    """
    Main function: Analyze document content for inconsistencies.

    This is the entry point called by the main analyzer.

    Args:
        pdf_data: Extracted PDF data from pdf_extractor

    Returns:
        ModuleResult with score, flags, and confidence
    """
    all_flags = []

    # Combine all pages into one text for analysis
    full_text = "\n".join(pdf_data.text_by_page)

    # Skip analysis if no text content
    if not full_text.strip():
        return ModuleResult(
            module="content",
            flags=[],
            score=100,
            confidence=0.1,  # Very low confidence - we couldn't analyze anything
        )

    # Extract all dates from full document
    dates = extract_dates_from_text(full_text)

    # Extract dates from first page only for establishment date checks.
    # The establishment date (e.g. "Paris, le 06/01/2026") is always on page 1.
    # Using all pages would flag irrelevant dates (birth dates, old issue dates).
    first_page_text = pdf_data.text_by_page[0] if pdf_data.text_by_page else ""
    first_page_dates = extract_dates_from_text(first_page_text)

    # Run date checks
    all_flags.extend(check_impossible_dates(dates))
    all_flags.extend(check_date_logic(dates))
    all_flags.extend(check_future_document_date(first_page_dates, full_text))

    # Check document date vs PDF creation date (first page only)
    all_flags.extend(check_date_vs_creation(first_page_dates, pdf_data.metadata.creation_date,
                                            pdf_data.metadata.producer))

    # Run amount checks
    all_flags.extend(check_duplicate_amounts(full_text))
    all_flags.extend(check_amount_in_words(full_text))

    # Run invoice reference checks
    all_flags.extend(check_reference_date_match(full_text, dates))
    all_flags.extend(check_reference_consistency(full_text))

    # Run legal mentions checks (French company information)
    all_flags.extend(check_legal_mentions(full_text))

    # Local IBAN mod-97 validation (default, no network)
    all_flags.extend(check_iban_validity(full_text))
    all_flags.extend(check_foreign_iban(full_text))
    all_flags.extend(check_nir_validity(full_text))

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Calculate confidence based on what we found
    # If we found dates we could classify, confidence is higher
    classified_dates = [d for d in dates if d.date_type is not None]

    if len(classified_dates) >= 2:
        confidence = 0.9  # Good data to work with
    elif len(dates) >= 2:
        confidence = 0.7  # Found dates but couldn't classify
    elif len(dates) == 1:
        confidence = 0.5  # Minimal data
    else:
        confidence = 0.3  # No dates found

    return ModuleResult(
        module="content",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
