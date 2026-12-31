"""
Module G: External Verification

This module verifies document information against external databases.
It requires internet access and may have rate limits.

What we verify:
1. SIRET/SIREN against INSEE API (French company registry)
2. VAT number against VIES API (EU VAT validation)
3. Company name matches the registered name

IMPORTANT: This module makes network requests and should be optional.
Users may want to skip it for privacy or speed reasons.

One file per kind of check; this one reads the numbers of the document and runs the checks.
"""
import logging
import re
import time

from src.extractors.pdf_extractor import PDFData
from src.models import Flag, ModuleResult
from src.modules.content import extract_french_vat, extract_siren, extract_siret, validate_siren_checksum
from src.modules.external.closed_company import _closed_company_flags
from src.modules.external.company_names import company_names_match
from src.modules.external.company_registry import verify_siren_annuaire, verify_siret_annuaire
from src.modules.external.iban import _resolve_bank_name, verify_iban_api
from src.modules.external.registry_calls import REGISTRY_BUDGET_S, _registry_deadline
from src.modules.external.vat import verify_vat_vies
from src.modules.shared.iban import extract_iban

logger = logging.getLogger(__name__)


def extract_potential_sirens(text: str) -> list[tuple[str, str]]:
    """
    Extract potential SIREN numbers from text based on pattern matching.

    Looks for 9-digit patterns in groups of 3 (XXX XXX XXX) that might be
    SIRENs even without explicit "SIREN" labels. We'll verify them via API.

    Args:
        text: Full document text

    Returns:
        List of (siren, context) tuples
    """
    results = []
    seen = set()

    # Pattern: 3 groups of 3 digits separated by spaces
    # e.g., "732 829 320"
    pattern = r"\b(\d{3})\s+(\d{3})\s+(\d{3})\b"

    for match in re.finditer(pattern, text):
        siren = match.group(1) + match.group(2) + match.group(3)

        if siren in seen:
            continue
        seen.add(siren)

        # Check Luhn checksum first - if invalid, probably not a SIREN
        if not validate_siren_checksum(siren):
            continue

        # Get context
        start = max(0, match.start() - 30)
        end = min(len(text), match.end() + 30)
        context = text[start:end].strip()

        results.append((siren, context))

    return results


SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


def analyze_external(
    pdf_data: PDFData,
    verify_vat: bool = False,
    verify_siret: bool = True,
    verify_iban: bool = False,
    iban_api_key: str | None = None,
    extracted_company_name: str | None = None,
) -> ModuleResult:
    """
    Verify document information against external databases.

    This module requires internet access but NO authentication.
    Uses the free Annuaire des Entreprises API for SIRET verification.

    Args:
        pdf_data: Extracted PDF data
        verify_vat: Whether to verify VAT numbers via VIES
        verify_siret: Whether to verify SIRET via Annuaire des Entreprises
        extracted_company_name: Optional company name from document to compare

    Returns:
        ModuleResult with score, flags, and confidence
    """
    # Starts the budget that every registry call below shares (_registry_get).
    _registry_deadline.set(time.monotonic() + REGISTRY_BUDGET_S)

    all_flags = []
    verified_companies = []  # Collect verified CompanyInfo for display
    verifications_attempted = 0
    verifications_successful = 0

    # Combine all pages
    full_text = "\n".join(pdf_data.text_by_page)

    # Extract legal mentions
    sirets = extract_siret(full_text)
    sirens = extract_siren(full_text)
    vats = extract_french_vat(full_text)
    potential_sirens = extract_potential_sirens(full_text)

    # Verify SIRET numbers via Annuaire des Entreprises (FREE, NO AUTH!)
    if verify_siret:
        for siret, is_checksum_valid, context in sirets:
            if not is_checksum_valid:
                continue  # Already flagged by content module

            verifications_attempted += 1
            company_info, error = verify_siret_annuaire(siret)

            if error:
                logger.warning(f"SIRET verification failed: {error}")
                # Only flag as low severity if it's a network error
                if "not found" in error.lower():
                    # HIGH, not critical (2026-07 judge panel): the negative
                    # comes from a third-party text-search API — registry
                    # indexing lag for newly-registered companies and API
                    # wording drift are real legit trip paths.
                    all_flags.append(Flag(
                        severity="high",
                        code="EXTERNAL_SIRET_NOT_FOUND",
                        message=f"SIRET {siret} not found in official registry",
                        details={"siret": siret, "error": error}
                    ))
                else:
                    all_flags.append(Flag(
                        severity="low",
                        code="EXTERNAL_SIRET_VERIFICATION_FAILED",
                        message=f"Could not verify SIRET {siret}: {error}",
                        details={"siret": siret, "error": error}
                    ))
            elif company_info:
                verifications_successful += 1
                verified_companies.append(company_info)

                all_flags += _closed_company_flags(pdf_data, company_info, "SIRET", siret)

                # Check if company name matches (if provided)
                if extracted_company_name and company_info.name:
                    if not company_names_match(extracted_company_name, company_info.name):
                        all_flags.append(Flag(
                            severity="high",
                            code="EXTERNAL_COMPANY_NAME_MISMATCH",
                            message=f"Company name doesn't match SIRET registry",
                            details={
                                "siret": siret,
                                "name_in_document": extracted_company_name,
                                "name_in_registry": company_info.name,
                            }
                        ))

        # Also verify SIREN numbers (9 digits, e.g., "732 829 320 RCS Lyon")
        # Avoid duplicates: skip SIRENs that are already part of a verified SIRET
        verified_sirens = {siret[:9] for siret, _, _ in sirets}

        for siren, is_checksum_valid, context in sirens:
            if siren in verified_sirens:
                continue  # Already verified via SIRET

            if not is_checksum_valid:
                continue  # Already flagged by content module

            verifications_attempted += 1
            company_info, error = verify_siren_annuaire(siren)

            if error:
                logger.warning(f"SIREN verification failed: {error}")
                if "not found" in error.lower():
                    # HIGH, not critical — same registry-lag/API-wording
                    # rationale as EXTERNAL_SIRET_NOT_FOUND above.
                    all_flags.append(Flag(
                        severity="high",
                        code="EXTERNAL_SIREN_NOT_FOUND",
                        message=f"SIREN {siren} not found in official registry",
                        details={"siren": siren, "error": error}
                    ))
                else:
                    all_flags.append(Flag(
                        severity="low",
                        code="EXTERNAL_SIREN_VERIFICATION_FAILED",
                        message=f"Could not verify SIREN {siren}: {error}",
                        details={"siren": siren, "error": error}
                    ))
            elif company_info:
                verifications_successful += 1
                verified_companies.append(company_info)

                all_flags += _closed_company_flags(pdf_data, company_info, "SIREN", siren)

        # Also verify potential SIRENs (XXX XXX XXX patterns with valid Luhn checksum)
        # These are 9-digit patterns that passed checksum but don't have explicit labels
        already_verified = verified_sirens | {s for s, _, _ in sirens}

        for potential_siren, context in potential_sirens:
            if potential_siren in already_verified:
                continue  # Already verified

            verifications_attempted += 1
            company_info, error = verify_siren_annuaire(potential_siren)

            if error and "not found" in error.lower():
                # Pattern looked like SIREN but not in registry - might be something else
                # Don't flag as critical since it wasn't explicitly labeled as SIREN
                logger.debug(f"Potential SIREN {potential_siren} not found: {error}")
            elif company_info:
                verifications_successful += 1
                verified_companies.append(company_info)
                logger.info(f"Found valid SIREN via pattern matching: {potential_siren} ({company_info.name})")

                all_flags += _closed_company_flags(
                    pdf_data, company_info, "SIREN", potential_siren, detection_method="pattern_matching")

    # Verify VAT numbers via VIES
    if verify_vat:
        for vat, is_checksum_valid, context in vats:
            if not is_checksum_valid:
                continue  # Already flagged by content module

            verifications_attempted += 1
            result, error = verify_vat_vies(vat)

            if error:
                logger.warning(f"VAT verification failed: {error}")
                all_flags.append(Flag(
                    severity="low",
                    code="EXTERNAL_VAT_VERIFICATION_FAILED",
                    message=f"Could not verify VAT {vat}: {error}",
                    details={"vat": vat, "error": error}
                ))
            elif result:
                if result.get("valid"):
                    verifications_successful += 1
                    # VAT is valid - could also check company name match here
                else:
                    all_flags.append(Flag(
                        severity="high",
                        code="EXTERNAL_VAT_INVALID",
                        message=f"VAT number {vat} is not valid according to VIES",
                        details={"vat": vat, "vies_response": result}
                    ))

    # Verify IBAN numbers (local mod-97 check, no network call)
    verified_ibans = []
    if verify_iban and iban_api_key:
        ibans = extract_iban(full_text)

        for iban, is_checksum_valid, context in ibans:
            verifications_attempted += 1
            result, error = verify_iban_api(iban, iban_api_key)

            if error:
                logger.warning(f"IBAN verification failed: {error}")
                all_flags.append(Flag(
                    severity="low",
                    code="EXTERNAL_IBAN_VERIFICATION_FAILED",
                    message=f"Could not verify IBAN {iban[:4]}...{iban[-4:]}: {error}",
                    details={"iban_partial": f"{iban[:4]}...{iban[-4:]}", "error": error}
                ))
            elif result:
                if result.get("valid"):
                    verifications_successful += 1
                    # Extract bank info from BIC data
                    bic_data = result.get("bic") or {}
                    verified_ibans.append({
                        "iban": result.get("iban", iban),
                        "valid": True,
                        "country_code": result.get("countryCode", iban[:2]),
                        "bic": bic_data.get("bic", "")[:8],  # Short format (without branch)
                        "bank_name": _resolve_bank_name(bic_data),
                        "branch_name": bic_data.get("name"),
                    })
                elif "iban" in context.lower():
                    # Invalid according to the API. Only a number labelled
                    # "IBAN" is accused: an unlabelled match can be a meter
                    # point ("Zählpunkt: DE0001...") or a loan number, never
                    # meant as an IBAN. Same rule as content.check_iban_validity.
                    all_flags.append(Flag(
                        severity="high",
                        code="EXTERNAL_IBAN_INVALID",
                        message=f"IBAN {iban[:4]}...{iban[-4:]} is not valid",
                        details={"iban_partial": f"{iban[:4]}...{iban[-4:]}"}
                    ))
                    verified_ibans.append({
                        "iban": iban,
                        "valid": False,
                        "country_code": iban[:2],
                        "bic": None,
                        "bank_name": None,
                        "bank_short_name": None,
                    })

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Calculate confidence based on verifications performed
    if verifications_attempted == 0:
        confidence = 0.1  # No verifications possible
    elif verifications_successful == verifications_attempted:
        confidence = 1.0  # All verifications successful
    else:
        confidence = 0.5 + (0.5 * verifications_successful / verifications_attempted)

    # Serialize verified companies for display in UI
    companies_data = []
    for c in verified_companies:
        companies_data.append({
            "name": c.name,
            "siren": c.siren,
            "siret": c.siret,
            "address": f"{c.address}, {c.postal_code} {c.city}" if c.address else None,
            "status": c.status,
            "legal_form": c.legal_form,
            "creation_date": c.creation_date,
        })

    return ModuleResult(
        module="external",
        flags=all_flags,
        score=score,
        confidence=confidence,
        details={
            "verified_companies": companies_data,
            "verified_ibans": verified_ibans,
        },
    )
