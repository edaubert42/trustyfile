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
"""

import re
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from typing import Optional

import fitz

from src.models import Flag, ModuleResult
from src.extractors.pdf_extractor import PDFData
from src.modules.coherence.document_day import dates, document_days
from src.modules.coherence.sheet import Sheet, read_sheet
from src.modules.content import extract_siret, extract_french_vat, extract_siren, validate_siren_checksum
from src.modules.shared.iban import extract_iban
from src.modules.shared.page_rows import normalize

logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class CompanyInfo:
    """
    Information about a company from official registries.

    Attributes:
        siren: 9-digit SIREN number
        siret: 14-digit SIRET number (if available)
        name: Official company name
        trade_name: Commercial name (nom commercial)
        address: Registered address
        postal_code: Postal code
        city: City
        status: Company status (active, closed, etc.)
        legal_form: Legal form (SARL, SAS, SA, etc.)
        creation_date: Company creation date
        closure_date: Closure date (if closed)
    """
    siren: str
    siret: Optional[str] = None
    name: Optional[str] = None
    trade_name: Optional[str] = None
    address: Optional[str] = None
    postal_code: Optional[str] = None
    city: Optional[str] = None
    status: Optional[str] = None  # "active", "closed"
    legal_form: Optional[str] = None
    creation_date: Optional[str] = None
    closure_date: Optional[str] = None


# =============================================================================
# POTENTIAL SIREN EXTRACTION (XXX XXX XXX patterns)
# =============================================================================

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


# =============================================================================
# ANNUAIRE DES ENTREPRISES API (French Company Registry - FREE, NO AUTH)
# =============================================================================

# This API is free and doesn't require authentication!
# Documentation: https://recherche-entreprises.api.gouv.fr/docs/
# Source: https://github.com/annuaire-entreprises-data-gouv-fr/search-api

ANNUAIRE_API_BASE = "https://recherche-entreprises.api.gouv.fr"

# One registry call, and all the calls of one analysis together. A whole
# analysis is stopped after 60 s (src/web/limited.py): without a shared budget,
# a slow registry would make a normal document "too complex".
CALL_TIMEOUT_S = 10
REGISTRY_BUDGET_S = 15
# time.monotonic() at which the running analysis's budget ends; None outside one.
_registry_deadline: ContextVar[float | None] = ContextVar("registry_deadline", default=None)


def _registry_get(url: str, **kwargs):
    """
    ``requests.get`` within what is left of the analysis's registry budget.

    Example:
        >>> _registry_get(f"{ANNUAIRE_API_BASE}/search", params={"q": "732829320"})
        <Response [200]>

    Raises:
        requests.Timeout: the budget is spent (no request is sent), or this
            request was too slow. The callers report the number as unverified.
    """
    import requests

    timeout = CALL_TIMEOUT_S
    deadline = _registry_deadline.get()
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise requests.Timeout("registry time budget spent")
    return requests.get(url, timeout=timeout, **kwargs)


def _company_status(company: dict, establishment: dict) -> str:
    """
    "active" or "closed" for the company, not for one of its establishments.

    A company that moved keeps its old SIRET on documents for a while: that
    establishment is closed ("F") while the company is active ("A"). Only the
    company's own state says whether it still trades. The establishment's
    state is the fallback when the registry leaves the company's out.

    Example:
        >>> _company_status({"etat_administratif": "A"}, {"etat_administratif": "F"})
        'active'
        >>> _company_status({"etat_administratif": "C"}, {"etat_administratif": "A"})
        'closed'
        >>> _company_status({}, {"etat_administratif": "F"})
        'closed'
    """
    state = company.get("etat_administratif") or establishment.get("etat_administratif")
    return "active" if state == "A" else "closed"


def _closing_date(company: dict, establishment: dict) -> str | None:
    """The day the company closed, "2023-12-31". The one of the establishment when the registry gives no other."""
    closed = str(company.get("date_fermeture") or establishment.get("date_fermeture") or "")
    try:
        return date.fromisoformat(closed).isoformat()
    except ValueError:
        return None


def _document_day(pdf_data: PDFData) -> date | None:
    """The latest day the document may have been made. When it does not say it clearly, the latest date it prints.

    A document printed again keeps its first day: the other one is that of the copy.
    """
    try:
        with fitz.open(pdf_data.file_path) as doc:
            sheet = read_sheet(doc)
    except Exception:
        sheet = Sheet(tuple(normalize(text) for text in pdf_data.text_by_page))
    # Not said: the date read may be the one of an older document it speaks of
    if (days := document_days(sheet)) and days.said:
        return days.first if days.reprinted else days.last
    return max((day for row in sheet.rows for day, _, _ in dates(row)), default=None)


def _closed_company_flags(pdf_data: PDFData, company: CompanyInfo, label: str, number: str, **details) -> list[Flag]:
    """The finding on a company that was closed before the month of the document.

    Not to the day: the last pay slip or invoice of a company covers the month it closed in.
    A date nobody can read, in the registry or on the page, does not clear the document.
    """
    if company.status != "closed":
        return []
    made = _document_day(pdf_data)
    if made and company.closure_date and made.isoformat()[:7] <= company.closure_date[:7]:
        return []
    return [Flag(
        severity="high",
        code="EXTERNAL_COMPANY_CLOSED",
        message=f"Company with {label} {number} is closed/inactive",
        details={
            label.lower(): number,
            "company_name": company.name,
            "status": company.status,
            "closure_date": company.closure_date,
            **details,
        }
    )]


def verify_siret_annuaire(siret: str) -> tuple[CompanyInfo | None, str | None]:
    """
    Verify a SIRET number against the Annuaire des Entreprises API.

    This API is FREE and doesn't require authentication!

    Args:
        siret: 14-digit SIRET number

    Returns:
        Tuple of (CompanyInfo, error_message)
        - If successful: (CompanyInfo, None)
        - If not found: (None, "SIRET not found")
        - If error: (None, error_message)

    Example:
        >>> info, error = verify_siret_annuaire("55208131766522")
        >>> print(info.name)
        "ELECTRICITE DE FRANCE"
    """
    try:
        import requests
    except ImportError:
        return None, "requests library not installed"

    try:
        # Search by SIRET - use the number directly, not with prefix
        # The API searches across all fields including SIRET
        url = f"{ANNUAIRE_API_BASE}/search"
        params = {"q": siret}

        response = _registry_get(url, params=params)

        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])

            if not results:
                return None, f"SIRET {siret} not found in registry"

            # Search through results to find exact SIRET match
            matching_company = None
            matching_etablissement = None

            for company in results:
                # Check siege
                siege = company.get("siege", {})
                if siege.get("siret") == siret:
                    matching_company = company
                    matching_etablissement = siege
                    break

                # Check matching_etablissements
                for etab in company.get("matching_etablissements", []):
                    if etab.get("siret") == siret:
                        matching_company = company
                        matching_etablissement = etab
                        break

                if matching_etablissement:
                    break

                # Check if SIREN matches (SIRET = SIREN + NIC)
                if company.get("siren") == siret[:9]:
                    matching_company = company
                    matching_etablissement = siege
                    # Don't break - keep looking for exact SIRET match

            if not matching_company:
                return None, f"SIRET {siret} not found in registry"

            company = matching_company
            if not matching_etablissement:
                matching_etablissement = company.get("siege", {})

            # Build CompanyInfo
            info = CompanyInfo(
                siren=company.get("siren"),
                siret=siret,
                name=company.get("nom_complet"),
                trade_name=company.get("nom_raison_sociale"),
                address=matching_etablissement.get("adresse"),
                postal_code=matching_etablissement.get("code_postal"),
                city=matching_etablissement.get("libelle_commune"),
                status=_company_status(company, matching_etablissement),
                legal_form=company.get("nature_juridique"),
                creation_date=company.get("date_creation"),
                closure_date=_closing_date(company, matching_etablissement),
            )
            return info, None

        elif response.status_code == 404:
            return None, f"SIRET {siret} not found in registry"
        elif response.status_code == 429:
            return None, "API rate limit exceeded (try again later)"
        else:
            return None, f"API error: HTTP {response.status_code}"

    except requests.Timeout:
        return None, "API timeout (server too slow)"
    except requests.RequestException as e:
        return None, f"API request failed: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def verify_siren_annuaire(siren: str) -> tuple[CompanyInfo | None, str | None]:
    """
    Verify a SIREN number against the Annuaire des Entreprises API.

    Args:
        siren: 9-digit SIREN number

    Returns:
        Tuple of (CompanyInfo, error_message)
    """
    try:
        import requests
    except ImportError:
        return None, "requests library not installed"

    try:
        # Search by SIREN - use the number directly
        url = f"{ANNUAIRE_API_BASE}/search"
        params = {"q": siren}

        response = _registry_get(url, params=params)

        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])

            if not results:
                return None, f"SIREN {siren} not found in registry"

            company = results[0]
            siege = company.get("siege", {})

            info = CompanyInfo(
                siren=company.get("siren"),
                siret=siege.get("siret"),
                name=company.get("nom_complet"),
                trade_name=company.get("nom_raison_sociale"),
                address=siege.get("adresse"),
                postal_code=siege.get("code_postal"),
                city=siege.get("libelle_commune"),
                status=_company_status(company, siege),
                legal_form=company.get("nature_juridique"),
                creation_date=company.get("date_creation"),
                closure_date=_closing_date(company, siege),
            )
            return info, None

        elif response.status_code == 404:
            return None, f"SIREN {siren} not found in registry"
        else:
            return None, f"API error: HTTP {response.status_code}"

    except requests.Timeout:
        return None, "API timeout"
    except requests.RequestException as e:
        return None, f"API request failed: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


# =============================================================================
# VIES API (EU VAT Validation)
# =============================================================================

# VIES (VAT Information Exchange System) is free and doesn't require authentication
VIES_WSDL = "https://ec.europa.eu/taxation_customs/vies/checkVatService.wsdl"


def verify_vat_vies(vat_number: str) -> tuple[dict | None, str | None]:
    """
    Verify a VAT number against the EU VIES system.

    VIES is free and doesn't require authentication.

    Args:
        vat_number: VAT number with country prefix (e.g., "FR03552081317")

    Returns:
        Tuple of (result_dict, error_message)
        - If valid: ({"valid": True, "name": "...", "address": "..."}, None)
        - If invalid: ({"valid": False}, None)
        - If error: (None, error_message)
    """
    # Extract country code and number
    if len(vat_number) < 3:
        return None, "VAT number too short"

    country_code = vat_number[:2].upper()
    vat_num = vat_number[2:]

    try:
        import requests
    except ImportError:
        return None, "requests library not installed"

    # VIES provides a REST-like endpoint (simpler than SOAP)
    # We'll use the web form endpoint which returns JSON-like data
    try:
        url = "https://ec.europa.eu/taxation_customs/vies/rest-api/ms/{}/vat/{}".format(
            country_code, vat_num
        )

        # VIES is notoriously flaky — retry once if it returns invalid
        import time
        for attempt in range(2):
            response = _registry_get(url)

            if response.status_code == 200:
                data = response.json()
                is_valid = data.get("isValid", False)

                if is_valid or attempt == 1:
                    return {
                        "valid": is_valid,
                        "name": data.get("name"),
                        "address": data.get("address"),
                        "country_code": country_code,
                        "vat_number": vat_num,
                    }, None

                # First attempt returned invalid — wait and retry
                # VIES often returns false negatives under load
                time.sleep(1)
            else:
                return {"valid": False, "reason": "VIES lookup failed"}, None

    except requests.Timeout:
        return None, "VIES API timeout"
    except requests.RequestException as e:
        return None, f"VIES API request failed: {e}"
    except Exception as e:
        return None, f"VIES verification error: {e}"


# =============================================================================
# IBAN VERIFICATION
# =============================================================================

# Common French bank codes (first 4 chars of BIC/SWIFT)
# Used to resolve the actual bank name from BIC since the API's "name" field
# returns the account holder name, not the bank name
BANK_CODES = {
    "SOGE": "Société Générale",
    "AGRI": "Crédit Agricole",
    "BNPA": "BNP Paribas",
    "CMCI": "Crédit Mutuel - CIC",
    "CRLY": "Crédit Lyonnais (LCL)",
    "CEPA": "Caisse d'Épargne",
    "BPCE": "BPCE (Banque Populaire)",
    "PSSTFRPP": "La Banque Postale",
    "CCBP": "Banque Populaire",
    "BRED": "BRED Banque Populaire",
    "REVO": "Revolut",
    "TRZO": "Wise (TransferWise)",
    "CMCIFR2A": "Crédit Mutuel",
    "COBADEFF": "Commerzbank",
    "DEUTDE": "Deutsche Bank",
    "INGB": "ING",
    "ABNA": "ABN AMRO",
    "BOUS": "Boursorama",
    "AXAB": "AXA Banque",
    "MOEY": "Monabanq",
    "NORT": "Banque du Nord",
    "HSBC": "HSBC",
    "BARCGB": "Barclays",
}


def _resolve_bank_name(bic_data: dict) -> str | None:
    """
    Resolve the actual bank name from BIC/SWIFT data.

    The API's "name" field returns the account holder, not the bank.
    We use the bankCode (first 4 chars of BIC) to look up the real bank name.

    Args:
        bic_data: BIC object from the IBAN API response

    Returns:
        Bank name if found, None otherwise
    """
    bic = (bic_data.get("bic") or "").upper()
    bank_code = bic_data.get("bankCode", "").upper()

    # Try exact BIC match first (e.g. PSSTFRPP for La Banque Postale)
    if bic in BANK_CODES:
        return BANK_CODES[bic]

    # Try BIC prefix match (e.g. BARCGB for Barclays)
    for code, name in BANK_CODES.items():
        if len(code) > 4 and bic.startswith(code):
            return name

    # Try 4-letter bank code (most common)
    if bank_code in BANK_CODES:
        return BANK_CODES[bank_code]

    return None


def verify_iban_api(iban: str, api_key: str | None = None) -> tuple[dict, str | None]:
    """
    Validate an IBAN LOCALLY (ISO 7064 mod-97). No network call — Phase 0
    removes the anyapi.io upload that leaked banking data off the machine.
    `api_key` is accepted for signature compatibility and ignored.
    """
    cleaned = "".join(iban.split()).upper()
    try:
        # Move first 4 chars to the end, convert letters A=10..Z=35, mod 97 == 1.
        rearranged = cleaned[4:] + cleaned[:4]
        digits = "".join(str(int(c, 36)) if c.isalpha() else c for c in rearranged)
        valid = int(digits) % 97 == 1
    except (ValueError, TypeError):
        valid = False
    return (
        {"valid": valid, "iban": cleaned, "countryCode": cleaned[:2], "bic": None},
        None,
    )


# =============================================================================
# COMPANY NAME MATCHING
# =============================================================================

def normalize_company_name(name: str) -> str:
    """
    Normalize a company name for comparison.

    Removes common variations like:
    - Legal form suffixes (SA, SAS, SARL, etc.)
    - Punctuation and extra spaces
    - Case differences

    Args:
        name: Company name

    Returns:
        Normalized name for comparison
    """
    if not name:
        return ""

    name = name.upper()

    # Remove legal form suffixes
    legal_forms = [
        r"\bSA\b", r"\bSAS\b", r"\bSARL\b", r"\bEURL\b",
        r"\bSNC\b", r"\bSCI\b", r"\bSCOP\b", r"\bSEL\b",
        r"\bGIE\b", r"\bSE\b", r"\bSCA\b",
    ]
    for form in legal_forms:
        name = re.sub(form, "", name)

    # Remove punctuation
    name = re.sub(r"[^\w\s]", "", name)

    # Normalize whitespace
    name = " ".join(name.split())

    return name.strip()


def company_names_match(name1: str, name2: str, threshold: float = 0.8) -> bool:
    """
    Check if two company names match, allowing for minor variations.

    Uses a simple similarity check based on common words.

    Args:
        name1: First company name
        name2: Second company name
        threshold: Minimum similarity score (0.0 to 1.0)

    Returns:
        True if names are similar enough
    """
    n1 = normalize_company_name(name1)
    n2 = normalize_company_name(name2)

    if not n1 or not n2:
        return False

    # Exact match after normalization
    if n1 == n2:
        return True

    # Check word overlap
    words1 = set(n1.split())
    words2 = set(n2.split())

    if not words1 or not words2:
        return False

    # Calculate Jaccard similarity
    intersection = len(words1 & words2)
    union = len(words1 | words2)

    similarity = intersection / union if union > 0 else 0

    return similarity >= threshold


# =============================================================================
# SEVERITY POINTS
# =============================================================================

SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


# =============================================================================
# MAIN ANALYSIS FUNCTION
# =============================================================================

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
