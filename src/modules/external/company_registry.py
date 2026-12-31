"""
What the French company registry says of a SIRET or a SIREN.

It is the API of the Annuaire des Entreprises: free, without authentication.
Documentation: https://recherche-entreprises.api.gouv.fr/docs/
Source: https://github.com/annuaire-entreprises-data-gouv-fr/search-api
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional

from src.modules.external.registry_calls import _registry_get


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


ANNUAIRE_API_BASE = "https://recherche-entreprises.api.gouv.fr"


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
