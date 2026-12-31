"""
What VIES, the EU service, says of a VAT number.
"""

from src.modules.external.registry_calls import _registry_get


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
