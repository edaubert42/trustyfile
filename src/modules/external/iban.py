"""
An IBAN: its check digits, computed here without any network call, and the name of its bank.
"""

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
