"""
English sentences: dates, company and bank identifiers, identity documents.
"""

from src.summary.wording import _references_sentence

SENTENCES: dict[str, callable] = {
    "CONTENT_FAR_FUTURE_DATE": lambda f: (
        f"A date far in the future was found"
        f" ({f.details.get('date', '')})"
        f"{' near: ' + f.details.get('context', '') if f.details and f.details.get('context') else ''}."
        if f.details else "A date far in the future was found in the document."
    ),
    "CONTENT_VERY_OLD_DATE": lambda f: (
        "A suspiciously old date (before 2000) was found in the document."
    ),
    "CONTENT_ANACHRONISM_SERVICE": lambda f: (
        "The service date comes after the invoice date, which is inconsistent."
    ),
    "CONTENT_ANACHRONISM_DUE": lambda f: (
        "The due date is before the invoice date, which is inconsistent."
    ),
    "CONTENT_ANACHRONISM_ORDER": lambda f: (
        "The order date comes after the invoice date, which is inconsistent."
    ),
    "CONTENT_FUTURE_DOCUMENT_DATE": lambda f: (
        "The document date is in the future."
    ),
    "CONTENT_DATE_CREATION_MISMATCH": lambda f: (
        "The file was created after the date written in it — usually a "
        "duplicate or a document downloaded again later."
        if f.details and f.details.get("direction") == "created_after"
        else "The file was created before the date written in it: unusual, "
             "and the typical sign of a date that was changed."),
    "CONTENT_EXPIRED_DOCUMENT": lambda f: (
        "The document refers to a validity period that has already expired."),
    "CONTENT_INVALID_SIRET": lambda f: (
        f"The SIRET number ({f.details.get('siret', 'unknown')}) has an invalid checksum."
        if f.details else "A SIRET number with invalid checksum was found."
    ),
    "CONTENT_INVALID_SIREN": lambda f: (
        f"The SIREN number ({f.details.get('siren', 'unknown')}) has an invalid checksum."
        if f.details else "A SIREN number with invalid checksum was found."
    ),
    "CONTENT_INVALID_VAT": lambda f: (
        f"The VAT number ({f.details.get('vat', 'unknown')}) is invalid."
        if f.details else "An invalid VAT number was found."
    ),
    "CONTENT_SIREN_VAT_MISMATCH": lambda f: (
        "The SIREN number derived from the VAT number does not match "
        "the SIREN/SIRET found in the document."
    ),
    "CONTENT_MISSING_COMPANY_ID": lambda f: (
        "No SIRET, SIREN, or RCS number was found, which is required "
        "on French invoices."
    ),
    "CONTENT_INCONSISTENT_REFERENCES": lambda f: (
        _references_sentence(f.details.get("unique_references"), "en")
        if f.details else "Inconsistent reference numbers were found."
    ),
    "CONTENT_REFERENCE_DATE_MISMATCH": lambda f: (
        "The invoice reference number does not match the invoice date."
    ),
    "EXTERNAL_SIRET_NOT_FOUND": lambda f: (
        f"The SIRET number ({f.details.get('siret', 'unknown')}) was not found "
        f"in the official French registry."
        if f.details else "A SIRET number was not found in the official registry."
    ),
    "EXTERNAL_SIREN_NOT_FOUND": lambda f: (
        f"The SIREN number ({f.details.get('siren', 'unknown')}) was not found "
        f"in the official French registry."
        if f.details else "A SIREN number was not found in the official registry."
    ),
    "EXTERNAL_COMPANY_CLOSED": lambda f: (
        f"The company \"{f.details.get('company_name', 'unknown')}\" is registered "
        f"as closed/inactive"
        + (f" since {f.details['closure_date']}." if f.details.get("closure_date") else ".")
        if f.details else "The company is registered as closed/inactive."
    ),
    "EXTERNAL_COMPANY_NAME_MISMATCH": lambda f: (
        f"The company name in the document does not match the official registry "
        f"(expected \"{f.details.get('name_in_registry', 'unknown')}\")."
        if f.details else "The company name does not match the official registry."
    ),
    "EXTERNAL_VAT_INVALID": lambda f: (
        f"The VAT number ({f.details.get('vat', 'unknown')}) is invalid "
        f"according to the EU VIES system."
        if f.details else "A VAT number is invalid according to EU VIES."
    ),
    "CONTENT_FOREIGN_IBAN_FR_ISSUER": lambda f: (
        f"A French company asks to be paid only on a foreign account (IBAN "
        f"{(f.details or {}).get('iban', '')}). Check it with the company, by a number you already have."
    ),
    "CONTENT_INVALID_IBAN": lambda f: (
        f"The IBAN {f.details['iban']} printed on the document fails its mod-97 "
        "check digits — a typo or a fabricated account number."
        if f.details and f.details.get("iban")
        else "An IBAN printed on the document fails its check digits."
    ),
    "CONTENT_INVALID_NIR": lambda f: (
        f"The social security number {f.details['nir']} on the document fails its "
        "two-digit key — a typo or a fabricated number."
        if f.details and f.details.get("nir")
        else "A social security number on the document fails its check key."
    ),
    "EXTERNAL_IBAN_INVALID": lambda f: (
        "A bank account number (IBAN) printed on the document fails its "
        "checksum — it cannot be a real account."),
    "EXTERNAL_IBAN_VERIFICATION_FAILED": lambda f: (
        "The bank account number (IBAN) could not be verified."),
    # The raw API error (proxy, timeout, HTTP status) stays in the server log:
    # it is meaningless to the reader and leaks internals.
    "EXTERNAL_SIRET_VERIFICATION_FAILED": lambda f: (
        f"The official company register could not be reached to check SIRET "
        f"{(f.details or {}).get('siret', '')} — this says nothing about the "
        f"document; try again later."),
    "EXTERNAL_SIREN_VERIFICATION_FAILED": lambda f: (
        f"The official company register could not be reached to check SIREN "
        f"{(f.details or {}).get('siren', '')} — this says nothing about the "
        f"document; try again later."),
    "EXTERNAL_VAT_VERIFICATION_FAILED": lambda f: (
        f"The EU VAT service (VIES) could not be reached to check "
        f"{(f.details or {}).get('vat', '')} — this says nothing about the "
        f"document; try again later."),
    # The identity module writes its MRZ messages in French only: without these
    # sentences, English readers would see French.
    "MRZ_DOC_NUMBER_CHECK_FAIL": lambda f: (
        "The ID document number fails its MRZ check digit — genuine documents "
        "cannot fail this."),
    "MRZ_DOB_CHECK_FAIL": lambda f: (
        "The date of birth fails its MRZ check digit."),
    "MRZ_DOB_IMPOSSIBLE": lambda f: (
        "The date of birth encoded in the MRZ is impossible."),
    "MRZ_EXPIRY_CHECK_FAIL": lambda f: (
        "The expiry date fails its MRZ check digit."),
    "MRZ_DOCUMENT_EXPIRED": lambda f: (
        "The identity document is expired."),
    "MRZ_OPTIONAL_CHECK_FAIL": lambda f: (
        "The MRZ optional-data field fails its check digit."),
    "MRZ_FINAL_CHECK_FAIL": lambda f: (
        "The MRZ global check digit fails — the machine-readable zone has "
        "been altered or mistyped."),
    "MRZ_INVALID_SEX": lambda f: (
        "The MRZ sex field holds an invalid value."),
    "MRZ_DOC_TYPE_UNEXPECTED": lambda f: (
        "The MRZ document-type code does not match this kind of document."),
    "MRZ_PASSPORT_TYPE_UNUSUAL": lambda f: (
        "The passport MRZ type code is unusual."),
    "MRZ_ISSUER_FORMAT_INVALID": lambda f: (
        "The MRZ issuing-country code is malformed."),
    "MRZ_NAME_FORMAT_INVALID": lambda f: (
        "The MRZ name field is malformed."),
    "MRZ_NATIONALITY_FORMAT_INVALID": lambda f: (
        "The MRZ nationality code is malformed."),
    "MRZ_DOC_NUMBER_FORMAT_INVALID": lambda f: (
        "The MRZ document number is malformed."),
    "MRZ_CNI_TYPE_UNEXPECTED": lambda f: (
        "The French ID card MRZ type code is unexpected."),
    "MRZ_CNI_OPTIONAL2_NOT_EMPTY": lambda f: (
        "A French ID card MRZ field that must be empty is not."),
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH": lambda f: (
        "The US passport-card issuer field contradicts the document type."),
    "MRZ_US_VALIDITY_PERIOD_UNEXPECTED": lambda f: (
        "The US document's validity period is not the standard one."),
    "MRZ_VALIDITY_PERIOD_UNUSUAL": lambda f: (
        "The document's validity period is unusual for its type."),
}
