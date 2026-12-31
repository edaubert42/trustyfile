"""Is this number well formed? SIRET, SIREN, French VAT, IBAN, RIB and NIR: pure checks on one value."""

import re

from src.modules.shared.iban import validate_iban_checksum

# La Poste's single SIREN; its SIRETs follow a rule of their own, see
# validate_siret_checksum.
LA_POSTE_SIREN = "356000000"


def _strip_separators(text: str) -> str:
    """Drop the spaces, dots and hyphens people paste along with a number.

    Example:
        >>> _strip_separators("552 081 317.66522")
        '55208131766522'
    """
    return re.sub(r"[\s.\-]", "", text or "")


def is_valid_siret(text: str) -> bool:
    """Validate a SIRET as a user would paste it (spaces, dots tolerated).

    This is the contract the /outils/verifier-un-siret page reimplements in
    JavaScript; tests/test_checksum_vectors.py holds both to the same vectors.

    Example:
        >>> is_valid_siret("552 081 317 66522")
        True
    """
    return validate_siret_checksum(_strip_separators(text))


def is_valid_siren(text: str) -> bool:
    """Validate a SIREN as a user would paste it. See is_valid_siret."""
    return validate_siren_checksum(_strip_separators(text))


def is_valid_iban(text: str) -> bool:
    """Validate an IBAN as a user would paste it: normalise, check the shape, then mod 97.

    validate_iban_checksum() assumes a clean, upper-case IBAN because the
    extraction regex upstream guarantees one; a pasted string does not, so
    this wrapper does the normalising and rejects anything that is not
    two letters, two digits and 11-30 alphanumerics before running the sum.

    Example:
        >>> is_valid_iban("fr76 3000 6000 0112 3456 7890 189")
        True
        >>> is_valid_iban("XX00")
        False
    """
    iban = _strip_separators(text).upper()
    # [0-9] rather than \d: Python's \d (and str.isdigit()) accept full-width
    # and Arabic-Indic digits, which the browser validator rejects. The two
    # must give the same answer to the same paste.
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", iban):
        return False
    return validate_iban_checksum(iban)


def is_valid_french_vat(text: str) -> bool:
    """Validate a French VAT number as a user would paste it.

    Strips spaces, dots and dashes, upper-cases, then requires FR + a
    two-digit key + a nine-digit SIREN (ASCII digits only, see is_valid_iban)
    before delegating to validate_french_vat(). Keys containing letters exist
    (a different algorithm) and are reported as a format failure rather than
    guessed at — the /outils page says so. Contract shared with the browser
    validator through tests/fixtures/checksum_vectors.json.

    Example:
        >>> is_valid_french_vat("FR 03 552 081 317")
        True
        >>> is_valid_french_vat("FR04552081317")
        False
    """
    vat = _strip_separators(text).upper()
    if not re.fullmatch(r"FR[0-9]{11}", vat):
        return False
    return validate_french_vat(vat)


def is_valid_nir(text: str) -> bool:
    """Validate a French social security number (NIR) as a user would paste it.

    Format: 13 characters (sex, year, month, département, commune, order —
    the département may read 2A or 2B for Corsica) followed by a two-digit
    key. Key = 97 - (the 13 digits mod 97), with 2A read as 19 and 2B as 18
    (INSEE rule). Separators are stripped; ASCII digits only, see
    is_valid_iban. Contract shared with the browser checker through
    tests/fixtures/checksum_vectors.json.

    Example:
        >>> is_valid_nir("1 85 05 78 006 084 91")
        True
        >>> is_valid_nir("1 85 05 78 006 084 92")
        False
    """
    nir = _strip_separators(text).upper()
    if not re.fullmatch(r"[1-8][0-9]{4}(?:[0-9]{2}|2A|2B)[0-9]{8}", nir):
        return False
    dept = nir[5:7]
    digits = nir[:5] + {"2A": "19", "2B": "18"}.get(dept, dept) + nir[7:13]
    return 97 - int(digits) % 97 == int(nir[13:15])


def validate_rib_key(text: str) -> bool | None:
    """Check the RIB key of a French IBAN — the last two digits of its BBAN.

    A French BBAN is bank (5) + branch (5) + account (11) + key (2). The key
    is 97 - ((bank branch account) x 100 mod 97), with letters in the account
    mapped to digits the RIB way (A,J=1 B,K,S=2 C,L,T=3 ... I,R,Z=9). It is a
    check independent of the IBAN's own mod-97 digits, inherited from the
    paper RIB, so a French IBAN can pass one and fail the other.

    Returns None when the check does not apply (not a 27-character French
    IBAN) — the same three-valued answer as `ribKeyOk` in tools/checksums.js,
    which the IBAN checker page runs in the browser.

    Example:
        >>> validate_rib_key("FR76 3000 6000 0112 3456 7890 189")
        True
        >>> validate_rib_key("FR76 3000 6000 0112 3456 7890 180")
        False
        >>> validate_rib_key("DE89 3704 0044 0532 0130 00") is None
        True
    """
    iban = _strip_separators(text).upper()
    if not (iban.startswith("FR") and len(iban) == 27):
        return None
    bban = iban[4:]
    expected = rib_key(bban[:21])
    if expected is None or not re.fullmatch(r"[0-9]{2}", bban[21:23]):
        return False
    return expected == int(bban[21:23])


def rib_key(bank_branch_account: str) -> int | None:
    """Compute the French RIB key of bank (5) + branch (5) + account (11).

    key = 97 - ((bank branch account) x 100 mod 97), with letters in the
    account mapped to digits the RIB way (A,J=1 B,K,S=2 C,L,T=3 ... I,R,Z=9).
    Mirrors `ribKey` in tools/checksums.js (the RIB key calculator page).

    Returns None when the input is not 10 digits followed by 11 digits or
    letters.

    Example:
        >>> rib_key("300060000112345678901")
        89
    """
    if not re.fullmatch(r"[0-9]{10}[0-9A-Z]{11}", bank_branch_account):
        return None

    def rib_digit(ch: str) -> str:
        n = ord(ch) - 64  # A=1 ... Z=26
        return str(n if n < 10 else n - 9 if n < 19 else n - 17)

    account = "".join(rib_digit(c) if "A" <= c <= "Z" else c for c in bank_branch_account[10:])
    return 97 - (int(bank_branch_account[:10] + account) * 100) % 97


def is_valid_rib(text: str) -> bool:
    """Validate a French RIB as a user would paste it: bank, branch, account, key.

    23 characters once spaces are stripped. 21 characters (no key yet) is not
    a RIB: the calculator page computes the key for it instead.

    Example:
        >>> is_valid_rib("30006 00001 12345678901 89")
        True
        >>> is_valid_rib("30006 00001 12345678901 88")
        False
    """
    rib = _strip_separators(text).upper()
    if not re.fullmatch(r"[0-9]{10}[0-9A-Z]{11}[0-9]{2}", rib):
        return False
    return rib_key(rib[:21]) == int(rib[21:])


def validate_siret_checksum(siret: str) -> bool:
    """
    Validate a SIRET number using the Luhn algorithm.

    SIRET is 14 digits. The checksum uses Luhn algorithm:
    1. Double every other digit (starting from the first)
    2. If doubled digit > 9, subtract 9
    3. Sum all digits
    4. Valid if sum is divisible by 10

    Args:
        siret: 14-digit SIRET number (digits only)

    Returns:
        True if checksum is valid, False otherwise

    Example:
        >>> validate_siret_checksum("55208131766522")
        True
    """
    # ASCII digits only — see is_valid_iban for why not str.isdigit().
    if not re.fullmatch(r"[0-9]{14}", siret):
        return False

    total = 0
    for i, digit in enumerate(siret):
        d = int(digit)
        # Double every other digit (positions 0, 2, 4, 6, 8, 10, 12)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d

    if total % 10 == 0:
        return True

    # La Poste (SIREN 356 000 000) has so many establishments that INSEE gave
    # its SIRETs their own rule: only the head office 35600000000048 follows
    # Luhn; every other La Poste SIRET is valid when the plain sum of its 14
    # digits is a multiple of 5. Without this branch every La Poste invoice
    # would be flagged for an "invalid" SIRET (added 2026-08-28).
    if siret.startswith(LA_POSTE_SIREN):
        return sum(int(c) for c in siret) % 5 == 0

    return False


def validate_siren_checksum(siren: str) -> bool:
    """
    Validate a SIREN number using the Luhn algorithm.

    SIREN is 9 digits (first 9 digits of SIRET).

    Args:
        siren: 9-digit SIREN number (digits only)

    Returns:
        True if checksum is valid, False otherwise
    """
    # ASCII digits only — see is_valid_iban for why not str.isdigit().
    if not re.fullmatch(r"[0-9]{9}", siren):
        return False

    total = 0
    for i, digit in enumerate(siren):
        d = int(digit)
        # Double every other digit (positions 1, 3, 5, 7)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d

    return total % 10 == 0


def validate_french_vat(vat: str) -> bool:
    """
    Validate a French VAT number (TVA intracommunautaire).

    Format: FR + 2 check digits + 9 digit SIREN
    Example: FR03552081317

    The 2 check digits are calculated as:
    key = (12 + 3 * (SIREN % 97)) % 97

    Args:
        vat: French VAT number (with or without spaces)

    Returns:
        True if format and checksum are valid, False otherwise
    """
    # Clean the VAT number
    vat = vat.upper().replace(" ", "").replace(".", "")

    # Check format: FR + 2 digits + 9 digits
    if not re.match(r"^FR\d{11}$", vat):
        return False

    check_digits = int(vat[2:4])
    siren = vat[4:]

    # Validate SIREN part
    if not validate_siren_checksum(siren):
        return False

    # Calculate expected check digits
    siren_int = int(siren)
    expected_check = (12 + 3 * (siren_int % 97)) % 97

    return check_digits == expected_check
