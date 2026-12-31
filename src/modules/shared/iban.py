"""
IBANs in a text: finding them, checking their two control digits.

Used by every check that compares the accounts of a document: the page, the
e-invoice XML (arithmetic/einvoice_iban.py), the payment QR code (payment_qr.py).
"""

import re

import stdnum.fr.tva
import stdnum.iban

# Masked, or typed by whoever made the template: "3000 4XXX", "1234 5678", "2222 5555 6666"
_EXAMPLE = re.compile(r"XX|1234|5678|4321|([1-9])\1{3}")


def may_be_an_account(iban: str) -> bool:
    """True when an IBAN, its two control digits aside, may be the one of a real account.

    False for the example of a template, a masked number, letters where the
    country has digits (read badly), or a French VAT number and the SIRET after
    it: together they have the length of an IBAN.

    Examples:
        >>> may_be_an_account("FR0230006000011234567890189"), may_be_an_account("CH1122225555666677778")
        (False, False)
        >>> may_be_an_account("FR0230004004120001026354851")
        True
    """
    number = iban[4:]
    if _EXAMPLE.search(number) or len(set(re.sub(r"\D", "", number))) <= 3:
        return False
    if iban.startswith("FR") and stdnum.fr.tva.is_valid(iban[:13]):
        return False
    return stdnum.iban.is_valid(iban[:2] + stdnum.iban.calc_check_digits(iban) + number, check_country=False)


def validate_iban_checksum(iban: str) -> bool:
    """
    Validate an IBAN using the modulo 97 algorithm (ISO 13616).

    How it works:
    1. Move the first 4 characters (country code + check digits) to the end
    2. Convert each letter to a number: A=10, B=11, ..., Z=35
    3. The resulting number modulo 97 must equal 1

    Example with FR7630006000011234567890189:
    - Rearrange: 30006000011234567890189FR76
    - Convert letters: 30006000011234567890189153276
    - 30006000011234567890189153276 % 97 == 1 → valid

    Args:
        iban: IBAN string without spaces, uppercase

    Returns:
        True if checksum is valid
    """
    # Move first 4 chars to the end
    rearranged = iban[4:] + iban[:4]

    # Convert letters to numbers (A=10, B=11, ..., Z=35)
    numeric_str = ""
    for char in rearranged:
        if char.isdigit():
            numeric_str += char
        else:
            numeric_str += str(ord(char) - ord("A") + 10)

    # Check modulo 97
    return int(numeric_str) % 97 == 1


# ISO 13616 registry: canonical IBAN length per country code. A candidate
# whose country is absent is NOT treated as an IBAN (fail-safe). Exactly one
# mod-97 attempt per candidate — a brute-force length search was proven to
# fabricate "IBANs" out of ordinary reference numbers (2026-07-12 review).
IBAN_LENGTHS = {
    "AL": 28, "AD": 24, "AT": 20, "AZ": 28, "BH": 22, "BY": 28, "BE": 16,
    "BA": 20, "BR": 29, "BG": 22, "CR": 22, "HR": 21, "CY": 28, "CZ": 24,
    "DK": 18, "DO": 28, "EG": 29, "SV": 28, "EE": 20, "FO": 18, "FI": 18,
    "FR": 27, "GE": 22, "DE": 22, "GI": 23, "GR": 27, "GL": 18, "GT": 28,
    "HU": 28, "IS": 26, "IQ": 23, "IE": 22, "IL": 23, "IT": 27, "JO": 30,
    "KZ": 20, "XK": 20, "KW": 30, "LV": 21, "LB": 28, "LY": 25, "LI": 21,
    "LT": 20, "LU": 20, "MT": 31, "MR": 27, "MU": 30, "MD": 24, "MC": 27,
    "ME": 22, "NL": 18, "MK": 19, "NO": 15, "PK": 24, "PS": 29, "PL": 28,
    "PT": 25, "QA": 29, "RO": 24, "RU": 33, "SM": 27, "SA": 24, "RS": 22,
    "SC": 31, "SK": 24, "SI": 19, "ES": 24, "SD": 18, "SE": 24, "CH": 21,
    "TL": 23, "TN": 24, "TR": 26, "UA": 29, "AE": 23, "GB": 22, "VA": 22,
    "VG": 24,
}


def extract_iban(text: str) -> list[tuple[str, bool, str]]:
    """
    Extract all IBAN numbers from text.

    An IBAN consists of:
    - 2 letter country code (FR, DE, BE, GB, etc.)
    - 2 check digits
    - 10-30 alphanumeric characters (BBAN = national account number)

    Common formats in documents:
    - "IBAN : FR76 1234 5678 9012 3456 7890 123"
    - "IBAN: FR7612345678901234567890123"
    - "FR76 1234 5678 9012 3456 7890 123" (without label)

    Args:
        text: Full document text

    Returns:
        List of (iban, is_valid, context) tuples where:
        - iban: the IBAN in electronic format (no spaces)
        - is_valid: True if modulo 97 checksum passes
        - context: surrounding text (±20 chars)
    """
    results = []

    # IBAN pattern: 2 uppercase letters + 2 digits + 10-30 alphanumeric chars
    # Supports spaces between groups of 4 characters
    # We use a single broad pattern and rely on format validation + checksum to filter
    patterns = [
        # With explicit IBAN label (captures everything after "IBAN:" until a non-IBAN char)
        r"iban\s*:?\s*([A-Z]{2}\s?\d{2}(?:\s?[\dA-Z]{4}){2,7}(?:\s?[\dA-Z]{1,4})?)",
        # Without label — standalone IBAN (2 letters + 2 digits + groups of digits)
        r"\b([A-Z]{2}\d{2}(?:\s?\d{4}){2,7}(?:\s?\d{1,4})?)\b",
    ]

    seen = set()
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1).strip()
            # Remove spaces to get electronic format
            iban = raw.replace(" ", "").upper()

            # The country must issue IBANs, and the capture must reach its
            # length. Cut to that length: the regex can run into the next word.
            # Without this, a loan number "KH2026..." (Cambodia has no IBAN)
            # went to the IBAN API and came back "invalid" at high severity.
            expected_len = IBAN_LENGTHS.get(iban[:2])
            if expected_len is None or len(iban) < expected_len:
                continue
            iban = iban[:expected_len]
            if not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]+$", iban):
                continue

            # Skip duplicates
            if iban in seen:
                continue

            is_valid = validate_iban_checksum(iban)
            seen.add(iban)

            # Get context (surrounding text)
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 20)
            context = text[start:end].strip()

            results.append((iban, is_valid, context))

    return results


# An IBAN in running text: 2 letters + 2 check digits + 11–30 alphanumerics,
# optionally grouped with single regular (U+0020) or no-break (U+00A0) spaces —
# the two separators PDF text extraction actually emits. Purpose-built for the
# cross-checks rather than reusing extract_iban, which misses IBANs with
# LETTERS in the national part (e.g. UK, some FR) unless directly labelled
# "IBAN:" — a gap that would falsely read a legit matching account as absent.
# The mod-97 check filters the broad match down to genuine IBANs.
# A lookahead: a second IBAN on the same line starts inside the first match.
_IBAN_TEXT_RE = re.compile(r"\b(?=([A-Z]{2}\d{2}(?:[  ]?[A-Z0-9]){11,30})\b)", re.I)


def visible_ibans(text: str) -> set[str]:
    """Checksum-valid IBANs found in the visible text, normalized to electronic
    form. Requiring mod-97 validity keeps the broad regex from admitting random
    alphanumeric runs; a fraudster's *invalid* replacement IBAN is caught by the
    standalone IBAN-checksum check, not here.

    The regex's greedy repetition can run past the IBAN's true end into
    adjoining prose that happens to be alphanumeric under re.I (e.g. a same-line
    "...013000 merci" reads as "...013000MERCI" once whitespace is stripped, and
    that no longer checksum-validates). A brute-force retry across every trim
    length (34 down to 15) used to "fix" this — but that is up to ~20 mod-97
    attempts per regex match, and coincidental collisions are common enough on
    ordinary reference numbers / VAT / SIRET strings to fabricate fake IBANs out
    of plain prose (2026-07-12 review regression: "AB123456789012345 pour votre
    commande" fabricated a fake "AB123456789012345POURVO"), producing false
    ARITH_IBAN_MISMATCH flags on legitimate invoices.

    Instead, each candidate is truncated to its OWN country's CANONICAL ISO
    13616 length (IBAN_LENGTHS) and checksum-validated EXACTLY ONCE. This
    still recovers the true IBAN when the regex over-captured trailing prose
    (truncating to the known-correct length, not searching for whichever
    length happens to validate), while a country absent from the registry, or
    a capture shorter than its canonical length, is skipped outright — never
    treated as an IBAN (fail-safe)."""
    out: set[str] = set()
    for m in _IBAN_TEXT_RE.finditer(text or ""):
        cand = "".join(m.group(1).split()).upper()
        expected_len = IBAN_LENGTHS.get(cand[:2])
        if expected_len is None or len(cand) < expected_len:
            continue  # unknown country, or too short to be that country's IBAN
        cand = cand[:expected_len]
        if validate_iban_checksum(cand):
            out.add(cand)
    return out


def iban_spans(text: str) -> list[tuple[int, int]]:
    """Where each IBAN of a text starts and ends, wrong control digits included.

    For comparing two versions of a document: a forged account may be invalid,
    so an IBAN is known by its country, its length, and digits for at least half
    of it ("No12 rue de la Paix" has the length of a Norwegian one). What is
    printed against it, a label or a BIC, is left out.

    Example:
        >>> iban_spans("IBAN:NL91 ABNA 0417 1643 00/AAAANL2A")
        [(5, 27)]
    """
    spans: list[tuple[int, int]] = []
    for start in re.finditer(r"(?=([A-Z]{2})\d{2})", text, re.I):
        size = IBAN_LENGTHS.get(start[1].upper())
        if size is None or (spans and start.start() < spans[-1][1]):
            continue
        iban = re.compile(r"[A-Z0-9](?:[\s.-]?[A-Z0-9]){%d}(?![A-Z0-9])" % (size - 1),
                          re.I).match(text, start.start())
        if iban and 2 * sum(char.isdigit() for char in iban[0]) >= size:
            spans.append(iban.span())
    return spans


def without_ibans(text: str) -> str:
    """The text with a ";" in place of each valid IBAN: its digits are no amount
    and its first letters no VAT number.

    Example:
        >>> without_ibans("Compte FR76 3000 6000 0112 3456 7890 189, merci")
        'Compte ;, merci'
    """
    ibans = visible_ibans(" ".join(text.split()))       # one can be cut over table cells
    return re.sub("|".join(r"\s*".join(iban) for iban in ibans), ";", text, flags=re.I) if ibans else text
