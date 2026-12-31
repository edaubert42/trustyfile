"""The IBANs of a document: wrong check digits, or a French company paid only abroad."""

import re
from collections.abc import Iterator

from src.models import Flag
from src.modules.content.company_ids import extract_french_vat, extract_siret
from src.modules.iban import (
    extract_iban,
    iban_spans,
    may_be_an_account,
    validate_iban_checksum,
    visible_ibans,
    without_ibans,
)
from src.modules.parties import is_the_buyers


def _after_its_label(iban: str, context: str) -> bool:
    """True for "IBAN (compte courant) : FR76 ...", not for "Réf. FR26 ... IBAN : ..."."""
    return bool(re.search(rf"iban\D{{0,40}}{iban[:2]}\s?{iban[2:4]}", context, re.I))


def _wrong_ibans(text: str) -> Iterator[tuple[str, str]]:
    """Each IBAN whose control digits are wrong, with the text around it. One may come twice.

    The second reading is for those extract_iban misses: a letter in the
    account, the groups of a RIB, a label a few words before.
    """
    for iban, is_valid, context in extract_iban(text):
        if not is_valid and "iban" in context.lower():
            yield iban, context
    for start, end in iban_spans(text):
        iban, context = re.sub(r"[\s.-]", "", text[start:end]).upper(), text[max(0, start - 50):end]
        if _after_its_label(iban, context) and not validate_iban_checksum(iban):
            yield iban, context


def check_iban_validity(text: str) -> list[Flag]:
    """
    Validate explicitly-labeled IBANs with the local mod-97 checksum.

    Runs by DEFAULT (fully local, no network) — previously this check only
    existed behind the opt-in external module and a vestigial API-key gate.

    Only matches with the word "IBAN" next to them are considered:
    the unlabeled pattern also matches reference numbers (corpus-verified:
    Flipkart's "Order ID: OD3041...") which are not IBANs at all.

    Templates and forms carry the IBAN of an example, or a masked one, and a
    reference before the label can look like one: those stay LOW. Any other
    wrong one is MEDIUM and asks for a check (scoring.CONTRADICTION_CODES):
    nobody can be paid on it.

    Args:
        text: Full document text

    Returns:
        List of Flag objects (one per distinct invalid labeled IBAN)
    """
    flags = []
    seen: set[str] = set()
    for iban, context in _wrong_ibans(text):
        if iban in seen:
            continue
        seen.add(iban)
        flags.append(Flag(
            severity="medium" if _after_its_label(iban, context) and may_be_an_account(iban) else "low",
            code="CONTENT_INVALID_IBAN",
            message=f"IBAN fails checksum validation: {iban}",
            details={"iban": iban, "context": context,
                     "explanation": "The mod-97 check digit does not match — "
                                    "a typo or a fabricated account number."},
        ))
    return flags


# One digit of a phone number, with what can stand before it.
_PHONE_DIGIT = r"(?:(?:[^\S\n]|[./()-]){0,3}\d)"
_TRUNK_ZERO = _PHONE_DIGIT.replace(r"\d", "0")          # "0041 (0)44 000 00 00"

# The issuer may be foreign: a VAT number of another country after its label, a
# Swiss company number, a Norwegian one, a phone number of CH, LI, GB or NO.
_FOREIGN_ISSUER = re.compile(
    r"\b(?i:tva|vat|ust|mwst|btw|iva|nif)\b\D{0,30}?"
    r"\b(?:AT|BE|BG|CY|CZ|DE|DK|EE|EL|ES|FI|GB|HR|HU|IE|IT|LT|LU|LV|MT|NL|PL|PT|RO|SE|SI|SK)"
    r"[\s.]?[A-Z]?\d{2}[\d.\s]{4}"
    r"|\bCHE[- ]?\d{3}[. ]?\d{3}|\b\d{3} ?\d{3} ?\d{3} ?MVA\b"
    rf"|\+(?:41|423|44|47){_PHONE_DIGIT}{{7}}"
    # "0044" can also be a reference: a phone number has the exact length of its country, and
    # is no date ("0044 15/10/26"), year ("0044/2026/001") nor amounts ("0044 2 50.00 100.00").
    # "00 41" is no prefix inside a French number ("01 40 00 41 10").
    r"|(?<![\w-])(?<!\d[.,/])00(?: (?<!\d[^\w\n]00 ))?(?=(?:41|423|44|47)"
    r"(?!\W{0,3}(?:\d\d?[./-]\d\d?[./-](?:\d\d){1,2}(?![\d./-])|(?:19|20[0-4])\d[./-]))"
    r"(?!(?:[^\S\n]|[\d/()-]){0,12}\b\d+[.,]\d\d(?![\d.])))"
    rf"(?:(?:41{_TRUNK_ZERO}?|44{_TRUNK_ZERO}?{_PHONE_DIGIT}?){_PHONE_DIGIT}{{9}}"
    rf"|47{_PHONE_DIGIT}{{8}}|423{_PHONE_DIGIT}{{7}})"
    r"(?![./-]?\d)")


def _is_the_buyers(siret: str, text: str) -> bool:
    """True when every place printing this SIRET is a few lines under a buyer label."""
    places = re.finditer(r"\s?".join(siret), text)
    return all(is_the_buyers(text, place.start()) for place in places)


def french_issuer(text: str) -> str | None:
    """SIREN of the French company that issued the document, None when it is not sure.

    A French BUYER's numbers on a foreign supplier's invoice must not count:
    hence a valid SIRET and a valid VAT number of the same company, not printed
    in the buyer's address block, and no sign of a foreign issuer.
    """
    # "TVA incluse, IBAN : LT68 3250..." is no Lithuanian VAT number.
    if _FOREIGN_ISSUER.search(without_ibans(text)):
        return None
    sirens = {siret[:9] for siret, valid, _ in extract_siret(text)
              if valid and not _is_the_buyers(siret, text)}
    sirens &= {vat[4:] for vat, valid, _ in extract_french_vat(text) if valid}
    return min(sirens, default=None)


def check_foreign_iban(text: str) -> list[Flag]:
    """CONTENT_FOREIGN_IBAN_FR_ISSUER: a French company paid only abroad.

    The usual payment fraud replaces the account of a real supplier by one
    opened online, often in another country. Honest companies also bank abroad,
    so the flag stays mild. See french_issuer for who counts as French.

    Args:
        text: Full document text

    Returns:
        At most one flag.

    Example:
        SIRET 552 081 317 00018, TVA FR03552081317, IBAN LT68 3250... only
        -> one medium flag with details["iban"] = "LT683250..."
    """
    ibans = visible_ibans(" ".join(text.split()))       # one can be cut over table cells
    abroad = sorted(iban for iban in ibans if iban[:2] not in ("FR", "MC"))
    if not abroad or len(abroad) < len(ibans):
        return []
    siren = french_issuer(text)
    if siren is None:
        return []
    return [Flag(
        severity="medium",
        code="CONTENT_FOREIGN_IBAN_FR_ISSUER",
        message=f"A French company (SIREN {siren}) asks to be paid only on a foreign "
                f"account: {', '.join(abroad)}",
        details={"iban": abroad[0], "country": abroad[0][:2], "siren": siren},
    )]
