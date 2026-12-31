"""The French company numbers of a document (SIRET, SIREN, VAT, RCS, capital), and what is wrong in them."""

import re

from src.models import Flag
from src.modules.content.check_digits import validate_french_vat, validate_siren_checksum, validate_siret_checksum


def extract_siret(text: str) -> list[tuple[str, bool, str]]:
    """
    Extract all SIRET numbers from text.

    Args:
        text: Full document text

    Returns:
        List of (siret, is_valid, context) tuples
    """
    results = []

    # SIRET patterns: 14 digits, possibly with spaces
    # Common formats:
    #   55208131766522          (no spaces)
    #   552 081 317 66522       (3+3+3+5 grouping)
    #   552 081 317 665 22      (3+3+3+3+2 grouping — official INSEE format)
    patterns = [
        r"siret\s*:?\s*(\d{3}\s?\d{3}\s?\d{3}\s?\d{3}\s?\d{2})",
        r"siret\s*:?\s*(\d{3}\s?\d{3}\s?\d{3}\s?\d{5})",
        r"siret\s*:?\s*(\d{14})",
        r"n[°o]\s*siret\s*:?\s*(\d{3}\s?\d{3}\s?\d{3}\s?\d{3}\s?\d{2})",
        r"n[°o]\s*siret\s*:?\s*(\d{3}\s?\d{3}\s?\d{3}\s?\d{5})",
        r"n[°o]\s*siret\s*:?\s*(\d{14})",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1)
            # Remove spaces to get pure digits
            siret = raw.replace(" ", "")

            if len(siret) == 14:
                is_valid = validate_siret_checksum(siret)
                # Get context
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                context = text[start:end].strip()
                results.append((siret, is_valid, context))

    # Deduplicate
    seen = set()
    unique_results = []
    for siret, is_valid, context in results:
        if siret not in seen:
            seen.add(siret)
            unique_results.append((siret, is_valid, context))

    return unique_results


def extract_siren(text: str) -> list[tuple[str, bool, str]]:
    """
    Extract all SIREN numbers from text.

    SIREN is a 9-digit French company identifier. It can appear in several formats:
    - "SIREN: 732 829 320"
    - "N° SIREN: 732829320"
    - "732 829 320 RCS Lyon" (SIREN before RCS mention)

    Args:
        text: Full document text

    Returns:
        List of (siren, is_valid, context) tuples
    """
    results = []

    # SIREN patterns: 9 digits, possibly with spaces
    patterns = [
        # Explicit SIREN labels
        r"siren\s*:?\s*(\d{3}\s?\d{3}\s?\d{3})",
        r"siren\s*:?\s*(\d{9})",
        r"n[°o]\s*siren\s*:?\s*(\d{3}\s?\d{3}\s?\d{3})",
        # SIREN before RCS: "732 829 320 RCS Lyon", not the end of a SIRET
        r"(?<!\d)(\d{3}\s\d{3}\s\d{3})\s+rcs\s",
        r"(?<!\d)(\d{9})\s+rcs\s",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1)
            siren = raw.replace(" ", "")

            if len(siren) == 9:
                is_valid = validate_siren_checksum(siren)
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                context = text[start:end].strip()
                results.append((siren, is_valid, context))

    # Deduplicate
    seen = set()
    unique_results = []
    for siren, is_valid, context in results:
        if siren not in seen:
            seen.add(siren)
            unique_results.append((siren, is_valid, context))

    return unique_results


# "PAYCO *LIVRES FR 41863027500": a card payment, its shop, then a phone number.
# A space before the star, unlike the name of a company ("TOIT*BOIS"), then nothing
# but the name of the shop, and no word that names a number.
_CARD_PAYMENT_RE = re.compile(
    r"\w\w \*(?!.*(?:tva|vat|intracom|identif|sire[nt]|rcs))[^\W_](?:[^\W_]| ){0,24}\Z", re.IGNORECASE)


def extract_french_vat(text: str) -> list[tuple[str, bool, str]]:
    """
    Extract all French VAT numbers from text.

    Args:
        text: Full document text

    Returns:
        List of (vat, is_valid, context) tuples
    """
    results = []

    # VAT patterns: FR + 11 digits, possibly with spaces
    patterns = [
        r"(?:tva|n[°o]\s*tva|tva\s*intra(?:communautaire)?)\s*:?\s*(fr\s?\d{2}\s?\d{3}\s?\d{3}\s?\d{3})",
        r"(?:tva|n[°o]\s*tva)\s*:?\s*(fr\s?\d{11})",
        r"\b(fr\s?\d{2}\s?\d{9})\b",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1)
            vat = raw.upper().replace(" ", "")

            unnamed = match.start() == match.start(1)     # no "TVA" before the number
            if unnamed and _CARD_PAYMENT_RE.search(text[max(0, match.start() - 40):match.start()]):
                continue
            if re.match(r"^FR\d{11}$", vat):
                is_valid = validate_french_vat(vat)
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                context = text[start:end].strip()
                results.append((vat, is_valid, context))

    # Deduplicate
    seen = set()
    unique_results = []
    for vat, is_valid, context in results:
        if vat not in seen:
            seen.add(vat)
            unique_results.append((vat, is_valid, context))

    return unique_results


def extract_rcs(text: str) -> list[tuple[str, str]]:
    """
    Extract RCS (Registre du Commerce et des Sociétés) mentions from text.

    Common formats:
    - "RCS Paris 552 081 317" (RCS + City + Number)
    - "732 829 320 RCS Lyon" (Number + RCS + City)
    - "RCS Lyon" (RCS + City, number elsewhere)

    Args:
        text: Full document text

    Returns:
        List of (rcs_string, context) tuples
    """
    results = []
    seen = set()

    # Pattern 1: RCS + city + number (e.g., "RCS Paris 552 081 317")
    pattern1 = r"rcs\s+([a-zéèêëàâäùûüôöîïç\-]+)\s+(\d[\d\s]{6,})"

    for match in re.finditer(pattern1, text, re.IGNORECASE):
        city = match.group(1).strip()
        number = match.group(2).replace(" ", "")
        rcs_string = f"RCS {city.title()} {number}"

        if rcs_string not in seen:
            seen.add(rcs_string)
            start = max(0, match.start() - 10)
            end = min(len(text), match.end() + 10)
            context = text[start:end].strip()
            results.append((rcs_string, context))

    # Pattern 2: Number + RCS + city (e.g., "732 829 320 RCS Lyon")
    pattern2 = r"(\d{3}\s?\d{3}\s?\d{3})\s+rcs\s+([a-zéèêëàâäùûüôöîïç\-]+)"

    for match in re.finditer(pattern2, text, re.IGNORECASE):
        number = match.group(1).replace(" ", "")
        city = match.group(2).strip()
        rcs_string = f"RCS {city.title()} {number}"

        if rcs_string not in seen:
            seen.add(rcs_string)
            start = max(0, match.start() - 10)
            end = min(len(text), match.end() + 10)
            context = text[start:end].strip()
            results.append((rcs_string, context))

    # Pattern 3: Just RCS + city (number might be elsewhere or implicit)
    pattern3 = r"rcs\s+([a-zéèêëàâäùûüôöîïç\-]+)(?!\s+\d)"

    for match in re.finditer(pattern3, text, re.IGNORECASE):
        city = match.group(1).strip()
        rcs_string = f"RCS {city.title()}"

        if rcs_string not in seen:
            seen.add(rcs_string)
            start = max(0, match.start() - 10)
            end = min(len(text), match.end() + 10)
            context = text[start:end].strip()
            results.append((rcs_string, context))

    return results


def extract_capital_social(text: str) -> list[tuple[str, str]]:
    """
    Extract capital social (share capital) mentions from text.

    Format: "Capital social: X €" or "Capital: X EUR"

    Args:
        text: Full document text

    Returns:
        List of (amount_string, context) tuples
    """
    results = []

    # Capital patterns
    patterns = [
        r"capital\s*(?:social)?\s*(?:de)?\s*:?\s*([\d\s]+(?:[.,]\d+)?)\s*(?:€|eur(?:os)?)",
        r"capital\s*:?\s*([\d\s]+(?:[.,]\d+)?)\s*(?:€|eur(?:os)?)",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            amount = match.group(1).strip()
            start = max(0, match.start() - 10)
            end = min(len(text), match.end() + 10)
            context = text[start:end].strip()
            results.append((amount, context))

    return results


def check_legal_mentions(text: str) -> list[Flag]:
    """
    Check for presence and validity of French legal mentions.

    French invoices must contain:
    - SIRET or SIREN number
    - VAT number (TVA intracommunautaire) for VAT-registered companies
    - RCS registration (optional but common)
    - Capital social (optional but common for SA/SAS/SARL)

    Args:
        text: Full document text

    Returns:
        List of Flag objects for missing or invalid legal mentions
    """
    flags = []

    # Extract all legal mentions
    sirets = extract_siret(text)
    sirens = extract_siren(text)
    vats = extract_french_vat(text)
    rcs_list = extract_rcs(text)
    capitals = extract_capital_social(text)

    # Checksum validation of company identifiers — ONE flag per ENTITY.
    # SIRET ⊃ SIREN, and the FR-VAT embeds the SIREN, so one bad entity number
    # surfaces in up to three forms. Flagging each form triple-counts a single
    # fact (verified audit FP: legit demo invoices dropped to 51/REVIEW). The
    # first invalid form flags; later forms sharing the same 9-digit SIREN
    # root are folded into that flag's details instead of stacking.
    entity_flags: dict[str, Flag] = {}

    def _flag_invalid_id(root: str, code: str, message: str,
                         key: str, value: str, context: str) -> None:
        prior = entity_flags.get(root)
        if prior is not None:
            prior.details.setdefault("related_invalid_forms", []).append(
                {key: value, "context": context}
            )
            return
        # 999999998, 000000000: the number of a template, nobody's company
        placeholder = len(set(root)) <= 2
        flag = Flag(
            severity="low" if placeholder else "high",
            code=code,
            message=message,
            details={key: value, "context": context},
        )
        entity_flags[root] = flag
        flags.append(flag)

    # Check SIRET validity (root = first 9 digits = SIREN)
    for siret, is_valid, context in sirets:
        if not is_valid:
            _flag_invalid_id(siret[:9], "CONTENT_INVALID_SIRET",
                             f"Invalid SIRET checksum: {siret}", "siret", siret, context)

    # Check SIREN validity
    for siren, is_valid, context in sirens:
        if not is_valid:
            _flag_invalid_id(siren, "CONTENT_INVALID_SIREN",
                             f"Invalid SIREN checksum: {siren}", "siren", siren, context)

    # Check VAT validity (root = the 9 SIREN digits after FR + 2-digit key)
    for vat, is_valid, context in vats:
        if not is_valid:
            _flag_invalid_id(vat[4:13], "CONTENT_INVALID_VAT",
                             f"Invalid French VAT number: {vat}", "vat", vat, context)

    # Check SIRET/SIREN consistency with VAT — SAME LINE ONLY.
    # The SIREN embedded in a French VAT (chars 5-13) must match the SIRET/
    # SIREN printed alongside it. A legal footer line ("SIRET 552… – TVA
    # FR03…") names ONE party, so a same-line disagreement is a genuine
    # self-contradiction (edited one identifier, forgot the other).
    # Page-wide pooling falsely flagged standard two-party invoices —
    # seller's SIRET + buyer's VAT (reverse-charge) — verified audit FP.
    # And when PDF extraction collapses a two-party footer onto ONE line,
    # party-role keywords reveal it: two or more distinct roles on the line
    # mean the identifiers belong to different companies — do not compare.
    _party_roles = ("fournisseur", "vendeur", "émetteur", "emetteur", "prestataire",
                    "client", "acheteur", "destinataire", "preneur")
    if vats and (sirets or sirens):
        # A footer repeated on every page is one contradiction, flagged once
        seen_pairs = set()
        for line in text.splitlines():
            line_vat_sirens = {
                vat[4:] for vat, is_valid, _ in extract_french_vat(line) if is_valid
            }
            if not line_vat_sirens:
                continue
            line_lower = line.lower()
            if sum(1 for role in _party_roles if role in line_lower) >= 2:
                continue  # line names two parties — identifiers not comparable
            line_doc_sirens = {
                siret[:9] for siret, is_valid, _ in extract_siret(line) if is_valid
            } | {
                siren for siren, is_valid, _ in extract_siren(line) if is_valid
            }
            pair = (frozenset(line_vat_sirens), frozenset(line_doc_sirens))
            if line_doc_sirens and not line_vat_sirens & line_doc_sirens and pair not in seen_pairs:
                seen_pairs.add(pair)
                flags.append(Flag(
                    severity="critical",  # SOFT: pairing is a layout heuristic, not arithmetic
                    code="CONTENT_SIREN_VAT_MISMATCH",
                    message="SIREN in VAT number doesn't match the SIRET/SIREN printed on the same line",
                    details={
                        "siren_from_vat": sorted(line_vat_sirens),
                        "siren_from_document": sorted(line_doc_sirens),
                        "line": line.strip()[:120],
                    }
                ))

    # Flag ABSENCE of any legal identifier on FRENCH invoice-like documents.
    # French invoices legally require a SIRET/SIREN; none present is suspicious.
    # Two guards (verified audit FP on an Indian Flipkart invoice):
    #  1. WORD-BOUNDARY matching — "manufacturer" contains "facture" as a
    #     substring, so plain `in` misclassified English invoices as French.
    #  2. A FRENCH-JURISDICTION marker is required — Belgian/Swiss francophone
    #     invoices also say "facture"/"TVA" but their issuers have no SIRET
    #     regime; only a doc claiming a French legal form or registry mention
    #     is held to French requirements.
    text_lower = text.lower()
    looks_like_invoice = any(
        re.search(pat, text_lower)
        for pat in (r"\bfactures?\b", r"\btva\b", r"\bmontants?\b", r"\btotal ttc\b")
    )
    # Markers are French-SPECIFIC tokens only: bare "sci" (matches sci-fi),
    # and standalone "naf"/"ape" (need the "code NAF/APE" context) were too
    # broad (adversarial-review finding).
    french_marker = re.search(
        r"\b(siret|siren|r\.?c\.?s|sarl|sas|sasu|eurl|"
        r"auto-entrepreneur|micro-entreprise)\b"
        r"|code\s+(naf|ape)\b"
        r"|tva\s+intracommunautaire\s*:?\s*fr",
        text_lower,
    )
    has_any_id = bool(sirets or sirens or vats)
    if looks_like_invoice and french_marker and not has_any_id:
        flags.append(Flag(
            severity="medium",
            code="CONTENT_MISSING_COMPANY_ID",
            message="French invoice has no SIRET, SIREN or VAT number (legally required)",
            details={"explanation": "Registered French companies must print their SIRET/SIREN on invoices."},
        ))

    return flags
