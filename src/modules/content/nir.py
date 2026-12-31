"""The French social security number (NIR) of a document, and its key."""

import re

from src.models import Flag
from src.modules.content.check_digits import is_valid_nir

# A NIR is only extracted when a label precedes it: the bare 15-digit shape
# also matches order numbers, and unlike an IBAN it has no letters to anchor
# on. Label variants seen on pay slips and certificates: "N° de sécurité
# sociale", "N° Sécu", "N° SS", "NIR", "Numéro SS".
_NIR_LABEL = r"(?:s[ée]curit[ée]\s+sociale|n[°o]?\s*s[ée]cu\b|n[°o]\s*ss\b|num[ée]ro\s+ss\b|\bnir\b)"
_NIR_NUMBER = r"([1-8]\s?\d{2}\s?\d{2}\s?(?:\d{2}|2[AB])\s?\d{3}\s?\d{3}[^\S\n]?\d{2})(?!\d)"

# The number was printed without its key, and what follows is not one: "12 rue des
# Lilas", "35 heures", "15/10/2026". With a capital letter, only the words that follow
# a number count ("12 Rue", "35 Heures", "15 Octobre"): "Emploi" or "Mois :" is the
# next label of the pay slip, so the two digits before it are a key.
_NOT_A_KEY = re.compile(
    r"[^\S\n]*(?:[a-z]|[/.,:-]\d|,?[^\S\n]*(?i:"
    r"h\d{0,2}|heures?|hrs?|jours?|mois|ans?|ann[ée]es?|semaines?|euros?"
    r"|(?:(?:bis|ter|quater|[a-d])[ ,]+)?(?:(?:grande?|petite?|vieille|vieux)[ ]+)?"
    r"(?:rue|avenue|ave?|boulevard|bl?v?d|place|pl|chemin|che|impasse|imp|all[ée]es?"
    r"|route|rte|quai|cours|square|passage|r[ée]sidence|lotissement|faubourg|hameau"
    r"|villa|cit[ée]|sentier|ruelle|mont[ée]e|esplanade|promenade|voie|lieu-dit)"
    r"|janv(?:ier)?|f[ée]vr?(?:ier)?|mars|avr(?:il)?|mai|juin|juil(?:let)?|ao[ûu]t"
    r"|sept(?:embre)?|oct(?:obre)?|nov(?:embre)?|d[ée]c(?:embre)?"
    r")\b(?![^\S\n]*:))")


def extract_nir(text: str) -> list[tuple[str, bool, str]]:
    """Extract labelled French social security numbers (NIR) from text.

    Only numbers preceded (within ~30 non-digit characters) by a label are
    returned — see _NIR_LABEL. Each is normalised (no spaces, upper case for
    Corsica's 2A/2B) and checked with is_valid_nir().

    Returns:
        List of (nir, is_valid, context) tuples, one per distinct number.

    Example:
        >>> extract_nir("N° de sécurité sociale : 1 85 05 78 006 084 91")[0][:2]
        ('185057800608491', True)
    """
    results: list[tuple[str, bool, str]] = []
    seen: set[str] = set()
    pattern = _NIR_LABEL + r"[^0-9\n]{0,30}?" + _NIR_NUMBER
    for match in re.finditer(pattern, text, re.IGNORECASE):
        nir = re.sub(r"\s", "", match.group(1)).upper()
        if nir in seen or not is_valid_nir(nir) and _NOT_A_KEY.match(text, match.end()):
            continue
        seen.add(nir)
        start = max(0, match.start() - 20)
        end = min(len(text), match.end() + 20)
        results.append((nir, is_valid_nir(nir), text[start:end].strip()))
    return results


def check_nir_validity(text: str) -> list[Flag]:
    """Flag a labelled social security number whose two-digit key is wrong.

    Pay-slip templates carry placeholder numbers: those stay LOW. Any other
    wrong key is MEDIUM and asks for a check (scoring.CONTRADICTION_CODES): a
    pay program never prints one. Generators of fake pay slips compute a
    correct key, so this catches typing by hand. Fully local, runs by default.
    """
    flags: list[Flag] = []
    for nir, is_valid, context in extract_nir(text):
        if is_valid:
            continue
        flags.append(Flag(
            # 1 23 45 67 890 123, 1 11 11...: the number of a template
            severity="low" if len(set(nir[1:])) <= 3 or "1234567" in nir else "medium",
            code="CONTENT_INVALID_NIR",
            message=f"Social security number fails its check key: {nir}",
            details={"nir": nir, "context": context,
                     "explanation": "The two-digit key does not match the 13 digits — "
                                    "a typo or a fabricated number."},
        ))
    return flags
