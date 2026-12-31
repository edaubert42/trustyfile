"""
The verdict of a document in one sentence, and what to do next, in English and in French.
"""

from src.models import AnalysisResult, Flag

# "What now?" advice: it depends on the band and on the kind of document.
# The original copy was written for invoices: "do not pay or sign". Under an
# employer attestation, a tax notice or an ID card that advice is off-topic —
# nobody pays them; they are ACCEPTED into a rental, hiring or loan file, and
# the right check is with the organisation that issued them.
#
#   payment -> invoice                        : don't pay / don't sign
#   proof   -> attestation, certificate,
#              tax_document, payslip,
#              bank_statement, official_record,
#              identity                       : don't accept it; check with the issuer
#   generic -> everything else, incl. unknown : don't rely on it
#
# "unknown" is generic, not payment, on purpose: a neutral sentence under a
# misclassified invoice is mildly vague; "do not pay" under a CV is absurd.
NEXT_STEP_FAMILY: dict[str, str] = {
    "invoice": "payment",
    "attestation": "proof",
    "certificate": "proof",
    "tax_document": "proof",
    "payslip": "proof",
    "bank_statement": "proof",
    "official_record": "proof",
    "identity": "proof",
}


def next_step_key(band: str, document_type: str) -> str:
    """Translation key of the "What now?" sentence for a result.

    Args:
        band: GENUINE | REVIEW | SUSPICIOUS | UNVERIFIABLE.
        document_type: the classifier's label (src/models.py DocumentType).

    Returns:
        A key present in both translation files.

    Examples:
        >>> next_step_key("SUSPICIOUS", "invoice")
        'next_step_SUSPICIOUS'                 # the original invoice copy
        >>> next_step_key("SUSPICIOUS", "attestation")
        'next_step_SUSPICIOUS_proof'
        >>> next_step_key("REVIEW", "scientific")
        'next_step_REVIEW_generic'
        >>> next_step_key("UNVERIFIABLE", "attestation")
        'next_step_UNVERIFIABLE'               # "ask for the original PDF" fits every type
    """
    if band == "UNVERIFIABLE":
        return "next_step_UNVERIFIABLE"
    family = NEXT_STEP_FAMILY.get(document_type, "generic")
    if family == "payment":
        return f"next_step_{band}"  # keys predate the families; kept as-is
    return f"next_step_{band}_{family}"


# Verdicts are selected based on risk level.
# When tampering or dates are the dominant theme, we pick a more specific verdict.
VERDICTS: dict[str, dict[str, str]] = {
    "CRITICAL": {
        "default": "Do not trust this document.",
        "tampering": "This document shows clear signs of modification.",
        "dates": "Dates in this document indicate modifications after its creation.",
        "identity": "Do not trust this document — identity information is fraudulent.",
        "security": "Do not trust this document — it contains dangerous content.",
    },
    "HIGH": {
        "default": "This document is likely fraudulent.",
        "tampering": "This document has been altered after creation.",
        "dates": "This document contains suspicious date inconsistencies.",
        "identity": "The originator of this document could not be verified.",
        "origin": "This document was created with suspicious tools.",
    },
    "MEDIUM": {
        "default": "This document has issues that need verification.",
        "tampering": "This document may have been edited.",
        "dates": "Dates in this document are inconsistent.",
        "origin": "The origin of this document raises questions.",
    },
    "LOW": {
        # Never "no issues detected": the GENUINE/LOW band starts at score 80,
        # which still allows findings, and they are listed right below.
        "default": "This document looks authentic.",
    },
    "UNVERIFIABLE": {
        "default": "This document could not be read or verified. Treat it with caution and request a valid original.",
    },
}

VERDICTS_FR: dict[str, dict[str, str]] = {
    "CRITICAL": {
        "default": "Ne faites pas confiance à ce document.",
        "tampering": "Ce document présente des signes évidents de modification.",
        "dates": "Les dates de ce document indiquent une ou des modifications ultérieures à la date de création.",
        "identity": "Les informations d'identité de ce document sont frauduleuses.",
        "security": "Ce document contient du contenu dangereux.",
    },
    "HIGH": {
        "default": "Ce document est probablement frauduleux.",
        "tampering": "Ce document a été modifié après sa création.",
        "dates": "Ce document contient des incohérences de dates suspectes.",
        "identity": "L'émetteur de ce document n'a pas pu être vérifié.",
        "origin": "Ce document a été créé avec des outils suspects.",
    },
    "MEDIUM": {
        "default": "Ce document présente des anomalies qui nécessitent une vérification.",
        "tampering": "Ce document a peut-être été modifié.",
        "dates": "Les dates de ce document sont incohérentes.",
        "origin": "L'origine de ce document soulève des questions.",
    },
    "LOW": {
        "default": "Ce document semble authentique.",
    },
    "UNVERIFIABLE": {
        "default": "Ce document n'a pas pu être lu ou vérifié. Traitez-le avec prudence et demandez un original valide.",
    },
}

# Verdict when a modification is PROVEN (result.modification_level, see
# scoring.modification_level). It says what the proof establishes, which the
# risk level alone cannot: a compressed file and a changed amount are both
# "HIGH". Used by generate_rich_summary in place of the theme verdict.
MODIFICATION_VERDICTS: dict[str, str] = {
    "content_changed": "The content of this document was changed after it was issued.",
    "page_edited": "This document was edited with a PDF editor after it was issued.",
    "not_original": "This file is not the one the issuer produced: another tool saved it again.",
}
MODIFICATION_VERDICTS_FR: dict[str, str] = {
    "content_changed": "Le contenu de ce document a été modifié après son émission.",
    "page_edited": "Ce document a été retouché avec un éditeur PDF après son émission.",
    "not_original": "Ce fichier n'est pas celui produit par l'émetteur : un autre outil l'a réenregistré.",
}


def _modification_verdict(result: AnalysisResult, lang: str) -> str | None:
    """Verdict for a proven modification, or None to keep the theme verdict.

    "content_changed" always wins: it is the strongest thing this tool can
    say. The two weaker levels only replace the HIGH verdicts. When other
    findings pulled the score down to CRITICAL, "do not trust this document"
    says more than "another tool saved it again".

    Example:
        band SUSPICIOUS, risk HIGH, level "not_original", lang "fr" ->
        "Ce fichier n'est pas celui produit par l'émetteur : un autre outil
        l'a réenregistré."
    """
    level = getattr(result, "modification_level", None)
    if result.band != "SUSPICIOUS" or level is None:
        return None
    if level != "content_changed" and result.risk_level != "HIGH":
        return None
    verdicts = MODIFICATION_VERDICTS_FR if lang == "fr" else MODIFICATION_VERDICTS
    return verdicts.get(level)


# Coverage-specific UNVERIFIABLE verdicts (spec 2026-07-17). Selected by
# explicit code check in generate_rich_summary: the low-severity coverage
# flag can never win severity-weighted theme dominance, so the VERDICTS
# theme mechanism cannot route to it.
COVERAGE_VERDICT = "This scan cannot be verified."
COVERAGE_VERDICT_FR = "Ce scan ne peut pas être vérifié."
# The same for a blind document that is not a picture (drawn text, a blank page).
NO_TEXT_VERDICT = "This document cannot be verified."
NO_TEXT_VERDICT_FR = "Ce document ne peut pas être vérifié."

# A file that needs a password: say what to send instead.
PASSWORD_VERDICT = "This file is password-protected. Send a copy without the password."
PASSWORD_VERDICT_FR = "Ce fichier est protégé par mot de passe. Envoyez une copie sans mot de passe."


def _build_verdict(risk_level: str, dominant_theme: str | None, lang: str = "en") -> str:
    """
    Pick the most appropriate verdict based on risk level and dominant theme.

    Args:
        risk_level: "LOW", "MEDIUM", "HIGH", "CRITICAL", or "UNVERIFIABLE"
        dominant_theme: The most prominent theme, or None.
        lang: Language code ("en" or "fr").

    Returns:
        A short verdict sentence.
    """
    verdicts = VERDICTS_FR if lang == "fr" else VERDICTS
    level_verdicts = verdicts.get(risk_level, verdicts["MEDIUM"])

    # Try theme-specific verdict first, fall back to default
    if dominant_theme and dominant_theme in level_verdicts:
        return level_verdicts[dominant_theme]
    return level_verdicts["default"]


def is_password_protected(flags: list[Flag]) -> bool:
    """True when the file could not be read because it needs a password."""
    return any(f.code == "EXTRACTION_FAILED" and (f.details or {}).get("encrypted") for f in flags)
