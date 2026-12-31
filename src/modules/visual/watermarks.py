"""
The watermarks in the text of a document: specimen, copy, draft, or the name of a converter.
"""

import re

from src.models import Flag

# Watermark patterns to detect in text
WATERMARK_PATTERNS = [
    # Document status watermarks
    (r"\b(?:SPECIMEN|SPÉCIMEN)\b", "SPECIMEN", "high"),
    (r"\b(?:COPY|COPIE)\b", "COPY", "medium"),
    (r"\b(?:DRAFT|BROUILLON)\b", "DRAFT", "medium"),
    (r"\b(?:DUPLICATE|DUPLICATA)\b", "DUPLICATE", "medium"),
    (r"\b(?:VOID|ANNULÉ|ANNULE)\b", "VOID", "high"),
    (r"\b(?:CANCELLED|CANCELED)\b", "CANCELLED", "high"),
    (r"\b(?:NOT VALID|NON VALIDE|INVALIDE)\b", "NOT VALID", "high"),
    (r"\b(?:SAMPLE|ÉCHANTILLON|EXAMPLE|EXEMPLE)\b", "SAMPLE", "medium"),
    (r"\b(?:TEST|ESSAI)\b", "TEST", "low"),
    (r"\b(?:CONFIDENTIAL|CONFIDENTIEL)\b", "CONFIDENTIAL", "low"),
]

# Converter watermarks (visible text left by editing tools)
CONVERTER_WATERMARKS = [
    (r"(?:created|converted|generated)\s+(?:with|by)\s+(\w+)", "converter"),
    (r"(?:ilovepdf|smallpdf|sejda|pdf24|sodapdf)", "online_converter"),
    (r"(?:trial\s+version|version\s+d'essai)", "trial_version"),
    (r"(?:unregistered|non\s+enregistré)", "unregistered"),
    (r"(?:evaluation\s+copy|copie\s+d'évaluation)", "evaluation"),
    (r"(?:watermark\s+by|filigrane\s+par)", "watermark_tool"),
]


def check_watermarks(text: str) -> list[Flag]:
    """
    Check for watermarks in the document text.

    This detects text watermarks like "SPECIMEN", "COPY", "DRAFT", etc.
    These indicate the document is not meant for official use.

    Args:
        text: Full text content of the document

    Returns:
        List of Flag objects for watermarks found
    """
    flags = []
    text_upper = text.upper()

    for pattern, watermark_type, severity in WATERMARK_PATTERNS:
        if re.search(pattern, text_upper, re.IGNORECASE):
            flags.append(Flag(
                severity=severity,
                code=f"VISUAL_WATERMARK_{watermark_type.replace(' ', '_')}",
                message=f"Document contains '{watermark_type}' watermark",
                details={
                    "watermark_type": watermark_type,
                }
            ))

    return flags


def check_converter_watermarks(text: str) -> list[Flag]:
    """
    Check for visible converter/editor watermarks.

    Some free PDF tools leave visible watermarks like:
    - "Created with iLovePDF"
    - "Trial version"
    - "Unregistered copy"

    Args:
        text: Full text content of the document

    Returns:
        List of Flag objects for converter watermarks found
    """
    flags = []
    text_lower = text.lower()

    for pattern, watermark_type in CONVERTER_WATERMARKS:
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            matched_text = match.group(0)

            if watermark_type == "online_converter":
                severity = "high"
                message = f"Visible online converter watermark: '{matched_text}'"
            elif watermark_type == "trial_version":
                severity = "medium"
                message = f"Document created with trial software: '{matched_text}'"
            else:
                severity = "medium"
                message = f"Converter watermark detected: '{matched_text}'"

            flags.append(Flag(
                severity=severity,
                code="VISUAL_CONVERTER_WATERMARK",
                message=message,
                details={
                    "matched_text": matched_text,
                    "watermark_type": watermark_type,
                }
            ))

    return flags
