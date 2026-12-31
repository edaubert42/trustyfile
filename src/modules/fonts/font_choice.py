"""
What the list of fonts says: too many families, system fonts, fonts not embedded or in two copies.
"""

from src.models import Flag
from src.modules.fonts.font_list import FontInfo
from src.modules.shared.font_names import font_family

# Common system fonts that are suspicious in professional invoices
# Professional documents usually use branded/custom fonts
SYSTEM_FONTS = [
    "arial",
    "calibri",
    "times new roman",
    "times",
    "comic sans",
    "courier new",
    "courier",
    "verdana",
    "tahoma",
    "trebuchet",
    "georgia",
    "palatino",
    "cambria",
    "consolas",
    "lucida",
    "segoe",
]

# Fonts typically used by professional tools (not suspicious)
PROFESSIONAL_FONTS = [
    "helvetica",  # Adobe standard
    "myriad",     # Adobe
    "minion",     # Adobe
    "frutiger",   # Professional
    "univers",    # Professional
    "futura",     # Professional
    "gotham",     # Professional
    "avenir",     # Professional
    "roboto",     # Google (modern)
    "open sans",  # Google (modern)
    "lato",       # Google (modern)
    "source sans", # Adobe open source
]


def check_font_diversity(fonts: list[FontInfo]) -> list[Flag]:
    """
    Check if the document uses too many different fonts.

    Professional invoices typically use 1-3 fonts (heading, body, maybe monospace).
    More than 5 different font families is suspicious.

    Args:
        fonts: List of fonts found in document

    Returns:
        List of flags for font diversity issues
    """
    flags = []

    # Count unique base font families (ignore Bold/Italic variants, and the
    # auto-generated names, which tell no family)
    font_families = {font_family(font.base_name) for font in fonts} - {"_cidfont", "_automatic"}

    num_families = len(font_families)

    # Complex invoices can legitimately use many fonts (headers, body, tables,
    # legal text, barcodes, price emphasis). Thresholds raised to reduce
    # false positives on real invoices.
    if num_families > 10:
        flags.append(Flag(
            severity="critical",  # SOFT: alone it means REVIEW
            code="FONTS_EXCESSIVE_DIVERSITY",
            message=f"Document uses {num_families} different font families (suspicious)",
            details={
                "font_count": num_families,
                "fonts": list(font_families),
            }
        ))
    elif num_families > 7:
        flags.append(Flag(
            severity="medium",
            code="FONTS_HIGH_DIVERSITY",
            message=f"Document uses {num_families} different font families",
            details={
                "font_count": num_families,
                "fonts": list(font_families),
            }
        ))

    return flags


def check_system_fonts(fonts: list[FontInfo]) -> list[Flag]:
    """
    Check for system fonts that are unusual in professional invoices.

    If a document claims to be from a large company (EDF, Amazon, etc.),
    it shouldn't use basic system fonts like Arial or Calibri.

    Args:
        fonts: List of fonts found in document

    Returns:
        List of flags for suspicious system font usage
    """
    flags = []

    system_fonts_found = []

    for font in fonts:
        base_lower = font.base_name.lower()

        # Check against system fonts
        for sys_font in SYSTEM_FONTS:
            if sys_font in base_lower:
                # Don't flag if it's also a professional font
                is_professional = any(
                    prof in base_lower for prof in PROFESSIONAL_FONTS
                )
                if not is_professional:
                    system_fonts_found.append(font.base_name)
                break

    if system_fonts_found:
        # Only flag as low severity - system fonts aren't always suspicious
        flags.append(Flag(
            severity="low",
            code="FONTS_SYSTEM_FONTS",
            message=f"Document uses common system fonts: {', '.join(set(system_fonts_found))}",
            details={
                "system_fonts": list(set(system_fonts_found)),
            }
        ))

    return flags


def check_font_embedding(fonts: list[FontInfo]) -> list[Flag]:
    """
    Check for font embedding issues.

    Professional PDFs usually embed their fonts (or use standard PDF fonts).
    Non-embedded fonts might display differently on different systems.

    Args:
        fonts: List of fonts found in document

    Returns:
        List of flags for embedding issues
    """
    flags = []

    # Standard PDF fonts that don't need embedding
    standard_fonts = [
        "helvetica", "times", "courier", "symbol", "zapfdingbats"
    ]

    non_embedded = []
    for font in fonts:
        if not font.is_embedded:
            base_lower = font.base_name.lower()
            # Skip standard PDF fonts
            if not any(std in base_lower for std in standard_fonts):
                non_embedded.append(font.base_name)

    if non_embedded:
        flags.append(Flag(
            severity="low",
            code="FONTS_NOT_EMBEDDED",
            message=f"Some fonts are not embedded: {', '.join(non_embedded)}",
            details={
                "non_embedded_fonts": non_embedded,
            }
        ))

    return flags


def check_mixed_subset_fonts(fonts: list[FontInfo]) -> list[Flag]:
    """
    Check for mixed subset and non-subset versions of the same font.

    If the same font appears both as a subset (ABCDEF+Arial) and non-subset (Arial),
    it might indicate the document was edited with different tools.

    Args:
        fonts: List of fonts found in document

    Returns:
        List of flags for mixed subset issues
    """
    flags = []

    # Group fonts by base name
    base_name_groups = {}
    for font in fonts:
        base = font.base_name.lower()
        if base not in base_name_groups:
            base_name_groups[base] = []
        base_name_groups[base].append(font)

    # Check for mixed subset/non-subset
    for base_name, font_group in base_name_groups.items():
        has_subset = any(f.is_subset for f in font_group)
        has_non_subset = any(not f.is_subset for f in font_group)

        if has_subset and has_non_subset:
            flags.append(Flag(
                severity="low",
                code="FONTS_MIXED_SUBSETS",
                message=f"Font '{base_name}' appears both as subset and non-subset (possible editing)",
                details={
                    "font_name": base_name,
                    "variants": [f.name for f in font_group],
                }
            ))

    return flags
