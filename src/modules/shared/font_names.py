"""Reading font names: subset prefix, family, fallback glyphs.

Shared by fonts/__init__.py and font_swaps.py.
"""
import re


def extract_base_font_name(font_name: str) -> tuple[str, bool]:
    """
    Extract the base font name, removing subset prefix if present.

    Subset fonts have a prefix like "ABCDEF+" before the font name.
    This happens when only some characters of a font are embedded.

    Args:
        font_name: Full font name (e.g., "BCDFGH+Helvetica-Bold")

    Returns:
        Tuple of (base_name, is_subset)

    Example:
        >>> extract_base_font_name("BCDFGH+Helvetica-Bold")
        ("Helvetica-Bold", True)
        >>> extract_base_font_name("Arial")
        ("Arial", False)
    """
    # Subset pattern: 6 uppercase letters followed by +
    subset_pattern = r"^[A-Z]{6}\+"

    if re.match(subset_pattern, font_name):
        base_name = font_name[7:]  # Remove "ABCDEF+"
        return base_name, True
    else:
        return font_name, False


def is_glyph_fallback(text: str) -> bool:
    """True if this span is a lone symbol the body font could not render.

    A renderer that meets a character missing from the current font substitutes a
    symbol-capable one for that character alone. The result is a one-character
    span in a different family — indistinguishable, by family alone, from retyped
    text. It is not evidence of editing: it is how every PDF generator draws a
    bullet in a font that has no bullet glyph.

    Observed on the known-good i2d_free_fiber.pdf, where the three "suspicious"
    lines were "• Téléphone :", "• Courrier :" and "• Internet :" — in each case
    the only differing span was the leading "•" in DejaVuSans, because the body
    font NimbusSanL-Regu has no bullet. Three lines is also the threshold that
    escalates this flag to HIGH, so one systemic fallback pattern was worth
    1.5 nats against a legitimate invoice.

    Kept deliberately narrow — a SINGLE non-alphanumeric character. A retyped
    value is digits or letters and is never caught by this.

    Examples:
        >>> is_glyph_fallback("•")
        True
        >>> is_glyph_fallback("1350")   # a retyped amount
        False
    """
    stripped = text.strip()
    return len(stripped) == 1 and not stripped.isalnum()


# Font family = base name without style suffix (-Bold, -Italic, etc.) and
# without subset prefix (ABCDEF+). Common aliases are normalised
# (ArialMT = Arial, etc.) so that one family under two names is not a "change".
FAMILY_ALIASES = {
    "arialmt": "arial",
    "timesnewroman": "times",
    "times": "times",
    "couriernew": "courier",
    "couriermt": "courier",
    "helveticaneue": "helvetica",
}


# PostScript-name vendor suffixes, not part of the family: Monotype's "MT"
# and Microsoft's "PS"/"PSMT". The regular face carries them glued to the
# family ("CourierNewPSMT"), the bold one splits them around the style
# ("CourierNewPS-BoldMT"): without stripping, one family read as two.
_PS_SUFFIX_RE = re.compile(r"(?:psmt|ps|mt)$")


def font_family(font_name: str) -> str:
    """Font family, ignoring style, subset prefix, vendor suffix and aliases.

    Examples:
        >>> font_family("ABCDEF+Helvetica-Bold")
        'helvetica'
        >>> font_family("ArialMT")
        'arial'
        >>> font_family("CourierNewPSMT") == font_family("CourierNewPS-BoldMT")
        True
        >>> font_family("TimesNewRomanPS-BoldMT")
        'times'
        >>> font_family("CIDFont+F1")      # auto-generated name, not a family
        '_cidfont'
        >>> font_family("T12") == font_family("T3")    # named by a print server
        True
    """
    base, _ = extract_base_font_name(font_name)            # drop "ABCDEF+"
    family = re.split(r"[-,]", base)[0].strip().lower()     # drop "-Bold", ",Italic"
    # Generic CID font names (CIDFont+F1, ...) are auto-generated and don't
    # represent real font families.
    if family.startswith("cidfont"):
        return "_cidfont"
    # So are a letter and a number (T1, T2, ...). They count as one family, so
    # that a text added in Helvetica still differs. C059 and P052 are real fonts.
    if re.fullmatch(r"[a-z]\d{1,2}", family):
        return "_automatic"
    stripped = _PS_SUFFIX_RE.sub("", family).strip()
    if len(stripped) >= 4:                 # never shrink a short name to nothing
        family = stripped
    return FAMILY_ALIASES.get(family, family)
