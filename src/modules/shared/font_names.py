"""Reading font names: subset prefix, family, fallback glyphs.

Shared by the files of fonts/.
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
    "times new roman": "times",
    "times": "times",
    "couriernew": "courier",
    "couriermt": "courier",
    "helveticaneue": "helvetica",
}


# What a name carries after its family, without the usual "-":
#  - Monotype's "MT" and Microsoft's "PS"/"PSMT". The regular face carries them glued to
#    the family ("CourierNewPSMT"), the bold one splits them around the style
#    ("CourierNewPS-BoldMT"): without stripping, one family read as two;
#  - a style: "CalibriBold", "FreeMono(Oblique)", "Arial Bold Italic", "OverpassRegular".
#    Only words that never name a family ("Arial Narrow" is another one).
_SUFFIXES_RE = re.compile(
    r"[ _(]{0,2}(?:(?:psmt|ps|mt|(?:semi|demi|extra|ultra)?(?:bold|italic|oblique)|regular|plain)[ _]?){1,4}\)?$")

# Fonts of pictures: a tick or an arrow in one of them is typed as a letter.
# (Symbol is not here: it has the ten digits.)
_PICTURE_FONT_RE = re.compile(r"wingdings|webdings|dingbats|opensymbol")

# The font of TeX comes in one file per style and size: cmr10, cmmi7, cmbsy10.
_COMPUTER_MODERN_RE = re.compile(r"cm[a-z]{1,4}\d{1,2}")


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
        >>> font_family("ex_cff_CalibriBold") == font_family("ex_cff_Calibri")
        True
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
    if _COMPUTER_MODERN_RE.fullmatch(family):
        return "computermodern"
    stripped = _SUFFIXES_RE.sub("", family).strip()
    if len(stripped) >= 4:                 # never shrink a short name to nothing
        family = stripped
    return FAMILY_ALIASES.get(family, family)


def is_picture_font(family: str) -> bool:
    """Whether a family (see font_family) draws pictures, not letters.

    Examples:
        >>> is_picture_font("wingdings2")
        True
        >>> is_picture_font("times")
        False
    """
    return bool(_PICTURE_FONT_RE.search(family))
