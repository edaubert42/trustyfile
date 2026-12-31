"""
A file that was only saved again: a check, not an accusation (a scan: not verifiable).
"""

from src.models import Flag
from src.scoring.doubts import UNVERIFIED_ORIGIN_CODES

# The two traces that a mere save leaves: a later date, a desktop editor named in
# the XMP. People open and save honest papers in Acrobat, so alone they ask for a
# check, they do not accuse (user decision 2026-12-30, see only_saved_again).
SAVE_TRACE_CODES: frozenset[str] = frozenset({
    "META_DOCUMENT_MODIFIED", "STRUCT_XMP_EDITOR_MISMATCH",
})

# The kinds (details["kind"]) of finding that a save explains as well: whoever keeps
# one page of an honest file leaves the letters of the others in its fonts.
SAVE_TRACE_KINDS: frozenset[tuple[str, str]] = frozenset({("LAYOUT_VALUE_APART", "letters")})

# Programs that join, fill or shrink finished files: a pass through one is one more save.
ONE_MORE_SAVE: frozenset[str] = frozenset({"pdftk", "Ghostscript"})


def only_saved_again(flags: list[Flag], proven: list[str], coverage_blind: bool = False) -> bool:
    """Whether the file was saved again and nothing else is found.

    Any other finding keeps the document SUSPICIOUS: a date gap beside a retyped
    amount is no longer a mere save. So does an online editor (user rule 2026-11-12),
    an origin already in doubt, even graded "low" (a page printed to PDF, then saved),
    and a module that crashed: what it looks for may be there.
    A company number missing from the page says nothing about a change. A pass
    through a program of ONE_MORE_SAVE changes nothing either.

    A file without text counts only when its pages are pictures and nothing else, as a
    scanner writes them (user decision 2026-12-31): the band becomes UNVERIFIABLE. Letters
    turned into drawings, or a white box laid on the scan, stay SUSPICIOUS.

    Args:
        flags: The flags as scored.
        proven: Result of proven_modification_codes().
        coverage_blind: True when the document has no usable text layer.

    Examples:
        >>> late = Flag("high", "META_DOCUMENT_MODIFIED", "")
        >>> only_saved_again([late], ["META_DOCUMENT_MODIFIED"])
        True
        >>> only_saved_again([late, Flag("medium", "FONTS_MIDLINE_CHANGE", "")], ["META_DOCUMENT_MODIFIED"])
        False
    """
    from src.evidence import GENUINE_CODES

    harmless = SAVE_TRACE_CODES | GENUINE_CODES | {"CONTENT_MISSING_COMPANY_ID"}
    if coverage_blind:
        # The picture is the whole page here: a photo editor named in it, "low" for a
        # logo, says the page itself went through that editor.
        if (not any((f.details or {}).get("only_pictures") for f in flags)
                or any(f.code == "IMAGES_EXIF_EDITOR_SOFTWARE" for f in flags)):
            return False
        harmless |= {"IMAGES_IMAGE_ONLY_PDF"}
    return bool(proven) and SAVE_TRACE_CODES.issuperset(proven) and not any(
        f.code in UNVERIFIED_ORIGIN_CODES | {"MODULE_ERROR"} and (f.details or {}).get("engine") not in ONE_MORE_SAVE
        or f.severity != "low" and (f.code not in harmless or (f.details or {}).get("online_editor"))
        for f in flags if (f.code, (f.details or {}).get("kind")) not in SAVE_TRACE_KINDS)
