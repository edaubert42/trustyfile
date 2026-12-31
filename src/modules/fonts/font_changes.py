"""
A font that changes in the middle of a line, or in the middle of a word.
"""

import logging
import unicodedata

import fitz

from src.models import Flag
from src.modules.shared.font_names import font_family, is_glyph_fallback, is_picture_font

logger = logging.getLogger(__name__)

# Two spans share a baseline when their origins' y differ by less than this
# fraction of the font size. Measured on the real-tool corpus: a year retyped
# by an editor sits 0.04-0.37 pt off the original baseline (fonts 10-12 pt),
# while a superscript ("1er", "m²") sits 2-4 pt higher.
MIDWORD_BASELINE_TOL_FRAC = 0.12

# Maximum horizontal gap between the two halves of one "word", as a fraction
# of the font size. A normal space is ~0.25-0.30 em wide: anything below
# 0.10 em means the glyphs touch — the two spans are one word on screen.
MIDWORD_MAX_GAP_FRAC = 0.10


def _is_lone_accented_letter(text: str) -> bool:
    """True for a single non-ASCII letter ("é", "ç") or figure that is no digit ("₁", "Ⅱ").

    A generator whose font lacks an accented glyph draws that one letter in a
    fallback font: "Factur" + "é" is then a mid-word font change with nothing
    edited. Same reasoning as is_glyph_fallback, for letters.

    Examples:
        >>> _is_lone_accented_letter("é")
        True
        >>> _is_lone_accented_letter("4")      # a retyped digit is NOT excused
        False
    """
    stripped = text.strip()
    return len(stripped) == 1 and stripped.isalnum() and not stripped.isascii() \
        and not stripped.isdecimal()


def _junction_splits_number(left: str, right: str) -> bool:
    """True when the font change cuts through a number or a date.

    Every font has the ten digits, so a digit drawn in another font is never
    a glyph fallback: it was put there by someone. That is why such a split
    weighs more than a letter split (see check_midline_font_changes).

    Examples:
        >>> _junction_splits_number("14/03/", "1998")   # retyped birth year
        True
        >>> _junction_splits_number("1 2", "50,00")
        True
        >>> _junction_splits_number("PETIT", "MOULIN")  # letters: no
        False
    """
    # No stripping: a space at the junction means two words, not a split one
    # ("Total : " + "1998" is a label followed by a value).
    if not left or not right:
        return False
    if right[0].isdigit():
        return left[-1].isdigit() or left[-1] in "/.,-"
    # "17" + ".01": the cut falls just before the decimal separator.
    return _is_number_separator_junction(left, right)


def _is_number_separator_junction(left: str, right: str) -> bool:
    """True for "17" + ".01" / "260" + ",01": a digit, then a separator + digit.

    The most realistic partial retype changes only the cents, so the new
    span starts with the decimal separator. Seen on every real invoice
    retyped this way (ZUGFeRD corpus); the year-only synthetic retype never
    produced it.
    """
    return (len(right) >= 2 and right[0] in ".," and right[1].isdigit()
            and bool(left) and left[-1].isdigit())


def _continues_word(left: str, right: str) -> bool:
    """Does `right` continue the word `left` ends with (no break between them)?

    Yes when `right` starts with a letter or digit ("14/03/" + "1998"), or
    with a decimal separator between digits ("17" + ".01").
    """
    return right[0].isalnum() or _is_number_separator_junction(left, right)


def _alphabet(char: str) -> tuple[str, bool]:
    """The alphabet of a character, and whether it is written without spaces.

    What belongs to no alphabet (a figure, a sign, an accent apart from its letter) has the name "". The
    wide signs of Chinese and Japanese ("：") go with the alphabets without spaces.

    Examples:
        >>> _alphabet("é"), _alphabet("7"), _alphabet("上"), _alphabet("Д")
        (('LATIN', False), ('', False), ('CJK', True), ('CYRILLIC', False))
    """
    name = unicodedata.name(char, "")
    wide = unicodedata.east_asian_width(char) in "WF"
    if not wide and (" LETTER " not in name or unicodedata.category(char) == "Lm"):
        return "", wide
    return name.split()[0], wide


def _needs_two_fonts(left: str, right: str, families: tuple[str, str]) -> bool:
    """Whether no single font could draw both sides of the junction.

    Chinese and Japanese put no space before a figure or a Latin word ("右上の" + "11"),
    and each has its font. Elsewhere it takes two letters of two alphabets: "Итого" +
    "950,00" is a value stuck to its label. A number cut in two is never excused, every
    font has the ten digits, except by a font of pictures, where a tick is a letter.

    Examples:
        >>> _needs_two_fonts("右上の", "11", ("mincho", "times"))
        True
        >>> _needs_two_fonts("Mou", "lin", ("arial", "times"))
        False
    """
    if any(map(is_picture_font, families)):
        return True
    (name, wide), (next_name, next_wide) = _alphabet(left[-1]), _alphabet(right[0])
    if name == next_name or _junction_splits_number(left, right):
        return False
    return wide or next_wide or bool(name and next_name)


def _midword_font_changes(text_dict: dict, page_label: int) -> list[dict]:
    """Font family changes INSIDE a word (same line or across PyMuPDF blocks).

    Why a separate pass: when an editor retypes "1992" as "1998", the new
    digits are a new text object, which PyMuPDF puts in its own block. The
    per-line check only compares spans of one line of one block, so it never
    sees "Date de naissance : 14/03/" (block 3) next to "1998" (block 8).

    Why only INSIDE a word, not anywhere on the line: a form filled by
    software legitimately prints the label in one font and the value in
    another ("Nom : " + "Jean Dupont") — but always with a space between
    them. A font change with NO space, between two characters of the same
    token, is how a partial retype looks; honest generators don't do it.

    Spans of the SAME line are compared too: online editors (LightPDF) insert
    the retyped characters inside the original line, e.g. "FACTURE N°" +
    "g" (Arimo) + "fd" (NotoSans). The per-line check only says "two fonts
    on a line"; this one says "two fonts inside one word".

    A pair of spans is reported when ALL of these hold:
      - same baseline (|Δ origin y| ≤ MIDWORD_BASELINE_TOL_FRAC × size);
      - the right one starts where the left one ends, overlap allowed
        (|gap| ≤ MIDWORD_MAX_GAP_FRAC × size — glyph boxes include side
        bearings, so touching letters overlap ~1 pt at 18 pt);
      - no whitespace at the junction, and the right one starts with a letter
        or digit (the left may end with "/", "." etc.: "14/03/" + "1998");
      - different real families (no CID names, no lone fallback glyphs);
      - one font could have drawn both halves (_needs_two_fonts).

    Args:
        text_dict: `page.get_text("dict")` of one page.
        page_label: 1-based page number for the report.

    Returns:
        Entries shaped like the per-line check's `suspicious_lines` items.

    Example:
        "Date de naissance : 14/03/" (Helvetica-Bold, x1=196.3)
        + "1998" (Times-Roman, x0=196.3, baseline 0.04 pt off)
        -> [{"page": 1, "text": "Date de naissance : 14/03/1998", ...}]
    """
    spans = []
    for block in text_dict.get("blocks", []):
        for line_no, line in enumerate(block.get("lines", [])):
            for span in line.get("spans", []):
                if not span.get("text", "").strip():
                    continue
                spans.append({"key": (block.get("number"), line_no), "span": span})

    # Sort by baseline so each span is only compared with the few spans whose
    # baseline is close — not with every span of the page (a dense page has
    # thousands; all pairs would be millions of comparisons).
    spans.sort(key=lambda s: s["span"]["origin"][1])
    max_size = max((s["span"].get("size", 0) for s in spans), default=0)
    window = MIDWORD_BASELINE_TOL_FRAC * max(max_size, 1.0)

    candidate_pairs = []
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if b["span"]["origin"][1] - a["span"]["origin"][1] > window:
                break                                     # sorted: the rest are lower
            candidate_pairs.append((a, b))
            candidate_pairs.append((b, a))                # either may be on the left

    found = []
    for left, right in candidate_pairs:
        ls, rs = left["span"], right["span"]
        size = max(ls.get("size", 0), rs.get("size", 0), 1.0)
        if abs(ls["origin"][1] - rs["origin"][1]) > MIDWORD_BASELINE_TOL_FRAC * size:
            continue                                      # not the same baseline
        gap = rs["bbox"][0] - ls["bbox"][2]
        if not (-MIDWORD_MAX_GAP_FRAC * size <= gap <= MIDWORD_MAX_GAP_FRAC * size):
            continue                                  # not touching
        l_text, r_text = ls["text"], rs["text"]
        if l_text[-1].isspace() or not _continues_word(l_text, r_text):
            continue                                  # a space = two words
        if is_glyph_fallback(l_text) or is_glyph_fallback(r_text):
            continue
        if _is_lone_accented_letter(l_text) or _is_lone_accented_letter(r_text):
            continue                                  # "Factur" + "é": accent fallback
        l_fam, r_fam = font_family(ls.get("font", "")), font_family(rs.get("font", ""))
        if "_cidfont" in (l_fam, r_fam) or l_fam == r_fam:
            continue
        if _needs_two_fonts(l_text, r_text, (l_fam, r_fam)):
            continue
        found.append({
            "page": page_label,
            "text": (l_text.strip() + r_text.strip())[:100],
            "fonts": sorted({ls.get("font", ""), rs.get("font", "")}),
            "families": sorted({l_fam, r_fam}),
            "splits_number": _junction_splits_number(l_text, r_text),
        })
    return found


def check_midline_font_changes(pdf_path: str) -> list[Flag]:
    """
    Detect font changes within the same line of text.

    When someone edits a PDF (e.g., changes a date or amount), they often
    use a slightly different font than the original. This function detects
    lines where the font family changes mid-line.

    How it works:
    1. Extract all text spans with their font and position
    2. Group spans by line (same y-coordinate within tolerance)
    3. For each line, check if the font family changes between spans
    4. Flag lines where a different font family appears (not just Bold/Italic)

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of flags for mid-line font switches

    Example:
        A line like "Date de naissance : 14/03/2001" where
        "Date de naissance : 14/03/" is in NimbusSans-Bold and
        "2001" is in NimbusSanL-Bol → flagged as suspicious
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open PDF for font analysis: {e}")
        return []

    suspicious_lines = []
    midword_hits = []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text_dict = page.get_text("dict")

            for block in text_dict.get("blocks", []):
                if "lines" not in block:
                    continue  # Skip image blocks

                for line in block["lines"]:
                    spans = line.get("spans", [])
                    if len(spans) < 2:
                        continue  # Need at least 2 spans to compare

                    # Get families for all spans that have actual text
                    span_families = []
                    for span in spans:
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        font = span.get("font", "")
                        family = font_family(font)
                        span_families.append({
                            "text": text,
                            "font": font,
                            "family": family,
                        })

                    if len(span_families) < 2:
                        continue

                    # Check if font family changes within this line
                    # Exclude generic CID font names — they're not real families,
                    # and lone symbol glyphs — see is_glyph_fallback.
                    families_on_line = set(
                        s["family"] for s in span_families
                        if s["family"] != "_cidfont"
                        and not is_glyph_fallback(s["text"])
                    )

                    if len(families_on_line) > 1:
                        # Font family changes mid-line — suspicious!
                        # Reconstruct the line text for the message
                        line_text = " ".join(s["text"] for s in span_families)
                        fonts_used = list(set(s["font"] for s in span_families))

                        suspicious_lines.append({
                            "page": page_num + 1,
                            "text": line_text[:100],
                            "fonts": fonts_used,
                            "families": list(families_on_line),
                        })

            # Second pass: a font change in the middle of a word whose two
            # halves PyMuPDF put in different blocks (retyped text is a new
            # text object, so the per-line loop above never sees both halves).
            midword_hits.extend(_midword_font_changes(text_dict, page_num + 1))
    finally:
        # Ensure the doc is closed even if an exception occurs mid-loop
        doc.close()

    if suspicious_lines:
        # Severity depends on how many lines are affected
        if len(suspicious_lines) >= 3:
            severity = "high"
        else:
            severity = "medium"

        # Build a clear message showing the most suspicious line
        first = suspicious_lines[0]
        message = (
            f"Font changes mid-line on page {first['page']}: "
            f"'{first['text'][:60]}' uses {len(first['fonts'])} different fonts"
        )

        flags.append(Flag(
            severity=severity,
            code="FONTS_MIDLINE_CHANGE",
            message=message,
            details={
                "suspicious_lines": suspicious_lines[:5],  # Limit to 5
                "total_suspicious_lines": len(suspicious_lines),
                "explanation": "Different font families on the same line suggest "
                              "text was edited after the document was created.",
            }
        ))

    if midword_hits:
        # Its own code, and at least "high" from the first hit: a font change between
        # two characters of ONE word, across two text objects, is how a partial
        # retype looks — far more specific than "two fonts somewhere on a line"
        # (which a label/value layout produces honestly). Still SOFT: never a
        # HARD veto on its own.
        # "critical" when the cut goes through a number/date: digits exist in
        # every font, so no fallback excuse exists (_junction_splits_number).
        numeric = [h for h in midword_hits if h["splits_number"]]
        first = (numeric or midword_hits)[0]
        flags.append(Flag(
            severity="critical" if numeric else "high",
            code="FONTS_MIDWORD_CHANGE",
            message=(
                f"Font changes in the middle of a word on page {first['page']}: "
                f"'{first['text'][:60]}' mixes {' and '.join(first['families'])}"
            ),
            details={
                "suspicious_lines": midword_hits[:5],
                "total_suspicious_lines": len(midword_hits),
                "explanation": "Part of a word is drawn in another font, as a "
                               "separate text object: the typical trace of "
                               "characters retyped over the original.",
            }
        ))

    return flags
