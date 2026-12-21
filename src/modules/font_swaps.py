"""
Values replaced through the fonts themselves (issue #128).

Three ways to change a figure that survive a full rewrite of the file, because
the trace is in the fonts, not in the file's history:

1. FONTS_TOUNICODE_DIGIT_COLLISION. A font carries two things: the drawing of
   each character, and a table (/ToUnicode) that tells software which character
   the drawing stands for. Change the table and the page shows "9 200,00" while
   every program reads "1 200,00". Trace: two different drawings both declared
   as the same digit, one of them looking like another digit.
2. FONTS_DUPLICATE_MICRO_SUBSET. A value retyped in the very same font. The new
   text brings its own copy of the font, holding the few characters it needs.
   Trace: the font is embedded twice in the page, and the second copy only
   writes an amount.
3. FONTS_CROSSLINE_RARE_VALUE_FAMILY. A value retyped after its label ("Total :")
   in another font. The space between the two hides it from the mid-word check,
   and the separate text object from the mid-line one.

All are soft evidence: REVIEW alone. Called by fonts.analyze_fonts.
"""
import hashlib
import logging
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import NamedTuple

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.acrobat_edit import MAX_PAGES, content_streams, tokenize
from src.modules.digit_shapes import (
    SAME_DRAWING, digit_drawing, likeness, reads_as_another,
)
from src.modules.font_names import extract_base_font_name, font_family

logger = logging.getLogger(__name__)

_SHOW_OPERATORS = (b"Tj", b"TJ", b"'", b'"')
_NUMBER = re.compile(rb"[-+.\d]+$")
_INVISIBLE = 3      # text render mode of a scan's hidden OCR text

# A font needs this many text operations to be the page's own font, against
# which a second copy used once or twice stands out.
MAIN_FONT_MIN_OPERATIONS = 5
PATCH_MAX_OPERATIONS = 2
# Longest table read. A full Chinese font declares ~30,000 characters.
MAX_CMAP_BYTES = 2_000_000

# A digit rarely has more than two cuts in one font. Bounds the drawings
# compared on a file made to have thousands.
MAX_CUTS = 4

# Cross-line value: a label and its value share a baseline, a size and a small
# gap (fractions of the font size; the size difference is in points).
BASELINE_TOLERANCE = 0.12
MAX_VALUE_GAP = 3.0
MAX_SIZE_DIFFERENCE = 0.5
LABEL_FAMILY_MIN_SPANS = 5
VALUE_FAMILY_MAX_SPANS = 2

_CURRENCY = r"(?:€|EUR|\$|USD|£|GBP|CHF)"
_AMOUNT = re.compile(rf"[-+]?\d[\d .,'\u00a0\u202f]*[.,]\d{{2}}\s?{_CURRENCY}?"
                     rf"|[-+]?\d[\d \u00a0\u202f]*\s?{_CURRENCY}")
# An amount, a date, a number: digits and separators, nothing else.
_VALUE = re.compile(rf"[-+]?\d[\d\s.,'/\-]*{_CURRENCY}?")


class TextOperation(NamedTuple):
    """One text operator of a page: the font it uses and the bytes it draws."""
    font: int       # object number of the font
    text: bytes


# =============================================================================
# READING THE TEXT OPERATORS
# =============================================================================

_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
_ESCAPE = re.compile(rb"\\([0-7]{1,3}|\r\n|.)", re.S)


def _string_bytes(token: bytes) -> bytes:
    """The bytes a PDF string stands for, written "(...)" or "<...>".

    Examples:
        >>> _string_bytes(b"(a\\\\051)"), _string_bytes(b"<0041>")
        (b'a)', b'\\x00A')
    """
    if token.startswith(b"<"):
        digits = re.sub(rb"[^0-9A-Fa-f]", b"", token)
        return bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode())

    def unescape(match: re.Match) -> bytes:
        code = match.group(1)
        if code[:1] in b"01234567":
            return bytes([int(code, 8) & 0xFF])
        if code in (b"\n", b"\r", b"\r\n"):
            return b""                      # a line cut in the source, not in the text
        return _ESCAPES.get(code, code)

    return _ESCAPE.sub(unescape, token[1:-1])


def _text_operations(doc: "fitz.Document", page: "fitz.Page") -> list[TextOperation]:
    """Every visible text operator of a page and of the forms it draws, in order.

    A font is named by the resources of the stream that uses it, so the same
    name can be two fonts: get_fonts gives, for each, the form it belongs to
    (0 for the page). The font and the render mode are part of the state that
    q saves and Q restores.
    """
    fonts = {(owner, name.encode()): xref
             for xref, _e, _t, _b, name, _enc, owner in page.get_fonts(full=True) if xref}
    page_streams = set(page.get_contents())
    operations: list[TextOperation] = []
    state: tuple[int | None, int] = (None, 0)
    saved: list[tuple[int | None, int]] = []

    for xref, stream in content_streams(doc, page):
        owner = 0 if xref in page_streams else xref
        if owner:                           # a form starts afresh
            state, saved = (None, 0), []
        operands: list[tuple[str, bytes]] = []
        for token in tokenize(stream):
            word = stream[token.start:token.end]
            if token.kind != "operator" or _NUMBER.match(word):
                operands.append((token.kind, word))
                continue
            if word == b"q":
                saved.append(state)
            elif word == b"Q" and saved:
                state = saved.pop()
            elif word == b"Tf" and len(operands) >= 2:
                name = operands[-2][1][1:]
                state = (fonts.get((owner, name), fonts.get((0, name))), state[1])
            elif word == b"Tr" and operands:
                state = (state[0], int(operands[-1][1]) if operands[-1][1].isdigit() else 0)
            elif word in _SHOW_OPERATORS and state[0] and state[1] != _INVISIBLE:
                text = b"".join(_string_bytes(w) for kind, w in operands if kind == "string")
                operations.append(TextOperation(state[0], text))
            operands = []
    return operations


# =============================================================================
# READING A FONT'S /ToUnicode TABLE
# =============================================================================

_CMAP_SECTION = re.compile(rb"beginbf(char|range)(.*?)endbf", re.S)
_CMAP_CHAR = re.compile(rb"<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]*)>")
_CMAP_RANGE = re.compile(
    rb"<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>\s*(?:<([0-9A-Fa-f\s]*)>|\[(.*?)\])", re.S)


def _hex(text: bytes) -> int:
    return int(b"".join(text.split()) or b"0", 16)


def parse_to_unicode(cmap: bytes) -> dict[int, str]:
    """The table's entries that stand for one character: {code: character}.

    Entries for several characters (the ligature "fi") are left out: they are
    never a digit.

    Example:
        >>> parse_to_unicode(b"beginbfrange <03> <04> <0031> endbfrange "
        ...                  b"beginbfchar <09> <0031> endbfchar")
        {3: '1', 4: '2', 9: '1'}
    """
    table: dict[int, str] = {}

    def add(code: int, target: int) -> None:
        if 0 < target <= 0xFFFF:
            table[code] = chr(target)

    for kind, body in _CMAP_SECTION.findall(cmap):
        if kind == b"char":
            for code, target in _CMAP_CHAR.findall(body):
                add(_hex(code), _hex(target))
            continue
        for first, last, target, targets in _CMAP_RANGE.findall(body):
            low, high = _hex(first), min(_hex(last), _hex(first) + 0xFFFF)
            if targets:
                for code, item in zip(range(low, high + 1), re.findall(rb"<([^>]*)>", targets)):
                    add(code, _hex(item))
            else:
                for code in range(low, high + 1):
                    add(code, _hex(target) + code - low)
    return table


def _to_unicode(doc: "fitz.Document", font: int) -> dict[int, str]:
    kind, value = doc.xref_get_key(font, "ToUnicode")
    if kind != "xref":
        return {}
    cmap = doc.xref_stream(int(value.split()[0])) or b""
    return parse_to_unicode(cmap) if len(cmap) <= MAX_CMAP_BYTES else {}


def _codes(doc: "fitz.Document", font: int, text: bytes) -> list[int]:
    """Cut the bytes of a string into character codes.

    One byte per character, two for a composite font (/Type0) with the usual
    Identity encoding. Another encoding is not read: [].
    """
    if doc.xref_get_key(font, "Subtype")[1] != "/Type0":
        return list(text)
    if not doc.xref_get_key(font, "Encoding")[1].startswith("/Identity"):
        return []
    return [int.from_bytes(text[i:i + 2], "big") for i in range(0, len(text) - 1, 2)]


def _amount_only(doc: "fitz.Document", font: int, texts: list[bytes]) -> str | None:
    """The amount these strings write, None when they write anything else."""
    table = _to_unicode(doc, font)
    parts = ["".join(table.get(code, "?") for code in _codes(doc, font, text)).strip()
             for text in texts]
    whole = " ".join(parts)
    if _AMOUNT.fullmatch(whole) or all(_AMOUNT.fullmatch(part) for part in parts):
        return whole
    return None


# =============================================================================
# THE THREE CHECKS
# =============================================================================

def check_digit_collision(page: "fitz.Page") -> list[dict]:
    """Drawings declared as a digit another drawing already stands for.

    An honest font can hold two cuts of a digit (aligned and proportional
    figures, small figures of a formula), and a page can use two copies of one
    font: a drawing only counts when it looks like ANOTHER digit.
    """
    # font name -> digit -> drawing number -> where it is on the page
    used: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for span in page.get_texttrace():
        # GlyphLessFont is the empty font of a scan's OCR text.
        if span["type"] == _INVISIBLE or "glyphless" in span["font"].lower():
            continue
        # The direction as displayed, on a /Rotate page too: only upright
        # characters can be compared.
        turn = page.rotation_matrix
        direction = fitz.Point(span["dir"]) * fitz.Matrix(turn.a, turn.b, turn.c, turn.d, 0, 0)
        if direction.x < 0.99:
            continue
        for code, glyph, _origin, bbox in span["chars"]:
            if 48 <= code <= 57:                    # "0" to "9"
                used[span["font"]][chr(code)][glyph].append(bbox)

    found = []
    for font, digits in used.items():
        for digit, glyphs in digits.items():
            if len(glyphs) < 2:
                continue                            # nearly every digit stops here
            drawings = {glyph: drawing for glyph, boxes in list(glyphs.items())[:MAX_CUTS]
                        if (drawing := digit_drawing(
                            page, fitz.Rect(boxes[0]) * page.rotation_matrix)) is not None}
            unlike = {glyph for a, b in combinations(drawings, 2)
                      if likeness(drawings[a], drawings[b]) < SAME_DRAWING for glyph in (a, b)}
            for glyph in sorted(unlike):
                shown = reads_as_another(drawings[glyph], digit)
                if shown is not None:
                    found.append({"font": font, "read": digit, "shown": shown,
                                  "bboxes": glyphs[glyph]})
    return found


def check_micro_subset(doc: "fitz.Document", page: "fitz.Page") -> list[dict]:
    """Fonts embedded twice, whose second copy only writes an amount."""
    copies: dict[str, list[int]] = defaultdict(list)
    composite = set()
    for xref, _ext, kind, basefont, *_ in page.get_fonts(full=True):
        name = extract_base_font_name(basefont)[0].replace(" ", "").lower()
        if xref and xref not in copies[name]:
            copies[name].append(xref)
        if kind == "Type0":
            composite.add(xref)
    twice = {name: fonts for name, fonts in copies.items()
             if len(fonts) > 1 and composite.intersection(fonts)}
    if not twice:
        return []                                   # nearly every page stops here

    texts: dict[int, list[bytes]] = defaultdict(list)
    for operation in _text_operations(doc, page):
        texts[operation.font].append(operation.text)

    found = []
    for name, fonts in twice.items():
        main = max(fonts, key=lambda font: len(texts[font]))
        if len(texts[main]) < MAIN_FONT_MIN_OPERATIONS:
            continue
        main_program = _font_program(doc, main)
        for font in fonts:
            if (font == main or font not in composite
                    or not 1 <= len(texts[font]) <= PATCH_MAX_OPERATIONS):
                continue
            program = _font_program(doc, font)
            amount = _amount_only(doc, font, texts[font])
            if amount and program and main_program and program != main_program:
                places = page.search_for(amount)
                found.append({"font": name, "text": amount,
                              # printed twice: which one is the patch is unknown
                              "bboxes": [tuple(places[0])] if len(places) == 1 else []})
    return found


def _font_program(doc: "fitz.Document", font: int) -> bytes:
    """SHA-256 of the embedded font file, b"" when the font is not embedded."""
    content = doc.extract_font(font)[3]
    return hashlib.sha256(content).digest() if content else b""


def check_crossline_value(page: "fitz.Page") -> list[dict]:
    """Values after a "Label :" written in a font the page hardly uses.

    Only spans of different lines: inside one line, check_midline_font_changes
    already looks.
    """
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for number, line in enumerate(block.get("lines", [])):
            for span in line["spans"]:
                if span["text"].strip():
                    spans.append({**span, "text": span["text"].strip(),
                                  "line": (block["number"], number),
                                  "family": font_family(span["font"])})
    uses = Counter(span["family"] for span in spans)
    labels = [s for s in spans if s["text"].endswith(":") and s["family"] != "_cidfont"
              and uses[s["family"]] >= LABEL_FAMILY_MIN_SPANS]
    values = [s for s in spans if s["family"] != "_cidfont"
              and uses[s["family"]] <= VALUE_FAMILY_MAX_SPANS and _VALUE.fullmatch(s["text"])]

    def follows(label: dict, value: dict) -> bool:
        size = label["size"]
        return (label["line"] != value["line"] and label["family"] != value["family"]
                and abs(label["origin"][1] - value["origin"][1]) <= BASELINE_TOLERANCE * size
                and abs(size - value["size"]) <= MAX_SIZE_DIFFERENCE
                and 0 <= value["bbox"][0] - label["bbox"][2] <= MAX_VALUE_GAP * size)

    return [{"label": label["text"], "text": value["text"],
             "font": value["font"], "label_font": label["font"], "bboxes": [value["bbox"]]}
            for value in values for label in labels if follows(label, value)]


# =============================================================================
# ENTRY POINT
# =============================================================================

def _flag(code: str, message: str, hits: list[dict]) -> Flag:
    """One flag per kind of trace, with every place it was seen."""
    instances = [{"page": hit["page"], "bbox": tuple(bbox)}
                 for hit in hits for bbox in hit.pop("bboxes")]
    return Flag(severity="critical", code=code, message=message,
                details={"hits": hits[:5], "instances": instances[:20]})


def find_font_swaps(pdf_path: str) -> list[Flag]:
    """The three checks on the first MAX_PAGES pages. Never raises.

    Example:
        a "9" drawn on the page but declared as "1" -> one
        FONTS_TOUNICODE_DIGIT_COLLISION flag, details["hits"][0] =
        {"page": 0, "font": "LiberationSans", "read": "1", "shown": "9"}
    """
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        logger.warning("font_swaps: cannot open the file: %s", exc)
        return []

    checks = {
        "FONTS_TOUNICODE_DIGIT_COLLISION": check_digit_collision,
        "FONTS_DUPLICATE_MICRO_SUBSET": lambda page: check_micro_subset(doc, page),
        "FONTS_CROSSLINE_RARE_VALUE_FAMILY": check_crossline_value,
    }
    hits: dict[str, list[dict]] = {code: [] for code in checks}
    with doc:
        for number in range(min(len(doc), MAX_PAGES)):
            for code, check in checks.items():
                try:
                    hits[code].extend({"page": number, **hit} for hit in check(doc[number]))
                except Exception as exc:
                    logger.warning("font_swaps: %s failed on page %d: %s", code, number + 1, exc)

    flags = []
    if found := hits["FONTS_TOUNICODE_DIGIT_COLLISION"]:
        flags.append(_flag(
            "FONTS_TOUNICODE_DIGIT_COLLISION",
            f"Page {found[0]['page'] + 1} shows a {found[0]['shown']} that software reads "
            f"as a {found[0]['read']} (font {found[0]['font']})", found))
    if found := hits["FONTS_DUPLICATE_MICRO_SUBSET"]:
        flags.append(_flag(
            "FONTS_DUPLICATE_MICRO_SUBSET",
            f"On page {found[0]['page'] + 1}, '{found[0]['text']}' is written with a second "
            f"copy of the font {found[0]['font']} that writes nothing else", found))
    if found := hits["FONTS_CROSSLINE_RARE_VALUE_FAMILY"]:
        flags.append(_flag(
            "FONTS_CROSSLINE_RARE_VALUE_FAMILY",
            f"On page {found[0]['page'] + 1}, '{found[0]['label']} {found[0]['text']}' "
            f"changes font between the label ({found[0]['label_font']}) and the value "
            f"({found[0]['font']})", found))
    return flags
