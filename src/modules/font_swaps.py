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
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import chain, repeat, takewhile
from typing import Collection, Iterator, NamedTuple

import fitz  # PyMuPDF
import numpy as np

from src.models import Flag
from src.modules.acrobat_edit import MAX_PAGES, content_streams, tokenize
from src.modules.digit_shapes import (
    SAME_DRAWING, PageImage, is_a_digit, likeness, reads_as_another,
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
# Bounds the work on a crafted file. It is counted in bytes and not in tables:
# small copies of a font must not use up the budget before the copy that
# matters (a usual table is a few kilobytes at most).
MAX_TOTAL_CMAP_BYTES = 20_000_000
# An amount is written with ten digits, a few separators and a currency: a
# string that needs more different codes is not one, its table is not read.
MAX_AMOUNT_CODES = 64

# Cross-line value: a label and its value share a baseline, a size and a small
# gap (fractions of the font size; the size difference is in points).
BASELINE_TOLERANCE = 0.12
MAX_VALUE_GAP = 3.0
MAX_SIZE_DIFFERENCE = 0.5
LABEL_FAMILY_MIN_SPANS = 5
VALUE_FAMILY_MAX_SPANS = 2

MAX_DRAWN_ITEMS = 200_000   # text operators and forms followed on one page
MAX_DRAWN_BYTES = 2_000_000 # and the text they write
MAX_FORM_DEPTH = 10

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


def _name(token: bytes) -> bytes:
    """The name a PDF token stands for: b"/Fm#31" -> b"Fm1"."""
    return re.sub(rb"#([0-9A-Fa-f]{2})", lambda code: bytes.fromhex(code[1].decode()), token[1:])


def _text_operations(doc: "fitz.Document", page: "fitz.Page") -> list[TextOperation]:
    """Every visible text operator of a page, in drawing order: the text of a form
    comes where the page draws it, as many times as it does.

    A font is named by the resources of the stream that uses it, so the same
    name can be two fonts: get_fonts gives, for each, the form it belongs to
    (0 for the page). The font and the render mode are part of the state that
    q saves and Q restores.
    """
    fonts = {(owner, name.encode()): xref
             for xref, _e, _t, _b, name, _enc, owner in page.get_fonts(full=True) if xref}
    forms = {(owner, name.encode()): xref for xref, name, owner, *_ in page.get_xobjects()}
    images = {image[7].encode() for image in page.get_images(full=True)}
    all_found = True                        # every form drawn is in `forms`
    page_streams = set(page.get_contents())
    # 0 for the page, or a form -> its operators, and the number of the forms it draws
    drawn: dict[int, list[TextOperation | int]] = defaultdict(list)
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
                name = _name(operands[-2][1])
                state = (fonts.get((owner, name), fonts.get((0, name))), state[1])
            elif word == b"Tr" and operands:
                state = (state[0], int(operands[-1][1]) if operands[-1][1].isdigit() else 0)
            elif word in _SHOW_OPERATORS and state[0] and state[1] != _INVISIBLE:
                text = b"".join(_string_bytes(w) for kind, w in operands if kind == "string")
                drawn[owner].append(TextOperation(state[0], text))
            elif word == b"Do" and operands:
                name = _name(operands[-1][1])
                form = forms.get((owner, name), forms.get((0, name)))
                if form:
                    drawn[owner].append(form)
                elif name not in images:
                    all_found = False
            operands = []

    operations: list[TextOperation] = []
    stack, read, size = [iter(drawn[0])], {0}, 0
    # Bounded: forms drawing forms can multiply, or draw themselves.
    for _ in range(MAX_DRAWN_ITEMS):
        item = next(stack[-1], None)
        if isinstance(item, TextOperation):
            operations.append(item)
            size += len(item.text)
        elif item is None:
            stack.pop()
        elif len(stack) < MAX_FORM_DEPTH:
            stack.append(iter(drawn[item]))
            read.add(item)
        if not stack or size > MAX_DRAWN_BYTES:
            break
    if stack:
        logger.warning("font_swaps: too much text on page %d, the rest is not read", page.number + 1)
    elif not all_found:                     # a form of unknown name: read those left, once
        operations += [item for owner in set(drawn) - read for item in drawn[owner]
                       if isinstance(item, TextOperation)]
    return operations


# =============================================================================
# READING A FONT'S /ToUnicode TABLE
# =============================================================================

_CMAP_SECTION = re.compile(rb"beginbf(char|range)")
# <hex> or a bracket. No part of it can be rescanned: reading stays linear.
_CMAP_TOKEN = re.compile(rb"<([0-9A-Fa-f\s]*)>|([\[\]])")


def _hex(text: bytes) -> int:
    """The number written in hexadecimal; past 32 bits, only "too big"."""
    digits = b"".join(text.split())
    return int(digits or b"0", 16) if len(digits) <= 8 else 1 << 32


def _cmap_ranges(cmap: bytes) -> Iterator[tuple[int, int, int]]:
    """(first code, last code, target of the first) for each line of the table.

    Ranges are not expanded: a few bytes can stand for 65,536 codes.
    """
    # What precedes each "endbf" holds at most one section.
    for chunk in cmap.split(b"endbf")[:-1]:
        start = _CMAP_SECTION.search(chunk)
        if not start:
            continue
        tokens = (match.groups() for match in _CMAP_TOKEN.finditer(chunk, start.end()))
        if start.group(1) == b"char":
            for (code, _), (target, _) in zip(tokens, tokens):     # two by two
                if code is not None and target is not None:
                    yield _hex(code), _hex(code), _hex(target)
            continue
        for (first, _), (last, _), (target, bracket) in zip(tokens, tokens, tokens):
            if first is None or last is None:
                continue
            low, high = _hex(first), _hex(last)
            if bracket:                             # one target per code, listed
                items = takewhile(lambda token: token[1] != b"]", tokens)
                listed = [_hex(item) for item, _ in items if item is not None]
                for code, item in enumerate(listed, start=low):
                    if code <= high:
                        yield code, code, item
            elif target is not None:                # targets follow each other
                yield low, high, _hex(target)


def parse_to_unicode(cmap: bytes, codes: Collection[int]) -> dict[int, str]:
    """What the table says of these codes: {code: character}.

    Only the codes asked for are looked up, so the work depends on the length
    of the table, never on how many codes its ranges cover. Codes that stand
    for several characters (the ligature "fi") are left out: they are never a
    digit. When a code is declared twice, the last one wins, as in readers.

    Example:
        >>> parse_to_unicode(b"beginbfrange <03> <04> <0031> endbfrange "
        ...                  b"beginbfchar <09> <0031> endbfchar", [4, 9])
        {4: '2', 9: '1'}
    """
    table: dict[int, str] = {}
    for low, high, target in _cmap_ranges(cmap):
        for code in codes:
            if low <= code <= high and 0 < target + code - low <= 0xFFFF:
                table[code] = chr(target + code - low)
    return table


class ToUnicodeTables:
    """The document's /ToUnicode tables, read within one budget of bytes."""

    def __init__(self, doc: "fitz.Document") -> None:
        self._doc = doc
        self._bytes_left = MAX_TOTAL_CMAP_BYTES
        # A font used on every page often asks the same question again.
        self._known: dict[tuple[int, frozenset[int]], dict[int, str]] = {}

    def characters(self, font: int, codes: frozenset[int]) -> dict[int, str]:
        """{code: character} for these codes of the font, {} without a table."""
        kind, value = self._doc.xref_get_key(font, "ToUnicode")
        if kind != "xref":
            return {}
        xref = int(value.split()[0])
        if (xref, codes) not in self._known:
            if self._bytes_left <= 0:
                logger.warning("font_swaps: /ToUnicode budget spent, font %d not read", font)
                return {}
            cmap = self._doc.xref_stream(xref) or b""
            if len(cmap) > MAX_CMAP_BYTES:
                logger.warning("font_swaps: /ToUnicode of font %d too long, not read", font)
            self._bytes_left -= min(len(cmap), MAX_CMAP_BYTES)
            self._known[xref, codes] = (
                parse_to_unicode(cmap, codes) if len(cmap) <= MAX_CMAP_BYTES else {})
        return self._known[xref, codes]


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


def _amount_only(doc: "fitz.Document", font: int, texts: list[bytes],
                 tables: ToUnicodeTables) -> str | None:
    """The amount these strings write, None when they write anything else."""
    strings = [_codes(doc, font, text) for text in texts]
    used = frozenset(code for string in strings for code in string)
    if len(used) > MAX_AMOUNT_CODES:
        return None
    table = tables.characters(font, used)
    parts = ["".join(table.get(code, "?") for code in string).strip() for string in strings]
    whole = " ".join(parts)
    if _AMOUNT.fullmatch(whole) or all(_AMOUNT.fullmatch(part) for part in parts):
        return whole
    return None


# =============================================================================
# THE THREE CHECKS
# =============================================================================

# Direction of the text on the page (y goes down) -> turns that put it upright.
_QUARTER_TURNS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


def _copy_of_each_character(page: "fitz.Page", spans: list[dict]) -> Iterator[int | None]:
    """The font (object number) that draws each character of `spans`, in order.

    MuPDF only gives the font's name. When a page embeds two copies of one font,
    the same drawing number can be a 1 in one and a 9 in the other: the text
    operators, read in the same order, tell which copy each character comes from.

    Form fields and annotations are drawn after the page: None for them.

    shortcut: None for the whole page when the two readings disagree (an encoding
    we do not read, a hidden layer): two copies are then taken for one.
    """
    names = Counter(extract_base_font_name(font[3])[0] for font in page.get_fonts(full=True))
    if max(names.values(), default=0) < 2:
        return repeat(None)
    doc = page.parent
    drawn = [(operation, _codes(doc, operation.font, operation.text))
             for operation in _text_operations(doc, page)]
    fonts = [operation.font for operation, codes in drawn for _ in codes]
    traced = [span["font"] for span in spans for _ in span["chars"]]
    annotated = page.first_annot or page.first_widget
    if (all(codes or not operation.text for operation, codes in drawn)
            and (len(fonts) == len(traced) or annotated and len(fonts) < len(traced))
            and len(set(zip(fonts, traced))) == len(set(fonts))):       # one name per copy
        return chain(fonts, repeat(None))
    logger.info("font_swaps: copies of one font not told apart on page %d", page.number + 1)
    return repeat(None)


def check_digit_collision(page: "fitz.Page") -> list[dict]:
    """Drawings declared as a digit another drawing already stands for.

    An honest font can hold two cuts of a digit (aligned and proportional
    figures, small figures of a formula), and a page can use two copies of one
    font: a drawing only counts when it looks like ANOTHER digit.
    """
    # font name -> digit -> (copy of the font, drawing number) -> where it is on the page
    used: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    spans = [span for span in page.get_texttrace() if span["type"] != _INVISIBLE]
    # A negative number is no drawing: the "i" of a ligature "fi".
    for span in spans:
        span["chars"] = [char for char in span["chars"] if char[1] >= 0]
    copies = _copy_of_each_character(page, spans)
    for span in spans:
        chars = list(zip(span["chars"], copies))
        # GlyphLessFont is the empty font of a scan's OCR text.
        if "glyphless" in span["font"].lower():
            continue
        # The direction as displayed. Slanted characters cannot be compared.
        turn = page.rotation_matrix
        direction = fitz.Point(span["dir"]) * fitz.Matrix(turn.a, turn.b, turn.c, turn.d, 0, 0)
        if max(abs(direction.x), abs(direction.y)) < 0.99:
            continue
        turns = _QUARTER_TURNS[round(direction.x), round(direction.y)]
        for (code, glyph, _origin, bbox), copy in chars:
            if 48 <= code <= 57:                    # "0" to "9"
                used[span["font"]][chr(code)][copy, glyph].append((bbox, turns))

    # Nearly every page stops here: one drawing per digit.
    declared_twice = [(font, digit, glyphs) for font, digits in used.items()
                      for digit, glyphs in digits.items() if len(glyphs) > 1]
    if not declared_twice:
        return []

    image = PageImage(page)
    found = []
    for font, digit, glyphs in declared_twice:
        drawings, shown = {}, {}
        for glyph, boxes in glyphs.items():
            # The first place where a digit is seen: one can be covered.
            # Seen nowhere, any ink will do: some fonts draw a 1 as a plain bar.
            drawing = None
            for box, turns in boxes:
                seen = image.digit(fitz.Rect(box) * page.rotation_matrix, turns)
                if seen is not None and is_a_digit(seen):
                    drawing = seen
                    break
                drawing = seen if drawing is None else drawing
            if drawing is not None:
                drawings[glyph] = drawing
                shown[glyph] = reads_as_another(drawing, digit)
        # One drawing for each digit shown is enough to compare with.
        examples = {digit_shown: glyph for glyph, digit_shown in shown.items()}
        for glyph, other_digit in shown.items():
            if other_digit is not None and any(
                    likeness(drawings[glyph], drawings[example]) < SAME_DRAWING
                    for digit_shown, example in examples.items() if digit_shown != other_digit):
                found.append({"font": font, "read": digit, "shown": other_digit,
                              "bboxes": [box for box, _turns in glyphs[glyph]]})
    return found


def check_micro_subset(doc: "fitz.Document", page: "fitz.Page",
                       tables: ToUnicodeTables) -> list[dict]:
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
            amount = _amount_only(doc, font, texts[font], tables)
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


def _place(origin) -> tuple[float, float]:
    """Where a character starts, rounded so that two readings agree."""
    return round(origin[0], 1), round(origin[1], 1)


def _inside_fields(page: "fitz.Page", points: list) -> np.ndarray:
    """For each point, True when it is inside a form field of the page."""
    xy = np.array(points, dtype=float).reshape(-1, 2)
    inside = np.zeros(len(xy), dtype=bool)
    for widget in page.widgets():
        x0, y0, x1, y1 = widget.rect
        inside |= ((xy >= (x0, y0)) & (xy <= (x1, y1))).all(axis=1)
    return inside


def check_crossline_value(page: "fitz.Page") -> list[dict]:
    """Values after a "Label :" written in a font the page hardly uses.

    Only spans of different lines: inside one line, check_midline_font_changes
    already looks. The hidden text of a scan and the values typed in form fields
    are left out: both honestly come in a font of their own.
    """
    painted = {_place(char[2]) for trace in page.get_texttrace()
               if trace["type"] != _INVISIBLE for char in trace["chars"]}
    spans = []
    for block in page.get_text("rawdict")["blocks"]:
        for number, line in enumerate(block.get("lines", [])):
            # Measured along the text's own direction: a turned page changes nothing.
            dx, dy = line["dir"]
            for span in line["spans"]:
                # The first letter: MuPDF may put a space of its own before it.
                first = next((c for c in span["chars"] if not c["c"].isspace()), None)
                if first and _place(first["origin"]) in painted:
                    x, y = first["origin"]
                    corners = [px * dx + py * dy for px in span["bbox"][::2] for py in span["bbox"][1::2]]
                    spans.append({"text": "".join(c["c"] for c in span["chars"]).strip(),
                                  "font": span["font"], "family": font_family(span["font"]),
                                  "size": span["size"], "bbox": span["bbox"],
                                  "direction": (round(dx, 2), round(dy, 2)),
                                  "start": min(corners), "end": max(corners), "baseline": y * dx - x * dy,
                                  "origin": first["origin"], "line": (block["number"], number)})
    typed = _inside_fields(page, [span["origin"] for span in spans])
    spans = [span for span, in_field in zip(spans, typed) if not in_field]
    uses = Counter(span["family"] for span in spans)
    labels = [s for s in spans if s["text"].endswith(":") and s["family"] != "_cidfont"
              and uses[s["family"]] >= LABEL_FAMILY_MIN_SPANS]
    values = [s for s in spans if s["family"] != "_cidfont"
              and uses[s["family"]] <= VALUE_FAMILY_MAX_SPANS and _VALUE.fullmatch(s["text"])]

    labels.sort(key=lambda label: label["baseline"])
    baselines = [label["baseline"] for label in labels]

    def on_baseline(value: dict) -> list[dict]:
        y, reach = value["baseline"], BASELINE_TOLERANCE * (value["size"] + MAX_SIZE_DIFFERENCE)
        return labels[bisect_left(baselines, y - reach):bisect_right(baselines, y + reach)]

    def follows(label: dict, value: dict) -> bool:
        size = label["size"]
        return (label["line"] != value["line"] and label["family"] != value["family"]
                and label["direction"] == value["direction"]
                and abs(label["baseline"] - value["baseline"]) <= BASELINE_TOLERANCE * size
                and abs(size - value["size"]) <= MAX_SIZE_DIFFERENCE
                and 0 <= value["start"] - label["end"] <= MAX_VALUE_GAP * size)

    return [{"label": label["text"], "text": value["text"],
             "font": value["font"], "label_font": label["font"], "bboxes": [value["bbox"]]}
            for value in values for label in on_baseline(value) if follows(label, value)]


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

    tables = ToUnicodeTables(doc)
    checks = {
        "FONTS_TOUNICODE_DIGIT_COLLISION": check_digit_collision,
        "FONTS_DUPLICATE_MICRO_SUBSET": lambda page: check_micro_subset(doc, page, tables),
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
