"""
What each font of a page writes, in drawing order.

A page draws its text with operators ("(120,00) Tj"), in its own content stream
and in its form XObjects. PyMuPDF gives the text drawn but not which copy of a
font drew it: font_swaps.py and layout/typeface.py need it.

The streams come from content_stream.py, which also says what a form XObject is.
"""
import logging
import re
from collections import defaultdict
from collections.abc import Iterator
from itertools import chain, repeat
from typing import NamedTuple

import fitz  # PyMuPDF

from src.modules.shared.content_stream import content_streams, page_form_xrefs, resources_owner, tokenize

logger = logging.getLogger(__name__)

_SHOW_OPERATORS = (b"Tj", b"TJ", b"'", b'"')
_NUMBER = re.compile(rb"[-+.\d]+$")
INVISIBLE = 3      # text render mode of a scan's hidden OCR text
# A named reference to another object: "/Fm0 12 0 R".
_NAMED_REFERENCE = re.compile(r"/([^\s/<>\[\]()]+)\s+(\d{1,10})\s+\d+\s+R\b")

MAX_DRAWN_ITEMS = 200_000   # text operators and forms followed on one page
MAX_DRAWN_BYTES = 2_000_000 # and the text they write
MAX_FORM_DEPTH = 10


class TextOperation(NamedTuple):
    """One text operator of a page: the font it uses and the bytes it draws."""
    font: int       # object number of the font
    text: bytes


def resource_names(doc: "fitz.Document", owner: int, kind: str,
                   known: dict[tuple[int, str], dict[bytes, int]]) -> dict[bytes, int]:
    """Names of one kind listed in the /Resources of an object -> object numbers.

    Why not PyMuPDF's page.get_fonts() or get_xobjects(): see page_form_xrefs.
    Never raises: a list that cannot be read is empty.

    Args:
        doc: The open document.
        owner: Object number of a page (see resources_owner) or of a form.
        kind: "Font" or "XObject".
        known: Lists already read, updated here: many forms can share a long one.

    Example:
        "<</F1 12 0 R/F#32 13 0 R>>" -> {b"F1": 12, b"F2": 13}
    """
    asked = (owner, f"names of {kind}")
    if asked not in known:
        try:
            known[asked] = _read_names(doc, owner, kind, known)
        except Exception as exc:
            logger.debug("object %s: %s names not readable: %s", owner, kind, exc)
            known[asked] = {}
    return known[asked]


def _read_names(doc: "fitz.Document", owner: int, kind: str,
                known: dict[tuple[int, str], dict[bytes, int]]) -> dict[bytes, int]:
    """See resource_names. The resources, and the list in them, can each be an
    object of their own."""
    place = (owner, f"Resources/{kind}")
    value_kind, value = doc.xref_get_key(owner, "Resources")
    if value_kind == "xref":
        place = (int(value.split()[0]), kind)
    if place not in known:
        value_kind, value = doc.xref_get_key(*place)
        if value_kind == "xref":
            place = (int(value.split()[0]), "")
    if place not in known:
        if not place[1]:
            value = doc.xref_object(place[0], compressed=True)
        known[place] = {name_bytes(name): int(xref)
                        for name, xref in _NAMED_REFERENCE.findall(value)}
    return known[place]


def name_bytes(name: str) -> bytes:
    """What a name written in a PDF stands for, without its slash: "Fm#31" -> b"Fm1".

    A name can hold any byte, not only UTF-8 text.
    """
    return re.sub(rb"#([0-9A-Fa-f]{2})", lambda code: bytes.fromhex(code[1].decode()),
                  name.encode("utf-8", "surrogateescape"))


_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
_ESCAPE = re.compile(rb"\\([0-7]{1,3}|\r\n|.)", re.S)


def string_bytes(token: bytes) -> bytes:
    """The bytes a PDF string stands for, written "(...)" or "<...>".

    Examples:
        >>> string_bytes(b"(a\\\\051)"), string_bytes(b"<0041>")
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


def page_fonts(doc: "fitz.Document", page: "fitz.Page") -> dict[int, tuple[str, str]]:
    """Fonts a page and its forms can use: number -> (name, "Type0", "TrueType"...).

    Example:
        {12: ("ABCDEF+Arial", "Type0")}
    """
    known: dict = {}
    owners = (resources_owner(doc, page.xref), *page_form_xrefs(doc, page))
    lists = [resource_names(doc, owner, "Font", known) for owner in owners if owner]
    fonts = {}
    for names in {id(names): names for names in lists}.values():        # a shared list, once
        for xref in names.values():
            if xref not in fonts and 0 < xref < doc.xref_length():
                fonts[xref] = tuple(
                    name_bytes(doc.xref_get_key(xref, key)[1].lstrip("/")).decode("utf-8", "backslashreplace")
                    for key in ("BaseFont", "Subtype"))
    return fonts


def text_operations(doc: "fitz.Document", page: "fitz.Page", hidden: bool = False) -> list[TextOperation]:
    """Every visible text operator of a page, in drawing order: the text of a form
    comes where the page draws it, as many times as it does. With `hidden`, the
    invisible text too.

    Fonts and forms are named by the resources of the stream that uses them, so
    the same name can be two fonts. A form without a name uses the page's. The
    font and the render mode are part of the state that q saves and Q restores.
    """
    page_owner = resources_owner(doc, page.xref)
    known: dict = {}

    def find(kind: str, token: bytes, owner: int) -> int | None:
        name = name_bytes(token[1:].decode("utf-8", "surrogateescape"))
        for lister in (owner, page_owner):
            if lister and name in (names := resource_names(doc, lister, kind, known)):
                return names[name]
        return None

    page_streams = set(page.get_contents())
    # 0 for the page, or a form -> its operators, and the number of the forms it draws
    drawn: dict[int, list[TextOperation | int]] = defaultdict(list)
    state: tuple[int | None, int] = (None, 0)
    saved: list[tuple[int | None, int]] = []
    operands: list[tuple[str, bytes]] = []      # the operator may be in the next stream of the page

    for xref, stream in content_streams(doc, page):
        owner = 0 if xref in page_streams else xref
        if owner:                           # a form starts afresh
            state, saved, operands = (None, 0), [], []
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
                state = (find("Font", operands[-2][1], owner), state[1])
            elif word == b"Tr" and operands:
                state = (state[0], int(operands[-1][1]) if operands[-1][1].isdigit() else 0)
            elif word in _SHOW_OPERATORS and state[0] and (hidden or state[1] != INVISIBLE):
                text = b"".join(string_bytes(w) for kind, w in operands if kind == "string")
                drawn[owner].append(TextOperation(state[0], text))
            elif word == b"Do" and operands:
                form = find("XObject", operands[-1][1], owner)
                if form:                    # an image has no text: drawn[it] is empty
                    drawn[owner].append(form)
            operands = []

    operations: list[TextOperation] = []
    stack, size = [iter(drawn[0])], 0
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
        if not stack or size > MAX_DRAWN_BYTES:
            break
    if stack:
        logger.warning("text_operators: too much text on page %d, the rest is not read", page.number + 1)
    return operations


def character_codes(doc: "fitz.Document", font: int, text: bytes) -> list[int]:
    """Cut the bytes of a string into character codes.

    One byte per character, two for a composite font (/Type0) with the usual
    Identity encoding. Another encoding is not read: [].
    """
    if doc.xref_get_key(font, "Subtype")[1] != "/Type0":
        return list(text)
    if not doc.xref_get_key(font, "Encoding")[1].startswith("/Identity"):
        return []
    return [int.from_bytes(text[i:i + 2], "big") for i in range(0, len(text) - 1, 2)]


def copy_of_each_character(page: "fitz.Page", spans: list[dict],
                           operations: list[TextOperation]) -> Iterator[int | None]:
    """The font (object number) that draws each character of `spans`, in order.

    `spans` are the visible ones of page.get_texttrace(), `operations` those of the page.

    MuPDF only gives the font's name. When a page embeds two copies of one font,
    the same drawing number can be a 1 in one and a 9 in the other: the text
    operators, read in the same order, tell which copy each character comes from.

    Form fields and annotations are drawn after the page: None for them. A ligature is
    one drawing: its "i" has a negative number, and comes from the copy of its "f".

    shortcut: None for the whole page when the two readings disagree (an encoding
    we do not read, a hidden layer): two copies are then taken for one.
    """
    doc = page.parent
    drawn = [(operation, character_codes(doc, operation.font, operation.text)) for operation in operations]
    fonts = [operation.font for operation, codes in drawn for _ in codes]
    letters = [(span["font"], char[1] >= 0) for span in spans for char in span["chars"]]
    traced = [name for name, is_drawn in letters if is_drawn]
    annotated = page.first_annot or page.first_widget
    if (all(codes or not operation.text for operation, codes in drawn)
            and (len(fonts) == len(traced) or annotated and len(fonts) < len(traced))
            and len(set(zip(fonts, traced))) == len(set(fonts))):       # one name per copy
        copies, copy, found = iter(fonts), None, []
        for _name, is_drawn in letters:
            if is_drawn:
                copy = next(copies, None)
            found.append(copy)
        return chain(found, repeat(None))
    logger.info("text_operators: copies of one font not told apart on page %d", page.number + 1)
    return repeat(None)
