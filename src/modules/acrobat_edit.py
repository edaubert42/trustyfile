"""
Acrobat "Edit text" marker: find the text Acrobat's edit tool touched.

When someone changes text with Acrobat's "Edit PDF" tool, Acrobat writes a
marker named /TouchUp_TextEdit into the page's content stream, next to the
text object it rewrote. The marker is part of the page itself, not of the
file's metadata or history: it survives a full rewrite of the file, where
dates, XMP and earlier revisions are all lost (tests/test_corpus_rewrite.py).

What the marker proves: text on this page was edited in Acrobat. It does NOT
say by whom. An issuer who retouches its own template in Acrobat leaves the
same marker on every document made from it (measured 2026-11-13: a tax notice
with a valid 2D-Doc signature carries 4, all next to template labels).

Where the edit is: measured on 3 forged documents whose changes are known
from their revision history, the changed text always sits in a text block
NEXT TO a marker, sometimes the block before it, sometimes the one after.
So both neighbours are reported as "touched", never one exact word.

This file only DETECTS. It emits no flag and has no effect on the score.

What is read: the page's own content streams and the form XObjects the page
can draw, nested ones included (see content_streams). A form XObject is a
small drawing stored apart from the page and painted by name ("/Fm0 Do");
editors and stamping tools often put the text they add or rewrite in one.

Limits: only the first MAX_PAGES pages, and forms nested at most
MAX_FORM_DEPTH deep. Annotation appearances are not read.

Background on content streams, for the reader:
    A page's content stream is a small program. Text is drawn between the
    operators BT (begin text) and ET (end text):

        BT /F1 12 Tf 72 700 Td (Total TTC 120,00 EUR) Tj ET

    Operands come first, the operator last. "(...)" and "<...>" are strings
    (the text to draw), "/F1" is a name, "Tj" draws a string.
"""

import logging
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

MARKER_NAME = b"/TouchUp_TextEdit"

# Pages read per document. An invoice or a payslip fits in a few pages.
MAX_PAGES = 20
# A content stream larger than this is not scanned (hostile or huge input).
MAX_STREAM_BYTES = 5_000_000
# Form XObjects nest (a form can draw another form). A form drawn by the page
# itself is at depth 1; anything deeper than this is not followed.
MAX_FORM_DEPTH = 16
# Touched lines reported per document: enough to show, bounded for display.
MAX_LINES = 12

_WHITESPACE = b" \t\r\n\x0c\x00"
_DELIMITERS = b"()<>[]{}/%"
# End of an inline image: the operator EI standing alone.
_INLINE_IMAGE_END = re.compile(rb"\sEI(?=\s|$)")
# A reference to another object of the file, "12 0 R": group 1 is its number.
# The file controls the text searched: (?<!\d) lets a match start only at the
# first digit of a run, so a very long run is read once, not once per digit.
_REFERENCE = re.compile(r"(?<!\d)(\d{1,10})\s+\d+\s+R\b")
# The same with the name it goes by: "/Fm0 12 0 R".
_NAMED_REFERENCE = re.compile(r"/([^\s/<>\[\]()]+)\s+(\d{1,10})\s+\d+\s+R\b")


class Token(NamedTuple):
    """One piece of a content stream, by position (the bytes are not copied).

    kind is "string" for (...) and <...>, "name" for /Something, "operator"
    for a bare word or number (BT, ET, Tj, 12, 0.5), "other" for brackets.
    """
    kind: str
    start: int
    end: int


@dataclass
class TouchedLine:
    """One visible line of text that sits in a block next to a marker."""
    page: int                                   # 0-based page number
    text: str
    bbox: tuple[float, float, float, float]     # x0, y0, x1, y1 in page points


@dataclass
class AcrobatTextEdits:
    """What find_acrobat_text_edits found in a document."""
    marker_count: int = 0
    lines: list[TouchedLine] = field(default_factory=list)


# =============================================================================
# STEP 0 - the streams that draw a page: its own, then its form XObjects
# =============================================================================

def resources_owner(doc: "fitz.Document", page_xref: int) -> int | None:
    """Object holding the page's /Resources: the page, or one of its parents.

    Pages hang in a tree, and a page without /Resources uses the ones of the
    closest parent that has some. `seen` stops a malformed tree that loops.
    """
    seen: set[int] = set()
    xref = page_xref
    while xref not in seen:
        seen.add(xref)
        if doc.xref_get_key(xref, "Resources")[0] != "null":
            return xref
        kind, parent = doc.xref_get_key(xref, "Parent")
        if kind != "xref":
            return None                     # top of the tree, nothing found
        xref = int(parent.split()[0])       # "7 0 R" -> 7
    return None


def resource_names(doc: "fitz.Document", owner: int, kind: str,
                   known: dict[tuple[int, str], dict[bytes, int]]) -> dict[bytes, int]:
    """Names of one kind listed in the /Resources of an object -> object numbers.

    Why not PyMuPDF's page.get_fonts() or get_xobjects(): see page_form_xrefs.

    Args:
        doc: The open document.
        owner: Object number of a page (see resources_owner) or of a form.
        kind: "Font" or "XObject".
        known: Lists already read, updated here: many forms can share a long one.

    Example:
        "<</F1 12 0 R/F#32 13 0 R>>" -> {b"F1": 12, b"F2": 13}
    """
    asked = (owner, f"names of {kind}")
    if asked in known:
        return known[asked]
    key = f"Resources/{kind}"
    if doc.xref_get_key(owner, "Resources")[0] == "xref":       # an object of its own
        owner, key = int(doc.xref_get_key(owner, "Resources")[1].split()[0]), kind
    value_kind, value = doc.xref_get_key(owner, key)
    if value_kind == "xref":                                    # the list too
        owner, key = int(value.split()[0]), ""
    if (owner, key) not in known:
        if not key:
            value = doc.xref_object(owner, compressed=True)
        known[owner, key] = {name_bytes(name.encode()): int(xref)
                             for name, xref in _NAMED_REFERENCE.findall(value)}
    known[asked] = known[owner, key]
    return known[asked]


def name_bytes(name: bytes) -> bytes:
    """What a name written in a PDF stands for, without its slash: b"Fm#31" -> b"Fm1"."""
    return re.sub(rb"#([0-9A-Fa-f]{2})", lambda code: bytes.fromhex(code[1].decode()), name)


def _listed_forms(doc: "fitz.Document", owner: int,
                  visited: set[tuple[str, int]]) -> list[int]:
    """Form XObjects listed in the /Resources of one object and not met before.

    /Resources /XObject maps names to references: "<</Fm0 12 0 R/Im0 13 0 R>>".
    It lists images as well: only the entries of /Subtype /Form are returned.

    /Resources and its /XObject dictionary can each be an object of their own,
    shared by many forms. A shared one is read once: thousands of forms
    pointing at the same long list would otherwise cost its length each time.

    Args:
        doc: The open document.
        owner: Object number of a page or of a form.
        visited: (role, object number) pairs already handled, updated here.
            The role is kept because a malformed file can use one object both
            as a form and as a dictionary.

    Example:
        With 12 a form and 13 an image, the dictionary above gives [12];
        a second call with the same `visited` gives [].
    """
    key = "Resources/XObject"
    kind, value = doc.xref_get_key(owner, "Resources")
    if kind == "xref":                      # /Resources is its own object
        owner = int(value.split()[0])
        if ("resources", owner) in visited:
            return []
        visited.add(("resources", owner))
        key = "XObject"

    kind, value = doc.xref_get_key(owner, key)
    if kind == "xref":                      # the list is its own object
        listing = int(value.split()[0])
        if ("list", listing) in visited:
            return []
        visited.add(("list", listing))
        value = doc.xref_object(listing, compressed=True)
    elif kind != "dict":
        return []

    forms: list[int] = []
    for number in _REFERENCE.findall(value):
        xref = int(number)
        if ("entry", xref) in visited:
            continue
        visited.add(("entry", xref))
        # A broken file can point outside its own object table.
        if 0 < xref < doc.xref_length() and doc.xref_is_xobject(xref):
            forms.append(xref)
    return forms


def page_form_xrefs(doc: "fitz.Document", page: "fitz.Page") -> list[int]:
    """Every form XObject a page can draw, nested ones included, each once.

    The walk goes level by level: the forms the page lists, then the forms
    those list, and so on. Two guards, because the file may be hostile:
    `visited` (a form that lists itself, or two that list each other, is
    read once) and MAX_FORM_DEPTH.

    Why not PyMuPDF's page.get_xobjects(): it stops reading a list at the
    first form it already met, so the forms after it would be missed.

    Never raises: a form that cannot be read is skipped, so one broken form
    does not hide what the rest of the document holds.

    Example:
        A page drawing form 12, itself drawing form 15 -> [12, 15].
    """
    visited: set[tuple[str, int]] = set()
    found: list[int] = []
    try:
        owner = resources_owner(doc, page.xref)
    except Exception as exc:
        logger.debug("page %s: resources not readable: %s", page.number, exc)
        return found

    level = [] if owner is None else [owner]
    for _ in range(MAX_FORM_DEPTH):
        next_level: list[int] = []
        for parent in level:
            try:
                next_level += _listed_forms(doc, parent, visited)
            except Exception as exc:
                logger.debug("object %s: forms not readable: %s", parent, exc)
        if not next_level:
            break
        found += next_level
        level = next_level
    return found


def content_streams(doc: "fitz.Document", page: "fitz.Page") -> Iterator[tuple[int, bytes]]:
    """Yield (xref, decompressed bytes) of each stream that draws a page.

    The page's own content streams come first, then its form XObjects. Empty
    streams and those above MAX_STREAM_BYTES are left out.

    Example:
        A page whose stream (object 5) draws form 12 ->
        (5, b"q /Fm0 Do Q"), then (12, b"BT (Total) Tj ET").
    """
    page_xrefs = page.get_contents()
    for xref in page_xrefs:
        stream = doc.xref_stream(xref)
        if stream and len(stream) <= MAX_STREAM_BYTES:
            yield xref, stream

    for xref in page_form_xrefs(doc, page):
        if xref in page_xrefs:
            continue                        # malformed: already read as the page
        try:
            stream = doc.xref_stream(xref)
        except Exception as exc:
            logger.debug("form %s: stream not readable: %s", xref, exc)
            continue
        if stream and len(stream) <= MAX_STREAM_BYTES:
            yield xref, stream


# =============================================================================
# STEP 1 - cut the content stream into tokens
# =============================================================================

def _end_of_literal_string(stream: bytes, start: int) -> int:
    """Index just past the literal string "(...)" that opens at `start`.

    Parentheses nest and a backslash escapes the next byte, so "(a (b) \\) c)"
    is ONE string. An unclosed string runs to the end of the stream.
    """
    depth = 0
    i = start
    n = len(stream)
    while i < n:
        byte = stream[i:i + 1]
        if byte == b"\\":
            i += 2              # skip the escaped byte, whatever it is
            continue
        if byte == b"(":
            depth += 1
        elif byte == b")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def tokenize(stream: bytes) -> list[Token]:
    """Cut a content stream into tokens.

    Why not a regex search for "BT" and "ET": the text "(RETRAIT ET DEPOT)"
    contains ET, and so can the binary data of an inline image. Only a pass
    that knows where strings begin and end tells an operator from text.

    Args:
        stream: Decompressed bytes of one content stream.

    Returns:
        The tokens in stream order. Whitespace and comments are dropped.

    Example:
        >>> s = b"BT (A ET B) Tj ET"
        >>> [(t.kind, s[t.start:t.end]) for t in tokenize(s)]
        [('operator', b'BT'), ('string', b'(A ET B)'), ('operator', b'Tj'), ('operator', b'ET')]
    """
    tokens: list[Token] = []
    i = 0
    n = len(stream)
    while i < n:
        byte = stream[i:i + 1]

        if byte in _WHITESPACE:
            i += 1
            continue

        if byte == b"%":                        # comment: runs to end of line
            while i < n and stream[i:i + 1] not in b"\r\n":
                i += 1
            continue

        if byte == b"(":                        # literal string
            end = _end_of_literal_string(stream, i)
            tokens.append(Token("string", i, end))
            i = end
            continue

        if stream[i:i + 2] in (b"<<", b">>"):   # dictionary brackets
            tokens.append(Token("other", i, i + 2))
            i += 2
            continue

        if byte == b"<":                        # hex string: <0041 0042>
            close = stream.find(b">", i)
            end = n if close == -1 else close + 1
            tokens.append(Token("string", i, end))
            i = end
            continue

        if byte in b"[]{})>":                   # array brackets, stray closers
            tokens.append(Token("other", i, i + 1))
            i += 1
            continue

        # A name (/F1) or a bare word (BT, Tj, 12.5): runs to the next
        # whitespace or delimiter.
        end = i + 1
        while end < n and stream[end:end + 1] not in _WHITESPACE \
                and stream[end:end + 1] not in _DELIMITERS:
            end += 1
        kind = "name" if byte == b"/" else "operator"
        tokens.append(Token(kind, i, end))

        # "ID" starts the raw bytes of an inline image, which follow no
        # syntax at all: jump straight to the EI that closes it.
        if kind == "operator" and stream[i:end] == b"ID":
            image_end = _INLINE_IMAGE_END.search(stream, end)
            end = n if image_end is None else image_end.end()
        i = end
    return tokens


# =============================================================================
# STEP 2 - find the text blocks and the markers, pick the neighbours
# =============================================================================

def text_blocks_and_markers(
    stream: bytes, tokens: list[Token],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Locate every BT..ET text block and every Acrobat marker.

    Args:
        stream: The content stream the tokens were cut from.
        tokens: Result of tokenize(stream).

    Returns:
        (blocks, markers). A block is (index of its BT token, index of its ET
        token). A marker is the index of its /TouchUp_TextEdit token.

    Example:
        >>> s = b"BT (a) Tj ET /TouchUp_TextEdit MP BT (b) Tj ET"
        >>> text_blocks_and_markers(s, tokenize(s))
        ([(0, 3), (6, 9)], [4])
    """
    blocks: list[tuple[int, int]] = []
    markers: list[int] = []
    block_start: int | None = None

    for index, token in enumerate(tokens):
        word = stream[token.start:token.end]
        if token.kind == "operator" and word == b"BT":
            block_start = index
        elif token.kind == "operator" and word == b"ET" and block_start is not None:
            blocks.append((block_start, index))
            block_start = None
        elif token.kind == "name" and word == MARKER_NAME:
            markers.append(index)
    return blocks, markers


def blocks_next_to_markers(
    blocks: list[tuple[int, int]], markers: list[int],
) -> list[tuple[int, int]]:
    """Return the text block just before and just after each marker.

    Both neighbours are kept: the edited text was found on either side,
    depending on the document (see the module docstring).

    Example:
        Blocks A B C D with one marker between B and C -> [B, C].
        >>> blocks_next_to_markers([(0, 3), (4, 7), (10, 13), (14, 17)], [8])
        [(4, 7), (10, 13)]
    """
    chosen: set[tuple[int, int]] = set()
    for marker in markers:
        before = [b for b in blocks if b[1] < marker]
        after = [b for b in blocks if b[0] > marker]
        if before:
            chosen.add(before[-1])      # last block that ends before the marker
        if after:
            chosen.add(after[0])        # first block that starts after it
    return sorted(chosen)


# =============================================================================
# STEP 3 - blank those blocks, see which words disappear
# =============================================================================

def blank_blocks(stream: bytes, tokens: list[Token],
                 blocks: list[tuple[int, int]]) -> bytes:
    """Copy of the stream in which the chosen blocks draw no text.

    Each string inside a chosen block is replaced by an empty one. Everything
    else stays (font selection, positions, colours), so the rest of the page
    is drawn exactly as before. Deleting the whole block instead could change
    the font or position state that later text relies on.

    Example:
        >>> s = b"BT (keep) Tj ET BT (gone) Tj ET"
        >>> blank_blocks(s, tokenize(s), [(4, 7)])
        b'BT (keep) Tj ET BT () Tj ET'
    """
    pieces: list[bytes] = []
    copied_up_to = 0
    for first, last in blocks:
        for token in tokens[first:last + 1]:
            if token.kind != "string":
                continue
            pieces.append(stream[copied_up_to:token.start])
            # Keep the string's own syntax: () stays literal, <> stays hex.
            pieces.append(b"()" if stream[token.start:token.start + 1] == b"(" else b"<>")
            copied_up_to = token.end
    pieces.append(stream[copied_up_to:])
    return b"".join(pieces)


def _word_key(word: tuple) -> tuple:
    """Identity of a word on a page: its text and its box, rounded to a point."""
    x0, y0, x1, y1, text = word[:5]
    return (text, round(x0), round(y0), round(x1), round(y1))


def _vanished_lines(original: "fitz.Page", blanked: "fitz.Page") -> list[TouchedLine]:
    """Lines of the original page whose words are missing from the blanked one.

    PyMuPDF returns each word as (x0, y0, x1, y1, text, block_no, line_no,
    word_no). Words are grouped by (block_no, line_no) of the ORIGINAL page,
    PyMuPDF's own notion of a visual line.
    """
    remaining = Counter(_word_key(w) for w in blanked.get_text("words"))

    lines: dict[tuple[int, int], list[tuple]] = {}
    for word in original.get_text("words"):
        key = _word_key(word)
        if remaining[key] > 0:
            remaining[key] -= 1         # still drawn: not a touched word
            continue
        lines.setdefault((word[5], word[6]), []).append(word)

    touched: list[TouchedLine] = []
    for words in lines.values():
        words.sort(key=lambda w: w[0])  # left to right
        touched.append(TouchedLine(
            page=original.number,
            text=" ".join(w[4] for w in words),
            bbox=(min(w[0] for w in words), min(w[1] for w in words),
                  max(w[2] for w in words), max(w[3] for w in words)),
        ))
    touched.sort(key=lambda line: (line.bbox[1], line.bbox[0]))   # top to bottom
    return touched


def find_acrobat_text_edits(file_path: str) -> AcrobatTextEdits:
    """Find Acrobat's edit markers in a PDF and the text lines next to them.

    Never raises: on a file that cannot be read, returns what was found so far.

    Args:
        file_path: Path of the PDF.

    Returns:
        marker_count: number of /TouchUp_TextEdit markers in the page streams
            and form XObjects. A form drawn on several pages counts once.
        lines: the visible lines sitting in a text block next to a marker
            (at most MAX_LINES), each with its page and its box.

    Example:
        An invoice whose recipient was retyped in Acrobat:
            marker_count = 2
            lines = [TouchedLine(page=0, text="Destinataire : EDOUARD AUBERT", ...),
                     TouchedLine(page=0, text="ROUTE DU PAVE DES GARDES", ...), ...]
        A file Acrobat never edited: marker_count = 0, lines = [].
    """
    found = AcrobatTextEdits()
    counted: set[int] = set()       # streams whose markers are in the count
    try:
        # `scratch` is a second, in-memory view of the same file. Its streams
        # are overwritten below and it is never saved: the file is untouched.
        with fitz.open(file_path) as doc, fitz.open(file_path) as scratch:
            for page in doc.pages(0, min(doc.page_count, MAX_PAGES)):
                page_blanked = False
                for xref, stream in content_streams(doc, page):
                    if MARKER_NAME not in stream:
                        continue        # cheap test first: most pages stop here

                    tokens = tokenize(stream)
                    blocks, markers = text_blocks_and_markers(stream, tokens)
                    # The same form can be drawn on every page: its markers
                    # count once, its lines are reported on each page.
                    if xref not in counted:
                        counted.add(xref)
                        found.marker_count += len(markers)

                    neighbours = blocks_next_to_markers(blocks, markers)
                    if neighbours:
                        scratch.update_stream(
                            xref, blank_blocks(stream, tokens, neighbours))
                        page_blanked = True

                if page_blanked and len(found.lines) < MAX_LINES:
                    found.lines += _vanished_lines(page, scratch[page.number])
    except Exception as exc:  # malformed PDF: keep the partial result
        logger.warning("acrobat_edit: could not read %s: %s", file_path, exc)

    found.lines = found.lines[:MAX_LINES]
    return found
