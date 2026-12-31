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

find_acrobat_text_edits DETECTS; check_acrobat_text_edit makes the flag.

What is read: the page's own content streams and the form XObjects the page
can draw, nested ones included (see content_streams). A form XObject is a
small drawing stored apart from the page and painted by name ("/Fm0 Do");
editors and stamping tools often put the text they add or rewrite in one.

Limits: only the first MAX_PAGES pages, and forms nested at most
MAX_FORM_DEPTH deep. Annotation appearances are not read.

How a content stream is read: src/modules/shared/content_stream.py.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.content_stream import MAX_PAGES, Token, content_streams, plain_names, tokenize

logger = logging.getLogger(__name__)

MARKER_NAME = b"/TouchUp_TextEdit"

# Touched lines reported per document: enough to show, bounded for display.
MAX_LINES = 12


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
# STEP 1 - find the text blocks and the markers, pick the neighbours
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
# STEP 2 - blank those blocks, see which words disappear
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
            lines = [TouchedLine(page=0, text="Destinataire : JEAN DUPONT", ...),
                     TouchedLine(page=0, text="12 RUE DES LILAS", ...), ...]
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
                    stream = plain_names(stream)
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


def check_acrobat_text_edit(pdf_path: str) -> list[Flag]:
    """Flag text that was changed with Acrobat's "Edit text" tool.

    Acrobat leaves a /TouchUp_TextEdit marker in the page next to the text it
    rewrote (see the top of this file). The marker is in the page
    itself, so it is still there after the file's dates, XMP and revisions
    have been wiped by a rewrite.

    The flag lists the visible lines sitting next to a marker, each with its
    page and box, in the "instances" shape the preview draws.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        One high flag when at least one marker is found, else an empty list.

    Example:
        Invoice whose recipient block was retyped in Acrobat ->
        [Flag(high, STRUCT_ACROBAT_TEXT_EDIT, details={"marker_count": 2,
          "instances": [{"page": 0, "bbox": (301, 231, 531, 243),
                         "text": "Destinataire : JEAN DUPONT"}, ...]})]
    """
    edits = find_acrobat_text_edits(pdf_path)
    if edits.marker_count == 0:
        return []

    return [Flag(
        severity="high",
        code="STRUCT_ACROBAT_TEXT_EDIT",
        message=(f"Text was edited with Adobe Acrobat's text tool "
                 f"({edits.marker_count} edit marker(s) in the page content)"),
        details={
            "marker_count": edits.marker_count,
            # page is 0-based here, like every other "instances" entry
            "instances": [{"page": line.page, "bbox": line.bbox, "text": line.text}
                          for line in edits.lines],
            "explanation": "Acrobat marks the text blocks its edit tool rewrote. "
                           "The lines listed sit next to a marker: the change "
                           "is in one of them. An issuer's software does not "
                           "leave this marker, a manual edit does.",
        },
    )]
