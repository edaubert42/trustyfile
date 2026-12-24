"""
Grand totals drawn as shapes instead of text (issue #127).

A forger deletes the digits of an invoice total and draws new ones as vector
outlines ("Convert to outlines" in an illustration tool). The page still looks
normal, and every text check goes blind at the one place that matters:

    get_text()  ->  "TOTAL TTC :"            (no amount)
    get_drawings()  ->  8 small filled shapes, side by side, right of the label

The rest of the page keeps its text, so the document does not look like a scan
either. What a finding proves: the total cannot be read by software although a
number is drawn there. An invoicing tool prints its total as text like the rest
of the page, so this is never what it produced.

Called by overlay.analyze_overlay, which passes the page's visual rows (this
module must not import overlay back).
"""
import re

import cv2
import fitz
import numpy as np

from src.models import Flag

# Labels that can only name the amount to pay. The bare "total" is left out on
# purpose: it also heads table columns, where having no digit is normal.
_TOTAL_LABEL_RE = re.compile(
    r"\b(?:total\s+ttc|montant\s+ttc|total\s+[àa]\s+payer|net\s+[àa]\s+payer"
    r"|amount\s+due|total\s+due|grand\s+total|gesamtbetrag|bruttobetrag)\b", re.I)

# A cell that starts with an amount, whatever follows it: "1 200,00 EUR TTC *",
# "1 200 EUR", "1200". Not a rate ("20,00 %") nor a date ("21.12.2026"). Whatever
# follows: missing "200,00 EUR de TVA" is better than flagging a written total.
_CURRENCY = r"(?:[€$£]|(?:EUR|USD|GBP|CHF|euros?)(?![a-z]))"
_AMOUNT_RE = re.compile(
    rf"(?!\d{{1,2}}[./-]\d{{1,2}}[./-]\d){_CURRENCY}?\s*-?\d[\d\s.,'’]*?"
    rf"(?:[.,]\d{{2}}(?!\s*[%\d])|(?<=\d)\s*{_CURRENCY}|(?<=\d)$)", re.I)

# Size of a drawn digit, relative to the height of the label's text box (a text
# box is about 1.4 times the font size, a digit about 0.7 times). The upper
# bound leaves room for a total printed bigger than its label, and stays under
# the borders of a table row, which are at least as high as the text box.
GLYPH_MIN_HEIGHT, GLYPH_MAX_HEIGHT = 0.3, 0.95
# The narrowest digit is a bare "1"; anything thinner is a rule or a border.
GLYPH_MIN_WIDTH, GLYPH_MAX_WIDTH = 0.06, 0.95
# Digits of one number are at most a thousands space apart.
GLYPH_MAX_GAP = 0.8
# "9,00" is the shortest amount: three digits (the comma is too small to count).
MIN_GLYPHS = 3
# Share of its convex hull a solid box fills, and share of its bounding box a
# frame fills (measured on the curves' control points: an oval 0 fills 0.90).
SOLID_MIN_FILL, FRAME_MIN_FILL = 0.97, 0.97
# Luminance of a colour one can write on (0 is black, 1 is white): pale yellow or
# light blue are, the dark blue or red of a printed number are not.
LIGHT_FILL = 0.5


def _subpaths(drawing: dict, matrix: fitz.Matrix) -> list[list[fitz.Point]]:
    """Points of each separate outline in one drawing, turned by `matrix`.

    PyMuPDF returns everything painted by one fill operator as ONE drawing, so
    a whole outlined number is a single item list. A new outline starts where
    a segment does not continue the previous one.

    Example:
        items of "10" outlined -> 3 outlines: the 1, the 0's outside, its inside
    """
    outlines: list[list[fitz.Point]] = []
    open_outline = False  # True while the next segment may continue the last one
    for item in drawing.get("items", []):
        if item[0] in ("re", "qu"):
            quad = item[1].quad if item[0] == "re" else item[1]
            outlines.append([quad.ul, quad.ur, quad.lr, quad.ll])
            open_outline = False
        else:  # "l" (line) and "c" (curve): (kind, start point, ..., end point)
            if not open_outline or abs(outlines[-1][-1] - item[1]) > 0.01:
                outlines.append([])
            outlines[-1].extend(item[1:])
            open_outline = True
    return [[point * matrix for point in points] for points in outlines]


def _bounds(points: list[fitz.Point]) -> fitz.Rect:
    """Bounding box of an outline."""
    xs, ys = [p.x for p in points], [p.y for p in points]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def _luminance(rgb: tuple[float, float, float]) -> float:
    """How light a colour looks: yellow 0.93, light blue 0.8, red 0.21."""
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _is_box_shape(points: list[fitz.Point], has_hole: bool, is_light: bool) -> bool:
    """True when an outline is a box to write in (square or rounded corners).

    A solid box is only one when its colour is light (`is_light`): nobody can
    write in a black block.

    Two facts tell them apart:
    - a digit without a hole (1, 2, 3, 5, 7) has a notch, so it fills clearly
      less than its convex hull. A solid box fills all of it. (A 1 drawn as a
      bare bar does too: _is_blank_boxes needs the whole run to be boxes);
    - a 0 is convex too, but it has a hole and round corners. A box with a hole
      (a border painted as a filled frame) reaches into its four corners.

    Example:
        rounded pale box, no hole   -> True
        black block, no hole        -> False
        rounded frame with its hole -> True
        outside of a 0, with a hole -> False
        a 7                         -> False
    """
    contour = np.array([(p.x, p.y) for p in points], dtype=np.float32)
    area = cv2.contourArea(contour)
    if has_hole:
        bounds = _bounds(points)
        return area >= FRAME_MIN_FILL * bounds.width * bounds.height
    return is_light and area >= SOLID_MIN_FILL * cv2.contourArea(cv2.convexHull(contour))


def _label_box(row: dict) -> fitz.Rect | None:
    """Box of the grand-total label on this visual row, None when it has none.

    None too when the amount is glued to the label, in the same word.

    Examples:
        row "Net   à   payer   :"  -> box from the N to the last r
        row "Total   TTC:1200,00"  -> None
    """
    words, text, spans = row["words"], "", []
    for w in words:
        spans.append((len(text), w))  # where each word starts in `text`
        text += w[4] + " "
    match = _TOTAL_LABEL_RE.search(text)
    if match is None or re.match(r"\S*\d", text[match.end():]):
        return None
    box = fitz.Rect()
    for start, w in spans:
        if match.start() < start + len(w[4]) and start < match.end():
            box |= fitz.Rect(w[:4])
    return box


def _is_blank_boxes(run: list[fitz.Rect], box_shapes: set[tuple]) -> bool:
    """True when a run is only same-sized empty boxes: a form to fill in.

    `box_shapes` holds the bounds of the outlines _is_box_shape accepted.

    Example:
        four white boxes of 6 x 8 pt -> True
        a "1" bar followed by two ovals -> False
    """
    return (all(tuple(box) in box_shapes for box in run)
            and max(b.width for b in run) - min(b.width for b in run) < 0.5
            and max(b.height for b in run) - min(b.height for b in run) < 0.5)


def _is_alone(label: fitz.Rect, painted_spans: list[dict], matrix: fitz.Matrix) -> bool:
    """True when the page shows the label, and no written amount next to it.

    Next to it: a digit right of the label on the same row, or an amount just
    under it, where some invoices print it. Under it only an amount counts:
    "Dont TVA 20 %" is another line. A label nobody sees (the hidden text layer
    of a scan, or of a page drawn as shapes from end to end) is not a label.
    """
    shown, under = False, []
    for span in painted_spans:
        for char in span.get("chars", []):
            x0, y0, x1, y1 = fitz.Rect(char[3]) * matrix
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if label.y0 <= y <= label.y1:
                shown = shown or label.x0 <= x <= label.x1
                if x0 >= label.x1 and chr(char[0]).isdigit():
                    return False
            elif label.y1 < y <= label.y1 + 1.5 * label.height:
                under.append((y, x0, x1, chr(char[0])))
    return shown and not _has_amount_under(label, under)


def _has_amount_under(label: fitz.Rect, chars: list[tuple]) -> bool:
    """True when the first text under the label, in its column, is an amount.

    `chars` are (middle y, x0, x1, character), in any order.
    """
    rows: list[list[tuple]] = []
    for char in sorted(chars):
        if not rows or char[0] - rows[-1][0][0] > label.height / 2:
            rows.append([])
        rows[-1].append(char)
    for row in rows:                    # another column may have a line just above
        cells: list[list] = []                      # [x0, x1, text]
        for _, x0, x1, char in sorted(row, key=lambda c: c[1]):
            if not cells or x0 - cells[-1][1] > label.height:
                cells.append([x0, x1, ""])
            cells[-1][1] = x1
            cells[-1][2] += char
        under = [text.strip() for x0, x1, text in cells
                 if x0 <= label.x1 and x1 >= label.x0 and text.strip()]
        if under:
            return any(_AMOUNT_RE.match(text) for text in under)
    return False


def _drawn_number(label: fitz.Rect, drawings: list[dict],
                  matrix: fitz.Matrix) -> fitz.Rect | None:
    """Box of a run of digit-sized shapes right of the label, or None.

    Shapes that overlap horizontally are one digit (the hole of a 0 is an
    outline of its own); digits close to each other are one run. Outlined
    text is filled, so shapes that are only stroked are not digits.
    `matrix` is the page's rotation matrix; `label` is already in that space.
    """
    height = label.height
    shapes, box_shapes = [], set()
    for drawing in drawings:
        # Skip the page-wide paths early: only filled shapes on this row matter.
        extent = drawing["rect"] * matrix
        if drawing.get("fill") is None or extent.y1 < label.y0 or extent.y0 > label.y1:
            continue
        # Only the outlines on this row, right of the label, are compared below.
        outlines = [(box, points) for points in _subpaths(drawing, matrix)
                    if (box := _bounds(points)).x0 >= label.x1
                    and label.y0 <= (box.y0 + box.y1) / 2 <= label.y1]
        edges = np.array([tuple(box) for box, _ in outlines]).reshape(-1, 4)
        for box, points in outlines:
            if (GLYPH_MIN_HEIGHT * height <= box.height <= GLYPH_MAX_HEIGHT * height
                    and GLYPH_MIN_WIDTH * height <= box.width <= GLYPH_MAX_WIDTH * height):
                shapes.append(box)
                # A hole is an outline of the same drawing strictly inside this one.
                inside = ((edges[:, :2] > tuple(box.tl)) & (edges[:, 2:] < tuple(box.br))).all(axis=1)
                if _is_box_shape(points, bool(inside.any()), _luminance(drawing["fill"]) >= LIGHT_FILL):
                    box_shapes.add(tuple(box))

    runs: list[list[fitz.Rect]] = []
    for box in sorted(shapes, key=lambda b: b.x0):
        last = runs[-1][-1] if runs else None
        if last is None or box.x0 - last.x1 > GLYPH_MAX_GAP * height:
            runs.append([fitz.Rect(box)])
        elif box.x0 < last.x1 - 0.3 * min(box.width, last.width):
            last |= box  # same digit
            runs[-1][-1] = last
        else:
            runs[-1].append(fitz.Rect(box))

    for run in runs:
        if len(run) >= MIN_GLYPHS and not _is_blank_boxes(run, box_shapes):
            return fitz.Rect(run[0]) | run[-1]
    return None


def find_outlined_totals(page, rows: list[dict], painted_spans: list[dict],
                         page_num: int) -> list[Flag]:
    """Flag each grand total whose digits are drawn as shapes, not written.

    Args:
        page: the PyMuPDF page.
        rows: revision_diff.visual_rows of the page's words, their boxes already
            turned by page.rotation_matrix (rows as the reader sees them).
        painted_spans: the page's visible text spans (get_texttrace).
        page_num: 0-based page index.

    Returns:
        OVERLAY_VECTOR_OUTLINED_TOTAL flags (`critical`, soft: REVIEW alone).

    Example:
        "TOTAL TTC :" followed by 8 filled shapes and no digit -> one flag
        "TOTAL TTC : 1 200,00 EUR" in a bordered cell          -> []
    """
    matrix = page.rotation_matrix
    labels = [box for row in rows if (box := _label_box(row)) is not None
              and _is_alone(box, painted_spans, matrix)]
    if not labels:
        return []  # nearly every page: the drawings are not even read

    drawings = page.get_drawings()
    flags = []
    for label in labels:
        box = _drawn_number(label, drawings, matrix)
        if box is not None:
            flags.append(Flag(
                severity="critical",
                code="OVERLAY_VECTOR_OUTLINED_TOTAL",
                message=(f"The grand total on page {page_num + 1} is drawn as shapes: "
                         "there is no text behind the digits."),
                # Back to unrotated coordinates, like the other overlay boxes.
                details={"page": page_num,
                         "bbox": tuple(box * page.derotation_matrix)},
            ))
    return flags
