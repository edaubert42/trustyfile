"""
Signal 2: two texts at the same place, without a box between them. And the same line drawn twice.
"""

import re

import fitz

from src.models import Flag
from src.modules.overlay.geometry import iou
from src.modules.shared.span_conflict import (
    pair_is_conflict as _pair_is_conflict, boxes_disjoint, is_placeholder, span_text,
)

CONFLICT_IOU_MIN = 0.6
# Share of the shorter span's glyphs that must sit on a glyph of the other span.
# A retype stacks new characters on the old ones; a label/value grid written as
# two text runs only looks stacked at span level (FACA invoices: 0% of glyphs
# overlap, every corpus hit was this shape). Low on purpose, so a retype
# placed slightly off still counts.
CONFLICT_GLYPH_OVERLAP_MIN = 0.25


def _signal_conflicting_text(spans: list[dict], page_angle: float,
                             consumed_spans: set) -> list[dict]:
    """Signal 2 — two conflicting values stacked at the same spot (no cover box).

    Two painted spans overlap heavily (iou >= CONFLICT_IOU_MIN) yet hold
    different values of the same kind: a leftover original still peeking through
    a retype. Spans consumed by Signal 3 are excluded. Identical text (faux-bold)
    is not a conflict (handled inside _pair_is_conflict). PLACEHOLDER GUARD:
    symmetric with Signals 1/3 — if the lower-seqno ("under"/original) span of
    the pair is a placeholder, this is benign template scaffolding (a real
    value painted over a placeholder), not a genuine conflict, so skip it. In
    real fraud the lower-seqno span is the original REAL value, never a
    placeholder, so genuine conflicts still fire.
    """
    hits = []
    live = [s for s in spans if id(s) not in consumed_spans]
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            a, b = live[i], live[j]
            # Almost every pair of spans on a page is far apart: skip those
            # on four float comparisons before paying for two fitz.Rect.
            if boxes_disjoint(a["bbox"], b["bbox"]):
                continue
            if iou(fitz.Rect(a["bbox"]), fitz.Rect(b["bbox"])) < CONFLICT_IOU_MIN:
                continue
            if _is_layered_icon(a, b):
                continue
            if _glyph_overlap(a, b) < CONFLICT_GLYPH_OVERLAP_MIN:
                continue                   # boxes overlap, letters do not
            if not _glyphs_differ(a, b):
                continue                   # same letters drawn twice: a redraw
            if _pair_is_conflict(a, b, page_angle):
                under = a if a.get("seqno", 0) <= b.get("seqno", 0) else b
                if is_placeholder(span_text(under)):
                    continue
                hits.append({"a": a, "b": b})
    return hits


# The blanks of a line to fill in: "Fait à ________, le ____/____/20____"
# Two characters make a blank only in a date ("__/__/20__"), three anywhere.
_BLANKS_RE = re.compile(r"[_.…]{2,}(?: ?/ ?(?:20)?[_.…]{2,})+|[_.…]{3,}")


def _glyph_boxes(span: dict) -> list:
    """The non-empty box of every visible character of a span.

    Spaces are dropped, and so are the blanks of a form ("____", "__/__/20__"):
    what is written on them replaces nothing. The words and numbers of the line stay.
    """
    chars = list(span.get("chars", ()))
    blanks = {i for run in _BLANKS_RE.finditer(span_text(span)) for i in range(*run.span())}
    boxes = []
    for i, char in enumerate(chars):
        x0, y0, x1, y1 = char[3]
        if char[0] != 32 and i not in blanks and x1 > x0 and y1 > y0:
            boxes.append(fitz.Rect(x0, y0, x1, y1))
    return boxes


def _glyph_overlap(a: dict, b: dict) -> float:
    """Share of the shorter span's glyphs lying on a glyph of the other span.

    A glyph counts when at least 30% of its area is covered by one glyph of
    the other span. Spans without character data return 1.0, so the signal
    keeps its old behaviour on them.

    Examples:
        "1 250,00" retyped over "1 850,00" at the same spot -> about 1.0
        labels "Série : Type Mine :" and values "SUZ AB123CD" written as two
        text runs whose boxes cover the same grid      -> 0.0
    """
    if any(_BLANKS_RE.fullmatch(span_text(span).strip()) for span in (a, b)):
        return 0.0                         # nothing but a blank under the text
    glyphs_a, glyphs_b = _glyph_boxes(a), _glyph_boxes(b)
    small, big = sorted((glyphs_a, glyphs_b), key=len)
    if not small:
        return 1.0
    covered = 0
    for glyph in small:
        for other in big:
            if glyph.intersects(other) and (glyph & other).get_area() >= 0.3 * glyph.get_area():
                covered += 1
                break
    return covered / len(small)


def _glyphs_differ(a: dict, b: dict) -> bool:
    """Does a glyph of one span lie on a DIFFERENT character of the other?

    A row painted twice (once "2 961.90" alone, once the whole totals row)
    gives two spans with different text whose overlapping glyphs are the very
    same characters: a redraw, not a retype. A retype ("1 250,00" over
    "1 850,00") puts a "2" on an "8". Spans without character data return
    True, so the signal keeps its old behaviour on them.
    """
    glyphs_a = [(c[0], fitz.Rect(c[3])) for c in a.get("chars", ()) if c[0] != 32]
    glyphs_b = [(c[0], fitz.Rect(c[3])) for c in b.get("chars", ()) if c[0] != 32]
    if not glyphs_a or not glyphs_b:
        return True
    for char_a, box_a in glyphs_a:
        for char_b, box_b in glyphs_b:
            if char_a != char_b and box_a.intersects(box_b) \
                    and (box_a & box_b).get_area() >= 0.3 * min(box_a.get_area(), box_b.get_area()):
                return True
    return False


def _is_layered_icon(a: dict, b: dict) -> bool:
    """True when two stacked spans are single non-digit glyphs: a layered icon.

    Icon fonts draw a multi-colour pictogram by stacking glyphs at the same
    spot, one per colour. Real case: a genuine EDF invoice's logo is "b" then
    "a" in the PictosSIMM font, 80 pt, same position — which Signal 2 read as
    two conflicting values and flagged critical.

    Digits are NOT excused: a single digit retyped over another is exactly
    the edit this signal exists for, and icon fonts map pictograms to letters
    and symbols, not to the digits of an amount.

    Examples:
        "b" over "a"   -> True   (icon layers)
        "4" over "1"   -> False  (a retyped digit)
        "AB" over "CD" -> False  (real text)
    """
    ta, tb = span_text(a).strip(), span_text(b).strip()
    return (len(ta) == 1 and len(tb) == 1
            and not ta.isdigit() and not tb.isdigit())


# Shortest line worth comparing: shorter strings ("Total", "EUR") repeat
# honestly all over an invoice.
SHADOW_MIN_CHARS = 8
# Below this offset, a second drawing of the same text is the classic
# "fake bold" trick (text drawn twice, a fraction of a point apart).
SHADOW_MIN_OFFSET_PT = 1.0


def _signal_shadow_duplicate_text(page, page_num: int) -> list[Flag]:
    """The same line of text drawn twice, overlapping, a few points apart.

    Seen on a test invoice edited online: the date/amount block was pasted a
    second time 10 pt lower-right, on top of the original. Generators repeat
    a line in other places (headers, footers) but never on top of itself.
    Measured 2026-11-12: 0 hits in the 171 non-suspicious local samples.

    Example:
        "Total TTC ... 120,00 EUR" at (72, 218) and again at (82, 228)
        -> one OVERLAY_DUPLICATED_TEXT flag
    """
    seen: dict[str, list[fitz.Rect]] = {}
    hits = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if len(text) < SHADOW_MIN_CHARS:
                    continue
                rect = fitz.Rect(span["bbox"])
                for other in seen.get(text, []):
                    dx, dy = abs(rect.x0 - other.x0), abs(rect.y0 - other.y0)
                    offset = max(dx, dy)
                    # Same column, one line height lower: the next row of a
                    # table repeating its label (EDF: "Electricité Période
                    # unique" for two periods, 8.2 pt apart in a 7 pt font).
                    # Line boxes are taller than the line pitch, so they touch.
                    if dx <= SHADOW_MIN_OFFSET_PT and dy >= 0.9 * span.get("size", 0):
                        continue
                    # The same label, after a text of another width: it starts a
                    # little further right, a full font size lower, so the letters
                    # do not touch. A date or an amount shifted that way stays a paste.
                    size = span.get("size", 0)
                    if (line.get("dir") == (1.0, 0.0) and dx < size / 2 and dy >= size
                            and not any(c.isdigit() for c in text)):
                        continue
                    if rect.intersects(other) and offset > SHADOW_MIN_OFFSET_PT:
                        hits.append({"text": text[:60], "offset_pt": round(offset, 1)})
                seen.setdefault(text, []).append(rect)
    if not hits:
        return []
    return [Flag(
        severity="high",
        code="OVERLAY_DUPLICATED_TEXT",
        message=(f"Text drawn twice on top of itself on page {page_num + 1}: "
                 f"'{hits[0]['text']}'"),
        details={"page": page_num + 1, "lines": hits[:5], "total": len(hits),
                 "explanation": "The same line appears a second time, shifted by a "
                                "few points over the original: pasted content."},
    )]
