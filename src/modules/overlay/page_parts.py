"""
What the signals read on a page: its painted texts and the boxes that could cover one.
"""

import statistics

import fitz

from src.modules.overlay.geometry import (
    CONTAINMENT_MIN, color_matches_bg, containment, is_localized_fill, is_opaque,
)
from src.modules.shared.span_conflict import split_lines


def page_bg_color(page) -> tuple:
    """Earliest fill covering >=90% of the page (or full-page from origin); else white."""
    pr = page.rect
    best = None
    for d in page.get_drawings():
        if d.get("type") in ("f", "fs") and d.get("fill") is not None:
            r = d["rect"]
            if r.get_area() >= 0.9 * pr.get_area():
                if best is None or d.get("seqno", 0) < best[0]:
                    best = (d.get("seqno", 0), tuple(d["fill"]))
    return best[1] if best else (1.0, 1.0, 1.0)


def _painted_spans(page) -> list[dict]:
    """Text spans that are actually painted (type 0=fill, 2=fill+stroke), line by line.

    Invisible OCR text (type 3) and clipping spans are dropped: they cover
    nothing and must not be treated as hidden content (legit OCR sandwich).
    """
    spans = []
    for s in page.get_texttrace():
        if s.get("type") in (0, 2):
            spans.append(s)
    return split_lines(spans)


def _as_box(drawing: dict) -> dict:
    """A thick line covers a text like a filled box does: this is the box it paints.

    A drawing that is filled is returned as it is. So is a line that leaves gaps in its
    box: dashes, segments apart from each other, or a path too crooked for its thickness.

    Example:
        a white line 14 points thick from (100, 50) to (160, 50)
        -> {"fill": white, "rect": (100, 43, 160, 57), ...}
    """
    rect, width = drawing["rect"], drawing.get("width") or 0
    if drawing.get("type") != "s" or min(rect.width, rect.height) > width:
        return drawing
    items = drawing["items"]
    if drawing.get("dashes") != "[] 0" or any(a[-1] != b[1] for a, b in zip(items, items[1:])):
        return drawing
    side = width / 2
    end = side if any(drawing.get("lineCap") or ()) else 0      # a butt cap stops where the line does
    grow = (-end, -side, end, side) if rect.width >= rect.height else (-side, -end, side, end)
    return {**drawing, "type": "f", "fill": drawing.get("color"), "rect": fitz.Rect(rect) + grow,
            "fill_opacity": drawing.get("stroke_opacity")}


def _candidate_fills(page, bg, median_line_h: float,
                     provenance_rects: list) -> list[dict]:
    """Opaque, value-sized, background-coloured fills NOT owned by a form/annot.

    A thick line counts as the box it paints (_as_box).
    These are the only rectangles that could plausibly be a "cover box". Each
    filter is a false-positive guard:
      - is_opaque:        a translucent tint can't hide text underneath
      - color_matches_bg: a coloured band (zebra/header) is decoration, not a patch
      - is_localized_fill: rules out full-width bands and page backgrounds
      - not in provenance: form-field / annotation backgrounds are legitimate
    """
    fills = []
    for d in map(_as_box, page.get_drawings()):
        if d.get("type") not in ("f", "fs") or d.get("fill") is None:
            continue
        rect = d["rect"]
        if not is_opaque(d.get("fill_opacity")):
            continue
        if not color_matches_bg(d["fill"], bg):
            continue
        if not is_localized_fill(rect, page.rect, median_line_h):
            continue
        if any(containment(rect, pr) >= CONTAINMENT_MIN for pr in provenance_rects):
            continue  # a form field / annotation background, not a cover box
        fills.append(d)
    return fills


def _extract_page(page, page_angle: float) -> dict:
    """Gather everything the three signals need from a single page.

    Returns a dict with painted spans, candidate cover-fills, provenance rects
    (widget + annotation boxes to exclude), the page background colour and the
    median line height (used to reject fills that aren't value-sized).
    """
    spans = _painted_spans(page)

    # median painted-span height — the yardstick for "value-sized" fills.
    heights = [abs(s["bbox"][3] - s["bbox"][1]) for s in spans if s.get("bbox")]
    median_line_h = statistics.median(heights) if heights else 12.0

    # Provenance rects: content living inside a widget (form field) or an
    # annotation is authored through a legitimate channel, not the page content
    # stream, so a fill sitting inside one must not be read as a cover box.
    provenance_rects = []
    try:
        for w in page.widgets():
            provenance_rects.append(w.rect)
    except Exception:
        pass
    try:
        for a in page.annots():
            provenance_rects.append(a.rect)
    except Exception:
        pass

    bg = page_bg_color(page)
    fills = _candidate_fills(page, bg, median_line_h, provenance_rects)

    return {
        "spans": spans,
        "fills": fills,
        "provenance_rects": provenance_rects,
        "median_line_h": median_line_h,
        "page_angle": page_angle,
        "bg": bg,
    }
