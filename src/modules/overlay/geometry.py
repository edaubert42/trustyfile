"""
Boxes on a page: how much one covers another, and which ones may hide a value.
"""

import fitz

OPAQUE_FILL_MIN_OPACITY = 0.90
BG_COLOR_MATCH_TOL = 0.06
CONTAINMENT_MIN = 0.8
LOCALIZED_FILL_MAX_AREA_FRAC = 0.10
LINE_HEIGHT_LO, LINE_HEIGHT_HI = 0.5, 2.5
MAX_FILL_ASPECT = 25.0


def iou(r1: fitz.Rect, r2: fitz.Rect) -> float:
    inter = r1 & r2
    if inter.is_empty or inter.is_infinite:
        return 0.0
    ia = inter.get_area()
    union = r1.get_area() + r2.get_area() - ia
    return ia / union if union > 0 else 0.0


def containment(inner: fitz.Rect, outer: fitz.Rect) -> float:
    inter = inner & outer
    if inter.is_empty or inner.get_area() <= 0:
        return 0.0
    return inter.get_area() / inner.get_area()


def is_opaque(fill_opacity) -> bool:
    return fill_opacity is None or fill_opacity >= OPAQUE_FILL_MIN_OPACITY


def color_matches_bg(color, bg) -> bool:
    if color is None or bg is None:
        return False
    return all(abs(c - b) <= BG_COLOR_MATCH_TOL for c, b in zip(color, bg))


def is_localized_fill(rect: fitz.Rect, page_rect: fitz.Rect, median_line_h: float) -> bool:
    w, h = abs(rect.width), abs(rect.height)
    if w <= 2 or h <= 2:
        return False  # hairline rule / underline
    if page_rect.get_area() > 0 and rect.get_area() > LOCALIZED_FILL_MAX_AREA_FRAC * page_rect.get_area():
        return False  # background, not a patch
    if median_line_h > 0 and not (LINE_HEIGHT_LO * median_line_h <= h <= LINE_HEIGHT_HI * median_line_h):
        return False  # not value-sized (drops full-height bands)
    if max(w, h) / max(min(w, h), 0.01) > MAX_FILL_ASPECT:
        return False  # extreme aspect = rule/band
    return True


def _box_on_span_row(frect: fitz.Rect, sbbox: fitz.Rect) -> bool:
    """True if fill `frect` sits on span `sbbox`'s text row and within its width.

    Row containment (vertical overlap + horizontal containment) rather than area
    containment: a cover box drawn from a search-rect is often a little taller
    than the text-span bbox, so strict area-containment would miss a box that
    plainly covers part of the line. FP-safe: the box must still lie inside the
    span's horizontal extent (>= CONTAINMENT_MIN of the box width) on the same
    row — i.e. it genuinely covers that span's text, not a neighbour's."""
    y_overlap = min(frect.y1, sbbox.y1) - max(frect.y0, sbbox.y0)
    if y_overlap <= 0.3 * min(frect.height, sbbox.height):
        return False                       # not the same row
    x_inside = min(frect.x1, sbbox.x1) - max(frect.x0, sbbox.x0)
    return frect.width > 0 and x_inside / frect.width >= CONTAINMENT_MIN
