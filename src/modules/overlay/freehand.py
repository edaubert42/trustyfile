"""
A pen stroke drawn by hand on the page, and flattened into it.
"""

from src.models import Flag
from src.modules.shared.hand_signature import Ink, without_signatures

# A pen stroke is a stroked, open path of many Bézier curves. Rounded
# rectangles have 4 curves and are closed; logos are filled, not stroked.
FREEHAND_MIN_CURVES = 6


# How far from its start a shape may end, in points: a drawing program writes the same
# point twice, a hand never lifts the pen exactly where it put it.
SAME_POINT = 0.05


def _is_a_shape(items: list) -> bool:
    """Whether each line of a path comes back to where it began: an icon, an outlined letter.

    Such a path is often written without the operator that closes it, so
    get_drawings() does not call it closed.

    Example:
        a circle of 6 curves, from (10, 5) back to (10, 5) -> True;  a signature -> False
    """
    start = last = None
    for kind, *points in items:
        if kind not in "cl":                    # a rectangle ("re", "qu") is closed by itself
            continue
        if last is None or abs(points[0] - last) > SAME_POINT:        # the pen went elsewhere
            if last is not None and abs(last - start) > SAME_POINT:
                return False
            start = points[0]
        last = points[-1]
    return last is None or abs(last - start) <= SAME_POINT


def _signal_freehand_stroke(page, page_num: int) -> list[Flag]:
    """A hand-drawn pen stroke flattened into the page content.

    When an online editor "flattens" an ink annotation, the stroke stops
    being an annotation and becomes page drawing — the annotation check no
    longer sees it. Measured 2026-11-12: 0 hits in the 171 non-suspicious
    local samples; 2 test invoices drawn on online. A signature in the place
    the page keeps for it is not one (hand_signature).
    """
    inks = []
    for d in page.get_drawings():
        curves = sum(item[0] == "c" for item in d.get("items", []))
        if d.get("type") == "s" and not d.get("closePath") and curves >= FREEHAND_MIN_CURVES \
                and not _is_a_shape(d["items"]):
            inks.append(Ink(d["rect"], d.get("width") or 0, d.get("color") or ()))
    strokes = [{"rect": [round(value) for value in ink.rect]} for ink in without_signatures(page, inks)]
    if not strokes:
        return []
    return [Flag(
        severity="high",
        code="OVERLAY_FREEHAND_DRAWING",
        message=f"Hand-drawn stroke on page {page_num + 1}",
        details={"page": page_num + 1, "strokes": strokes[:5],
                 "explanation": "A free pen stroke is part of the page: someone "
                                "drew on the document and flattened it."},
    )]
