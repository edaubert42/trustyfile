"""
Signal 5: a picture pasted over a text that is still in the file.
"""

import logging
import struct

import fitz

from src.models import Flag
from src.modules.overlay.geometry import (
    CONTAINMENT_MIN, LOCALIZED_FILL_MAX_AREA_FRAC, _box_on_span_row, containment,
)
from src.modules.overlay.revision_diff.row_values import _is_value_bearing
from src.modules.shared.span_conflict import (
    amount_token, boxes_disjoint, is_placeholder, money_value, span_text,
)

logger = logging.getLogger(__name__)

FULL_WIDTH_BAND_FRAC = 0.85  # image width >= this * page width => header/logo band, not a patch


# Signals 1-3 only ever look at VECTOR fills from page.get_drawings() — but the
# design notes flag that the MOST COMMON real-world form of "cover a value and
# retype" is cheaper than drawing a rectangle: paste a small raster image (a
# screenshot crop, a solid-colour PNG) over the value instead. That never shows
# up in get_drawings(); it shows up in page.get_image_info(). The detection
# shape is otherwise identical to Signal 1 (opaque-fill-over-text): find a
# LOCALIZED image placement that CONTAINS a still-painted text span underneath.
#
# This signal is ALWAYS SOFT, even with editor-Producer corroboration (unlike
# Signals 1/3/4's HARD escalation path): get_image_info() has no seqno field
# comparable to get_texttrace()'s, so paint order relative to the text below it
# is not provable the way it is for vector fills — we only know the image and
# the text occupy the same rectangle, not which one a viewer would render on
# top. Treating that as HARD would be a fraud accusation the geometry can't
# back up, so it stays a heuristic finding (REVIEW), never a HARD veto.
#
# Paint order IS used in one direction, as a false-positive guard: when
# page.get_bboxlog() shows the text painted AFTER the image, the image is a
# background and the text is visible (_text_painted_over_image). It is not
# used to escalate: the bbox log matches text by position, which is good
# enough to excuse a label but not to accuse anyone.
def _localized_image_placements(page) -> list[dict]:
    """Image placements small enough to plausibly be a value-covering patch.

    Two exclusions, both false-positive guards:
      - area < LOCALIZED_FILL_MAX_AREA_FRAC * page area: rules out full-page
        scans and the OCR-sandwich pattern (the image IS the page background,
        not a patch placed over something).
      - width < FULL_WIDTH_BAND_FRAC * page width: rules out a full-width
        header/logo band, which spans the page horizontally like a banner
        rather than sitting over a single value.
    """
    placements = []
    page_rect = page.rect
    if page_rect.get_area() <= 0:
        return placements
    infos = page.get_image_info(xrefs=True)
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = fitz.Rect(bbox)
        if rect.is_empty or rect.is_infinite:
            continue
        if rect.get_area() >= LOCALIZED_FILL_MAX_AREA_FRAC * page_rect.get_area():
            continue  # full-page scan / OCR-sandwich background, not a patch
        if page_rect.width > 0 and rect.width >= FULL_WIDTH_BAND_FRAC * page_rect.width:
            continue  # full-width header/logo band
        placements.append(info)
    return placements


def _amount_char_xrange(span: dict) -> tuple[float, float] | None:
    """Horizontal [x0, x1] of the FIRST monetary amount inside a span's text.

    Reconstructs the span string exactly as span_text() does (same per-char
    decode + skip), keeping each character's x-extent from its get_texttrace
    bbox (char = (unicode, glyph, origin, bbox)), then returns the x-span of the
    amount_token() substring. None if the span carries no amount or the chars
    lack usable bboxes. Lets the embedded image path require the patch to cover
    the NUMBER itself, not merely the line the number sits on.
    """
    tok = amount_token(span_text(span))
    if tok is None:
        return None
    decoded = []                           # (char, x0, x1) aligned to span_text()
    for c in span.get("chars", []):
        try:
            ch = chr(c[0])
        except (TypeError, ValueError):
            continue                        # matches span_text()'s skip -> indices stay aligned
        bbox = c[3] if len(c) >= 4 else None
        decoded.append((ch, bbox[0], bbox[2]) if bbox else (ch, None, None))
    s = "".join(d[0] for d in decoded)
    start = s.find(tok)
    if start < 0:
        return None
    sub = decoded[start:start + len(tok)]
    xs0 = [d[1] for d in sub if d[1] is not None]
    xs1 = [d[2] for d in sub if d[2] is not None]
    if not xs0 or not xs1:
        return None
    return (min(xs0), max(xs1))


def _image_covers_amount(irect: fitz.Rect, xrange: tuple[float, float]) -> bool:
    """True if image `irect` horizontally covers >= CONTAINMENT_MIN of the
    amount's own x-range — i.e. the patch actually hides the number, rather than
    landing on a label or a neighbouring word of the same line."""
    ax0, ax1 = xrange
    aw = ax1 - ax0
    if aw <= 0:
        return False
    overlap = min(irect.x1, ax1) - max(irect.x0, ax0)
    return overlap / aw >= CONTAINMENT_MIN


def _find_embedded_image_cover(irect: fitz.Rect, spans: list[dict]):
    """Embedded path for Signal 5: the image covers only the AMOUNT PORTION of a
    wider span (label + amount + currency as one text object), so whole-span
    containment missed it. Return the covered span, or None.

    FP guards, in order — each mirrors the Signal-3 embedded path:
      - amount_token present            (the span carries a monetary amount)
      - money_value(tok) is not None   (reject dates / phones / ids)
      - not is_placeholder(tok)         ("0,00" -> benign template scaffolding)
      - _box_on_span_row                (image sits on the span's row, within it)
      - _image_covers_amount            (image covers the NUMBER's x-range) <- the
                                         discriminator vs a logo elsewhere on the line
    """
    for t in spans:
        tok = amount_token(span_text(t))
        if tok is None:
            continue
        if money_value(tok) is None:
            continue                        # a non-amount (date/phone/id) is never a hidden value
        if is_placeholder(tok):
            continue                        # covered a placeholder -> benign scaffolding
        if not _box_on_span_row(irect, fitz.Rect(t["bbox"])):
            continue
        xrange = _amount_char_xrange(t)
        if xrange is None:
            continue
        if _image_covers_amount(irect, xrange):
            return t
    return None


# Two rectangles are "the same placement" in the bbox log when every edge
# agrees within this many points (get_image_info and get_bboxlog compute the
# same transform, so in practice they agree exactly; 1 pt absorbs rounding).
_SAME_RECT_TOL = 1.0


def _paint_log(page) -> list | None:
    """The page's drawing operations IN PAINT ORDER, or None if unavailable.

    `page.get_bboxlog()` returns one (kind, rect) entry per operation, in the
    order the content stream paints them: "fill-image", "fill-text",
    "fill-path", "ignore-text" (invisible text), ... That order is what tells
    a cover from a background: whatever is painted LATER is on top.
    """
    try:
        return page.get_bboxlog()
    except Exception as exc:
        logger.warning("overlay: get_bboxlog failed: %s", exc)
        return None


_TEXT_PAINT_KINDS = ("fill-text", "stroke-text")
_FLOAT32 = struct.Struct("f")


def _as_float32(value: float) -> float:
    """Round a Python float the way MuPDF stores it (C `float`, 32 bits).

    MuPDF compares coordinates as 32-bit floats. A centre computed in Python
    (64 bits) can sit a hair inside a box that the 32-bit value sits exactly
    on the edge of — and the edge is outside. Rounding first keeps this
    module's answer identical to fitz.Rect.contains(), which it replaces.

    Example:
        _as_float32(9.9999999999) -> 10.0
    """
    try:
        return _FLOAT32.unpack(_FLOAT32.pack(value))[0]
    except OverflowError:               # beyond float32 range: C gives +/-inf
        return float("inf") if value > 0 else float("-inf")


def _last_image_op(log: list, irect) -> int | None:
    """Index of the LAST paint operation that draws the image at `irect`.

    The same image can be painted several times; only the last one decides
    what ends up on top. None when the log holds no such operation.
    """
    last = None
    for index, (kind, r) in enumerate(log):
        if kind == "fill-image" and all(abs(a - b) <= _SAME_RECT_TOL for a, b in zip(r, irect)):
            last = index
    return last


def _first_text_op(log: list, span: dict) -> int | None:
    """Index of the FIRST text operation whose box contains the span's centre.

    Depends on the span only, not on any image, so the caller computes it once
    per span and reuses it for every image on the page.

    "Contains" follows MuPDF: left/top edges are inside, right/bottom edges
    are outside (x0 <= x < x1), compared as 32-bit floats.
    """
    x0, y0, x1, y1 = span["bbox"]
    cx = _as_float32((x0 + x1) / 2)
    cy = _as_float32((y0 + y1) / 2)
    for index, (kind, r) in enumerate(log):
        if (kind in _TEXT_PAINT_KINDS
                and _as_float32(r[0]) <= cx < _as_float32(r[2])
                and _as_float32(r[1]) <= cy < _as_float32(r[3])):
            return index                # the log is in paint order: first hit is the minimum
    return None


def _text_painted_over_image(log: list | None, irect: fitz.Rect, span: dict) -> bool:
    """True if `span` is painted AFTER every drawing of the image at `irect`.

    Then the image is a background (a shaded box, a frame) and the text sits
    on top of it, fully visible — not hidden under a patch. Real case: a
    genuine Avis d'impôt 2023 draws each information box as an opaque image
    (op 27) and then writes "Numéro fiscal" inside it (op 28); Signal 5 used
    to report the label as "covered".

    Returns False whenever the order cannot be established (no log, image or
    text not found in it): the caller then keeps the cautious behaviour.

    Example:
        log = [("fill-image", box), ("fill-text", label)]  -> True  (background)
        log = [("fill-text", label), ("fill-image", box)]  -> False (covered)
    """
    if not log:
        return False
    last_image = _last_image_op(log, irect)
    first_text = _first_text_op(log, span)
    if last_image is None or first_text is None:
        return False
    return first_text > last_image


def _signal_image_over_text(page, spans: list[dict]) -> list[dict]:
    """Signal 5 — a localized IMAGE placement covers still-present live text.

    For each localized image placement I, look for a painted span T (type 0/2,
    so invisible OCR text is never mistaken for hidden content) with
    containment(T.bbox, I.bbox) >= CONTAINMENT_MIN — the image sits directly
    over text that PyMuPDF can still extract. PLACEHOLDER GUARD: symmetric with
    Signals 1/3 — a covered placeholder ("0,00", "XXX") is benign template
    scaffolding, not hidden content, so it is skipped.

    EMBEDDED FALLBACK: when no whole span sits inside the image, the amount may
    be embedded in a WIDER span and the patch covers only the number
    ("Gesamtbetrag: 571,04 €"); _find_embedded_image_cover matches on the
    amount's own x-range. All five image-patch misses on the real-invoice corpus
    were this shape.
    """
    hits = []
    log = None
    for info in _localized_image_placements(page):
        irect = fitz.Rect(info["bbox"])
        ibox = tuple(irect)                       # plain tuple for the cheap pre-reject
        if log is None:
            log = _paint_log(page) or []          # computed once, only if needed
            # Where each span first appears in the paint log. It does not
            # depend on the image, so it is worked out once per page instead
            # of once per (image, span) pair — that product was the slowest
            # loop of the whole analysis (45 s on a 3-page invoice).
            first_text = {id(t): _first_text_op(log, t) for t in spans} if log else {}
        # Text painted ON TOP of the image is visible, not covered: drop it
        # before looking for a hidden span (same rule as
        # _text_painted_over_image, with both halves precomputed).
        last_image = _last_image_op(log, irect) if log else None
        if log and last_image is None and not info.get("xref"):
            # get_image_info also reports a SHADING (a gradient, operator
            # "sh") as an image with no xref, but the paint log records it as
            # "fill-shade", never "fill-image". A gradient is a background,
            # not a pasted patch: Costumes FA5237's grey header gradient,
            # painted before every line of text, was read as covering the
            # company name. A real inline image (also xref 0) is "fill-image".
            continue
        if last_image is None:
            under = list(spans)                   # order unknown: stay cautious
        else:
            under = [t for t in spans
                     if first_text[id(t)] is None or first_text[id(t)] <= last_image]
        covered = None
        for t in under:
            if boxes_disjoint(t["bbox"], ibox):
                continue                   # nowhere near the image: containment is 0
            if containment(fitz.Rect(t["bbox"]), irect) < CONTAINMENT_MIN:
                continue
            if is_placeholder(span_text(t)):
                continue                   # covered placeholder = benign template scaffolding
            covered = t
            break                          # one report per image is enough
        if covered is None:
            covered = _find_embedded_image_cover(irect, under)
        if covered is not None:
            hits.append({"image": info, "covered": covered})
    return hits


def _image_over_text_flag(hit: dict, page_num: int) -> Flag:
    """Build the Signal-5 flag. NEVER HARD — see the module comment above
    `_localized_image_placements` for why image paint order can't back a HARD code.

    `OVERLAY_IMAGE_OVER_VALUE` (critical) when the covered text is value-bearing
    (money/date/IBAN/SIRET/SIREN/VAT/bare number, via the same `_is_value_bearing`
    helper Signal 4 uses); otherwise the lower-severity `OVERLAY_IMAGE_OVER_TEXT`.
    """
    text = span_text(hit["covered"]).strip()
    details = {"page": page_num, "covered": text, "bbox": tuple(hit["image"]["bbox"])}
    if _is_value_bearing(text):
        return Flag(
            severity="critical",
            code="OVERLAY_IMAGE_OVER_VALUE",
            message=(f"An image on page {page_num + 1} is placed over a "
                     f"still-present value (\"{text}\"), which remains "
                     "recoverable underneath it."),
            details=details,
        )
    # HIGH — deliberately BELOW the value-bearing branch. This was briefly
    # bumped to critical (2026-07) to close a band-level miss, then reverted
    # after adversarial review: the "0 legit corpus FPs" justification only
    # held because the corpus has no stamped/signed documents — a legit
    # "PAID"/seal/signature IMAGE over live text is common and fires this
    # exact branch. FP-first: a lone hit stays GENUINE (92) with the flag
    # visible in the report; covering an actual VALUE stays critical above.
    return Flag(
        severity="high",
        code="OVERLAY_IMAGE_OVER_TEXT",
        message=(f"An image on page {page_num + 1} is placed over "
                 f"still-present text (\"{text}\"), which remains recoverable "
                 "underneath it."),
        details=details,
    )
