"""
Overlay / edit-trace detector (Module: overlay) — Phase 2.

Detects the "opaque box over a value + retype" tampering attack purely from PDF
structure (no rendering, no network). See docs/superpowers/specs/2026-07-04-
phase2-overlay-detector-design.md. Geometry alone is SOFT (heuristic); it
escalates to HARD only with a tampering-provenance corroborator.

One file per kind of signal; this one runs them on each page.
"""
import logging

import fitz

from src.models import Flag, ModuleResult
from src.modules.overlay.annotation_values import check_annotation_values
from src.modules.overlay.corroboration import _corroboration
from src.modules.overlay.covered_text import (
    _cover_and_retype_flag, _signal_cover_and_retype, _signal_opaque_fill_over_text,
)
from src.modules.overlay.freehand import _signal_freehand_stroke
from src.modules.overlay.image_cover import _image_over_text_flag, _signal_image_over_text
from src.modules.overlay.outlined_total import find_outlined_totals
from src.modules.overlay.page_parts import _extract_page
from src.modules.overlay.picture_value import name_shown_values
from src.modules.overlay.revision_diff import _signal_revision_value_changed
from src.modules.overlay.stacked_text import _signal_conflicting_text, _signal_shadow_duplicate_text
from src.modules.shared.page_rows import visual_rows
from src.modules.shared.span_conflict import page_angle as _page_angle, span_text

logger = logging.getLogger(__name__)

# Same weights as every other module (CLAUDE.md scoring table): each flag
# subtracts its severity's points from a starting score of 100.
SEVERITY_POINTS = {"low": 5, "medium": 15, "high": 30, "critical": 50}


def _analyze_page(page, page_angle: float, page_num: int, corroboration: dict) -> list[Flag]:
    """Run the three signals on one page and turn the hits into flags."""
    extracted = _extract_page(page, page_angle)
    spans, fills = extracted["spans"], extracted["fills"]

    flags: list[Flag] = []

    # Signal 3 first: it consumes the fills/spans it explains so Signals 1 and 2
    # don't re-report the same cover-and-retype event under a weaker code.
    hits3, consumed_spans, consumed_fills = _signal_cover_and_retype(fills, spans, page_angle)
    # C2 ONLY. Do NOT `or` in corroboration["has_incremental_updates"] here —
    # that reintroduces the legit-multisession false positive the Task-1
    # design review caught (see the comment above `_corroboration`, in corroboration.py).
    confirmed = corroboration["producer_is_editor"]
    for hit in hits3:
        flags.append(_cover_and_retype_flag(hit, page_num, confirmed))

    for hit in _signal_opaque_fill_over_text(fills, spans,
                                             consumed_spans, consumed_fills):
        t = span_text(hit["hidden"]).strip()
        flags.append(Flag(
            # critical (not high): a lone geometry signal must reach the design's
            # REVIEW floor ("geometry alone -> REVIEW", phase2 design §4/§8). At
            # high (weight 1.5) with the -4.0 prior a lone occurrence scored
            # ~92/GENUINE; at critical (3.0) it lands ~73/REVIEW, consistent with
            # Signal 3. Still SOFT — only editor-Producer provenance escalates to
            # HARD. Fires 0x on the legit corpus, so it never demotes a legit doc.
            severity="critical", code="OVERLAY_OPAQUE_FILL_OVER_TEXT",
            message=(f"An opaque box on page {page_num + 1} covers still-present "
                     f"text (\"{t}\"), which remains recoverable underneath."),
            details={"page": page_num, "hidden": t, "bbox": tuple(hit["fill"]["rect"])},
        ))

    for hit in _signal_conflicting_text(spans, page_angle, consumed_spans):
        ta, tb = span_text(hit["a"]).strip(), span_text(hit["b"]).strip()
        union = fitz.Rect(hit["a"]["bbox"]) | fitz.Rect(hit["b"]["bbox"])
        flags.append(Flag(
            # critical (not high): same REVIEW-floor rationale as
            # OVERLAY_OPAQUE_FILL_OVER_TEXT above — two conflicting values at one
            # position is a smoking gun that must not read GENUINE. SOFT; provenance
            # still required for HARD. Fires 0x on the legit corpus.
            severity="critical", code="OVERLAY_CONFLICTING_TEXT",
            message=(f"Two conflicting values overlap at the same position on "
                     f"page {page_num + 1}: \"{ta}\" and \"{tb}\"."),
            details={"page": page_num, "values": [ta, tb], "bbox": tuple(union),
                     "drawn": [hit["a"].get("seqno", 0), hit["b"].get("seqno", 0)]},
        ))

    # Signal 5 (Task 6): raster version of the cover-and-retype attack. Its own
    # try/except so a get_image_info() hiccup on this page can't sink the
    # geometry signals above, which already ran successfully.
    try:
        for hit in _signal_image_over_text(page, spans):
            flags.append(_image_over_text_flag(hit, page_num))
    except Exception as exc:
        logger.warning("overlay: image-over-text signal failed on page %d: %s",
                       page_num, exc)

    try:
        # Rows as displayed: on a /Rotate page the raw ones run vertically.
        words = [(*(fitz.Rect(w[:4]) * page.rotation_matrix), *w[4:])
                 for w in page.get_text("words")]
        flags.extend(find_outlined_totals(page, visual_rows(words), spans, page_num))
    except Exception as exc:
        logger.warning("overlay: outlined-total signal failed on page %d: %s", page_num, exc)

    for signal in (_signal_shadow_duplicate_text, _signal_freehand_stroke):
        try:
            flags.extend(signal(page, page_num))
        except Exception as exc:
            logger.warning("overlay: %s failed on page %d: %s",
                           signal.__name__, page_num, exc)

    return flags


def analyze_overlay(pdf_data) -> ModuleResult:
    """Detect opaque-box cover-and-retype tampering from PDF structure alone.

    Geometry (Signals 1-3) is heuristic and stays SOFT on its own; it escalates
    to a HARD `_CONFIRMED` code only when corroborated by an interactive-editor
    Producer/Creator (C2 — see `_corroboration`). Never raises: a malformed /
    encrypted / textless PDF yields a partial ModuleResult with reduced
    confidence instead of an exception (CLAUDE.md).
    """
    flags: list[Flag] = []
    confidence = 1.0

    if not getattr(pdf_data, "extraction_ok", True):
        # Extraction already failed upstream; nothing to analyse. The analyzer
        # short-circuits this path in production, but a direct caller must still
        # get a well-formed, low-confidence result (never a crash).
        return ModuleResult(module="overlay", flags=[], score=100, confidence=0.5)

    # Read the raw bytes ONCE, guarded: used by _corroboration for the
    # incremental-update count (context only, not an escalation driver) AND by
    # Signal 4's revision rollback (the actual byte prefixes it reopens).
    raw_bytes = None
    try:
        with open(pdf_data.file_path, "rb") as fh:
            raw_bytes = fh.read()
    except Exception as exc:
        logger.warning("overlay: raw byte read failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)

    corroboration = _corroboration(pdf_data, raw_bytes)

    doc = None
    try:
        doc = fitz.open(pdf_data.file_path)
        for page_num in range(doc.page_count):
            try:
                page = doc[page_num]
                flags.extend(_analyze_page(page, _page_angle(page), page_num, corroboration))
                flags.extend(check_annotation_values(page))    # last: hides the annotations
            except Exception as exc:  # one bad page must not sink the whole module
                logger.warning("overlay: page %d analysis failed: %s", page_num, exc)
                confidence = min(confidence, 0.5)
        flags = name_shown_values(doc, flags)
    except Exception as exc:  # malformed / encrypted / unreadable — fail soft
        logger.warning("overlay: analysis failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        confidence = 0.5
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    # Signal 4 (Task 5): bonus path for the "deleted, not covered" tamper
    # variant. Belt-and-suspenders try/except even though the function itself
    # never raises — a rollback/diff failure must yield no revision flag, not
    # an exception.
    try:
        flags.extend(_signal_revision_value_changed(pdf_data, raw_bytes))
    except Exception as exc:
        logger.warning("overlay: revision-diff signal failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)

    score = 100
    for f in flags:
        score -= SEVERITY_POINTS.get(f.severity, 0)
    score = max(0, score)

    return ModuleResult(module="overlay", flags=flags, score=score, confidence=confidence)
