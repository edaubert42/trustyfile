"""
Was the file saved by an editing tool? The only thing that turns a geometry finding into a proof.
"""

import logging

import fitz

from src.modules.shared.pdf_objects import find_eof_positions
from src.modules.shared.span_conflict import is_interactive_editor

logger = logging.getLogger(__name__)


# Geometry alone (Signals 1-3) is a heuristic: it can look identical to honest
# template scaffolding once the placeholder guard is defeated by coincidence.
# Escalating a SOFT finding to a HARD one (which the evidence ledger clamps to
# score <=15) requires actual corroborating evidence that the file passed
# through a hand-editing tool — not just "the file has more than one revision",
# because legitimate multi-session tools (report engines resaving the same PDF
# to correct a value) ALSO produce incremental updates. So:
#   C2 (HARD corroborator) = an interactive-editor Producer/Creator substring
#   C1 (context only)      = more than one %%EOF (incremental update exists)
# Only C2 may drive escalation. See docs/superpowers/specs/2026-07-04-phase2-
# overlay-detector-design.md and the Task-1 design review for the rationale.
def _corroboration(pdf_data, raw_bytes: bytes | None) -> dict:
    """Gather HARD-escalation context: editor provenance and revision count.

    `producer_is_editor` (C2) is the ONLY signal allowed to escalate a SOFT
    overlay finding to a `_CONFIRMED` HARD code — see the module-level comment
    above. `has_incremental_updates` is returned for context/messaging only;
    callers must NOT OR it into the escalation decision.

    Never raises: malformed metadata or unreadable bytes yield False, not an
    exception (CLAUDE.md "never crash on malformed PDFs").
    """
    producer_is_editor = False
    try:
        doc = fitz.open(pdf_data.file_path)
        try:
            meta = doc.metadata or {}
            haystack = f"{meta.get('producer') or ''} {meta.get('creator') or ''}".casefold()
            producer_is_editor = is_interactive_editor(haystack)
        finally:
            doc.close()
    except Exception as exc:
        logger.warning("overlay: corroboration metadata read failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)

    has_incremental_updates = False
    try:
        if raw_bytes is not None:
            has_incremental_updates = len(find_eof_positions(raw_bytes)) > 1
    except Exception as exc:
        logger.warning("overlay: corroboration EOF scan failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)

    return {
        "producer_is_editor": producer_is_editor,
        "has_incremental_updates": has_incremental_updates,
    }
