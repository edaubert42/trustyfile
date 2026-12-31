"""
What weighs less, or nothing, in the ledger: by code, and by type of document.
"""

from dataclasses import replace

from src.models import Flag

# Per-(document_type, flag_code) soft-weight multipliers. Only FP-prone,
# genre-specific codes appear here. Hard evidence and universally-suspicious
# codes are NEVER in this table and always pass at full weight — so an attacker
# cannot disable tamper detection by steering the (text-based) classifier.
DOC_TYPE_CODE_MULTIPLIERS: dict[str, dict[str, float]] = {
    "scientific": {"FONTS_HIGH_DIVERSITY": 0.15, "FONTS_EXCESSIVE_DIVERSITY": 0.15,
                   "STRUCT_INCREMENTAL_UPDATES": 0.3, "IMAGES_SCREENSHOT_DETECTED": 0.4},
    "technical": {"STRUCT_JAVASCRIPT_DETECTED": 1.0,  # explicit: NOT suppressed even here
                  "STRUCT_ACROFORM_DETECTED": 0.3, "FONTS_HIGH_DIVERSITY": 0.4},
    "legal_notice": {"FONTS_HIGH_DIVERSITY": 0.4, "STRUCT_INCREMENTAL_UPDATES": 0.4},
    # No type the uploader can choose (document_type.DECLARABLE_TYPES): a lighter weight
    # there would be a reason to declare the wrong one.
}

# Flags that are shown to the reader but carry NO weight in the ledger, because
# they do not claim anything about the document's integrity. Two kinds:
#
#   Pipeline status — says our analysis fell short, not that the file is more
#   tampered. The real consequence is handled by a band override
#   (coverage_blind / hard_detector_blinded), never by a token tamper nudge.
#
#   Document descriptions — ordinary properties of ordinary files. Charging
#   tamper nats for them is a standing tax on every clean document. Each was
#   measured across the local corpus before being added here; see the per-code
#   notes. A code belongs here only if it does NOT discriminate good from bad.
# All of these still SHOW in the per-module breakdown — they are informative to a
# reader. They simply stop charging tamper nats.
#
# Excluding the three description codes changed nothing measurable on the 88-doc
# labeled corpus (false positives, false negatives and ground-truth band agreement
# all identical; mean legitimate score 95.5 -> 95.8). The reason to do it is the
# gate interaction the corpus cannot show, because it holds no signed samples:
# every low flag adds 0.2 nats to net_tamper, and net_tamper gates BOTH the
# soft-genuine strip (1.5) and the hard-positive grant (0.7). Measured: a document
# with a genuinely verified ANTS 2D-Doc signature scores 100, but add four low
# description-flags and it drops to 96 — the cryptographic proof is switched off
# because the file has no Producer field, uses Arial and carries no images. None of
# those facts say anything about integrity.
NON_EVIDENCE_CODES: frozenset[str] = frozenset({
    # Pipeline status
    "COVERAGE_NO_TEXT_LAYER",  # scoring role is the coverage_blind band override
    "MODULE_ERROR",            # a module crashed; see hard_detector_blinded
    # A registry lookup that did not happen (API down, rate-limited, timeout)
    # says nothing about the document. Scored, these made the trust score of a
    # genuine invoice depend on api.gouv.fr's uptime. Still shown to the reader.
    "EXTERNAL_SIRET_VERIFICATION_FAILED",
    "EXTERNAL_SIREN_VERIFICATION_FAILED",
    "EXTERNAL_VAT_VERIFICATION_FAILED",
    "EXTERNAL_IBAN_VERIFICATION_FAILED",
    # Document descriptions
    "META_NO_PRODUCER",   # 9/30 known-good vs 0/58 known-bad — anti-correlated
    "IMAGES_NO_IMAGES",   # images/image_count.py's own comment: "many legitimate invoices are text-only"
    # Weakly correlated (24/58 bad vs 6/30 good) but never decisive: at 0.2 nats a
    # low flag cannot move a band by itself, so its only real effect was pushing
    # net_tamper across the gates above. Kept visible, not scored.
    "FONTS_SYSTEM_FONTS",
    # Scoring role is the REVIEW ceiling on issued documents only
    # (UNVERIFIED_ORIGIN_CODES): a CV or a notice printed to PDF loses nothing.
    "META_VIRTUAL_PRINTER",
    "PROVENANCE_WRITER_UNVERIFIED",
})


def apply_doc_type_suppression(evidence, document_type: str):
    """Down-weight genre-specific FP-prone SOFT codes for a document type.
    Hard evidence is never touched. Returns Evidence, a down-weighted copy, or
    None (fully suppressed, multiplier 0)."""
    if evidence.kind == "hard":
        return evidence
    mult = DOC_TYPE_CODE_MULTIPLIERS.get(document_type, {}).get(evidence.code, 1.0)
    if mult >= 1.0:
        return evidence
    if mult <= 0.0:
        return None
    return replace(evidence, weight=evidence.weight * mult)


def _is_scanner_pipeline_critical(flag: Flag) -> bool:
    """True if this flag is the known scanner→viewer false positive.

    Authentic scanned identity documents are saved by the scanner, then opened
    minutes later by a viewer (Adobe, Preview…), which stamps a new ModDate and
    trips META_DOCUMENT_MODIFIED. A gap under 30 minutes is a plausible
    scan-then-view workflow, not tampering. (Keys on code + gap, not severity —
    the 2026-07 judge panel re-graded this code from a flat critical to
    medium/high, and the identity-doc exemption must survive that.)
    """
    if flag.code != "META_DOCUMENT_MODIFIED" or flag.severity == "low":
        return False
    hours = (flag.details or {}).get("time_difference_hours", 999)
    try:
        return float(hours) < 0.5  # under 30 minutes
    except (TypeError, ValueError):
        return False  # unparseable → treat as genuine tamper evidence
