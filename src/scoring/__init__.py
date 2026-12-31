"""
Scoring System - Combines all module results into a final trust score.

`create_analysis_result` (the entry point) builds an evidence ledger from
module FLAGS and aggregates it in log-odds space — see src/evidence.py for the
math. Each flag becomes an Evidence item (`flag_to_evidence`), optionally
down-weighted per document type (`apply_doc_type_suppression`), and the
ledger is combined by `aggregate_evidence` to produce the final score. The codes
that decide the band whatever the ledger says are in proofs.py, modification.py,
saved_again.py and doubts.py; authenticity.py is what outweighs some of them.

Risk levels:
- LOW (80-100): Document appears legitimate
- MEDIUM (50-79): Some concerns, manual verification recommended
- HIGH (20-49): Multiple red flags, likely manipulated
- CRITICAL (0-19): Strong evidence of fraud
"""

from dataclasses import replace

from src.models import AnalysisResult, DocumentType, Flag, ModuleResult
from src.scoring.authenticity import VERIFIED_DOCUMENT_CODES, _excuse_modify_date_gap, outweighed_codes
from src.scoring.doubts import UNVERIFIED_ORIGIN_CODES, WEIGHTLESS_KINDS, _asks_for_a_check
from src.scoring.modification import (
    ISSUED_DOCUMENT_TYPES, edited_unknown_codes, proven_modification_codes,
)
from src.scoring.proofs import modification_level
from src.scoring.saved_again import only_saved_again
from src.scoring.weights import (
    NON_EVIDENCE_CODES, _is_scanner_pipeline_critical, apply_doc_type_suppression,
)


def collect_all_flags(module_results: list[ModuleResult]) -> list[Flag]:
    """
    Collect all flags from all modules, sorted by severity.

    Args:
        module_results: List of results from all analysis modules

    Returns:
        List of all flags, sorted by severity (critical first)
    """
    all_flags = []

    for result in module_results:
        for flag in result.flags:
            # Add module name to flag for context
            all_flags.append(flag)

    # Sort by severity (critical > high > medium > low)
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    all_flags.sort(key=lambda f: severity_order.get(f.severity, 4))

    return all_flags


def create_analysis_result(
    file_hash: str,
    module_results: list[ModuleResult],
    analysis_time_ms: int = 0,
    document_type: DocumentType = "unknown",
    coverage_blind: bool = False,
    hard_detector_blinded: bool = False,
) -> AnalysisResult:
    """
    Create the final analysis result from all module results.

    Builds an evidence ledger from the flags raised by each module and
    aggregates it in log-odds space (see src/evidence.py) instead of taking a
    confidence-weighted average of module scores. Modules score from their
    FLAGS, not from their numeric `score` — the numeric score is only used to
    detect an abstaining clean module (no flags AND score >= 100), which
    contributes no evidence rather than nudging trust upward.

    Args:
        file_hash: SHA256 hash of the analyzed file
        module_results: List of results from all analysis modules
        analysis_time_ms: Time taken for analysis in milliseconds
        document_type: Detected document type (used for evidence suppression)
        coverage_blind: True when the document has no usable text layer (see analyzer._coverage_blind); GENUINE/REVIEW results collapse to UNVERIFIABLE.
        hard_detector_blinded: True when a module able to produce HARD tamper
            evidence crashed, so the strongest available proof was never looked
            for; denies the GENUINE band.

    Returns:
        AnalysisResult with final score, risk level, band, score range,
        evidence ledger, document type, and module details.
    """
    from src.evidence import flag_to_evidence, aggregate_evidence

    # Fail-closed: an explicit extraction failure means the document could not be
    # read, so it is UNVERIFIABLE — never a trusting high score.
    analyzable = not any(
        f.code == "EXTRACTION_FAILED" for r in module_results for f in r.flags
    )

    # Known false positive on authentic SCANNED identity documents: downgrade the
    # scanner→viewer META_DOCUMENT_MODIFIED critical to "low" so it contributes
    # negligible evidence instead of a critical-weight tamper signal.
    #
    # Gated on the identity module having actually READ AN MRZ, not on the
    # document_type label alone. document_type is decided by keyword hits in
    # attacker-supplied text (src/document_type.py), and this downgrade sits
    # OUTSIDE DOC_TYPE_CODE_MULTIPLIERS — so before this gate, pasting a few ID
    # keywords into an invoice bought the exemption outright: the same ledger
    # scored 38/SUSPICIOUS as "invoice" and 91/GENUINE as "identity". That
    # falsified the invariant asserted at the top of weights.py. An MRZ that
    # parses is a structural property of a real identity document, not a word
    # an attacker can sprinkle into a body of text.
    #
    # The downgrade builds a NEW Flag rather than mutating in place: the caller's
    # module_results are returned verbatim in AnalysisResult.modules and rendered
    # by the per-module breakdown, so mutating here would permanently hide the
    # module's real finding from the audit trail the reader most needs on an
    # identity document — and would double-apply if the same objects were scored
    # twice.
    mrz_found = any(
        r.module == "identity" and (r.details or {}).get("mrz_found")
        for r in module_results
    )
    downgrade_scanner_fp = document_type == "identity" and mrz_found

    # A verified 2D-Doc excuses the provenance codes (VERIFIED_DOCUMENT_CODES).
    # They are then left out of the ledger too, not only out of the band rule:
    # their weight would otherwise withhold the hard-positive grant (gated on
    # net tamper under 0.7 nats) and two of them would still add up to REVIEW.
    verified = any(f.code in VERIFIED_DOCUMENT_CODES
                   for r in module_results for f in r.flags)
    # What a verified 2D-Doc or the issuer's whole-file signature outweighs
    # (see outweighed_codes): shown to the reader, not scored.
    outweighed = outweighed_codes([f for r in module_results for f in r.flags])

    einvoice_xml = any((r.details or {}).get("einvoice_xml") for r in module_results)
    module_results = _excuse_modify_date_gap(module_results, einvoice_xml)

    # Build the evidence ledger. A module that found nothing (no flags AND
    # score >= 100) ABSTAINS: it contributes no evidence rather than nudging
    # trust upward. Modules score from their FLAGS, not their numeric score.
    evidence = []
    scored_flags = []  # flags as scored (after the scanner downgrade)
    for r in module_results:
        if not r.flags and r.score >= 100:
            continue
        for f in r.flags:
            if downgrade_scanner_fp and _is_scanner_pipeline_critical(f):
                f = replace(f, severity="low")
            scored_flags.append(f)
            if f.code in NON_EVIDENCE_CODES:
                continue
            if f.code in outweighed or (f.code, (f.details or {}).get("kind")) in WEIGHTLESS_KINDS:
                continue    # shown to the reader, not scored
            ev = flag_to_evidence(f, r.module)
            ev = apply_doc_type_suppression(ev, document_type)
            if ev is not None:
                evidence.append(ev)

    proven = proven_modification_codes(
        scored_flags, document_type, coverage_blind, einvoice_xml=einvoice_xml)
    unverified = sorted({f.code for f in scored_flags if f.code in UNVERIFIED_ORIGIN_CODES}
                        if document_type in ISSUED_DOCUMENT_TYPES and not verified else set())
    # These lists cap the band at REVIEW (never GENUINE), see evidence.py
    unverified += edited_unknown_codes(scored_flags, document_type, einvoice_xml)
    contradictions = [f for f in scored_flags if _asks_for_a_check(f, verified) and f.code not in outweighed]
    unverified += sorted({f.code for f in contradictions})
    if not coverage_blind and only_saved_again(scored_flags, proven):
        unverified += proven
        proven = []
    level = modification_level(proven)
    agg = aggregate_evidence(evidence, analyzable=analyzable,
                             coverage_blind=coverage_blind,
                             hard_detector_blinded=hard_detector_blinded,
                             proven_modification=bool(proven),
                             origin_unverified=bool(unverified),
                             contradiction=any((f.code, (f.details or {}).get("kind")) not in WEIGHTLESS_KINDS
                                               for f in contradictions),
                             modification_level=level or "not_original")
    forced_codes = {code: "REVIEW" for code in unverified}
    forced_codes.update({code: "SUSPICIOUS" for code in proven})
    if hard_detector_blinded:
        forced_codes.setdefault("MODULE_ERROR", "REVIEW")       # a crashed detector clears nobody

    return AnalysisResult(
        file_hash=file_hash,
        trust_score=agg.score,
        risk_level=agg.risk_level,
        document_type=document_type,
        modules=module_results,
        analysis_time_ms=analysis_time_ms,
        band=agg.band,
        score_low=agg.score_low,
        score_high=agg.score_high,
        evidence_ledger=agg.ledger,
        forced_codes=forced_codes,
        modification_level=level,
    )
