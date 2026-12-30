"""
Evidence ledger primitives for trustyfile scoring (Phase 1, spec §3.1-3.4).

Replaces the confidence-weighted average with additive log-odds: each piece of
Evidence carries a weight of evidence (log-likelihood-ratio, in nats) pushing
toward "tampered" (direction="tamper") or "genuine" (direction="genuine").
"hard" evidence is cryptographic/arithmetic certainty and vetoes/floors the
score; "soft" evidence is heuristic and is combined in log-odds space.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal
from src.models import Flag

# --- Tunable defaults (single source of truth; retuned by the calibration harness) ---
SEVERITY_WEIGHTS: dict[str, float] = {"low": 0.2, "medium": 0.7, "high": 1.5, "critical": 3.0}
PRIOR_LOG_ODDS: float = -4.0

# Codes that are cryptographic/arithmetic CERTAINTIES → hard evidence.
# (Grows as later phases add signature/2D-Doc/Factur-X/MRZ-checksum codes.)
HARD_NEGATIVE_CODES: frozenset[str] = frozenset({
    "EXTRACTION_FAILED",           # Phase 0: unreadable → not trustworthy
    # NOTE: identifier checks are NOT hard. A SINGLE-id checksum failure
    # (SIRET/SIREN/VAT) fails on reference/template invoices, foreign companies,
    # and OCR slips — calibrated to SOFT high. Real FPs:
    # facturx_invoice_EN16931.pdf, mustang_Facture_F20180027.pdf (both legit).
    # CONTENT_SIREN_VAT_MISMATCH was demoted to SOFT high too (2026-07 audit):
    # page-wide pooling hard-capped legit two-party/reverse-charge invoices at
    # 15; even the same-line pairing that replaced it is a layout heuristic,
    # not an arithmetic certainty about ONE party's identifiers.
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED",           # Phase 2 Task 4: geometry + editor Producer (C2)
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED",     # Phase 2 Task 5: revision diff + editor Producer (C2)
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED",      # Phase 7: Tr-3 shadow value + editor Producer (C2)
})
# Hard genuine-direction evidence: cryptographic proof an attacker cannot
# manufacture. TWOD_DOC_SIGNATURE_VALID is emitted (twod_doc/flags.py, _signature_flags)
# ONLY when the barcode's ECDSA signature verifies against the ANTS-published
# issuer certificate AND every barcode field matches the visible text — the
# cross-check is what binds the authentic barcode to the page it sits on.
# STRUCT_SIGNATURE_ISSUER_VERIFIED (structure.check_signature): a PDF
# signature that verifies, chains to an EU qualified CA, covers everything a
# reader sees, and whose signer's VAT/SIREN or name is printed on the page
# (the cross-check binding the signature to the issuer, user rule 2026-11-14).
HARD_POSITIVE_CODES: frozenset[str] = frozenset({
    "TWOD_DOC_SIGNATURE_VALID",
    "STRUCT_SIGNATURE_ISSUER_VERIFIED",
})
# Soft positive signals — evidence FOR the document. Only signals an attacker
# cannot cheaply manufacture belong here (an empty signature FIELD, for
# instance, is attacker-controllable and must never be genuine-direction).
#
# NOTE: hard-positive codes are ALSO listed here on purpose: the summary
# display layer (_get_dominant_theme, _build_bullets) keys off GENUINE_CODES
# to keep genuine-direction flags out of tamper-theme dominance and out of
# the negative-findings bullets. flag_to_evidence checks HARD_POSITIVE_CODES
# first, so ledger kind stays "hard".
GENUINE_CODES: frozenset[str] = frozenset({
    "STRUCT_SIGNATURE_TRUSTED",          # EU-trusted, validated signature
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED",  # QC signature, cert since expired
    "ARITH_XML_CONSISTENT",              # visible layer matches embedded e-invoice XML (totals/IBAN)
    "TWOD_DOC_CONSISTENT",               # visible layer matches the signed 2D-Doc barcode fields
    "TWOD_DOC_SIGNATURE_VALID",          # hard positive; here for display-layer exclusion (see NOTE)
    "STRUCT_SIGNATURE_ISSUER_VERIFIED",  # hard positive; same reason
})


@dataclass
class Evidence:
    code: str
    weight: float                              # nats; magnitude of evidence
    kind: Literal["hard", "soft"]
    direction: Literal["tamper", "genuine"]
    group: str                                 # correlation group (usually module)
    message: str
    confidence: float = 1.0                    # how sure THIS check is (0..1)
    details: dict | None = None


def flag_to_evidence(flag: Flag, module: str) -> Evidence:
    """Adapt a legacy Flag to Evidence, consulting the hard/positive registries."""
    if flag.code in HARD_NEGATIVE_CODES:
        kind, direction = "hard", "tamper"
    elif flag.code in HARD_POSITIVE_CODES:
        kind, direction = "hard", "genuine"
    elif flag.code in GENUINE_CODES:
        kind, direction = "soft", "genuine"
    else:
        kind, direction = "soft", "tamper"
    return Evidence(
        code=flag.code,
        weight=SEVERITY_WEIGHTS.get(flag.severity, SEVERITY_WEIGHTS["low"]),
        kind=kind,
        direction=direction,
        group=module,
        message=flag.message,
        confidence=1.0,
        details=flag.details,
    )


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _group_capped_soft_sum(items: list["Evidence"]) -> float:
    """Diminishing-returns cap within a correlation group: the largest item at
    full weight, the rest at half weight. Prevents correlated weak flags (e.g.
    producer + font + structure all reflecting one edit) from stacking linearly."""
    if not items:
        return 0.0
    weights = sorted((abs(i.weight) * i.confidence for i in items), reverse=True)
    return weights[0] + 0.5 * sum(weights[1:])


def _soft_buckets(evidence: list["Evidence"]) -> dict[tuple[str, str], list["Evidence"]]:
    """Soft evidence split by (group, direction) — the group-capping unit."""
    buckets: dict[tuple[str, str], list[Evidence]] = defaultdict(list)
    for e in evidence:
        if e.kind != "soft":
            continue
        buckets[(e.group, e.direction)].append(e)
    return buckets


def aggregate_soft(evidence: list["Evidence"], prior: float = PRIOR_LOG_ODDS) -> float:
    """Posterior logit = prior + Σ group-capped soft weights (tamper +, genuine −)."""
    logit = prior
    # Split by (group, direction) so tamper and genuine contributions cap separately.
    for (group, direction), items in _soft_buckets(evidence).items():
        capped = _group_capped_soft_sum(items)
        logit += capped if direction == "tamper" else -capped
    return logit


HARD_NEGATIVE_CEILING = 15
HARD_POSITIVE_FLOOR = 85
# Genuine-direction nats granted by hard (cryptographic) positive evidence.
# A FLOOR alone could never bind: the floor was gated on net_tamper < 1.5 nats,
# but with PRIOR_LOG_ODDS = -4.0 the soft score only falls below 85 once tamper
# evidence passes ~2.27 nats, so the withhold gate always fired first. Measured
# over 20,000 random ledgers containing the hard positive: the score was
# identical with and without it in every single case — TWOD_DOC_SIGNATURE_VALID
# moved the score by exactly 0. Hard evidence also never enters aggregate_soft,
# so nothing else compensated. Granting nats puts it in the same additive space
# as every other piece of evidence, where it demonstrably does something.
HARD_POSITIVE_NATS = 2.5
BAND_GENUINE_MIN = 80
BAND_REVIEW_MIN = 50
BAND_SUSPICIOUS_CRITICAL_MAX = 20  # below this, risk is CRITICAL
# Score ceiling for a document whose file is provably NOT the issuer's
# untouched original (see scoring.proven_modification_codes). One point under
# REVIEW: summing hints could never get there — one high flag alone scored
# 92/GENUINE, even a critical only 73 — so the band is forced instead.
PROVEN_MODIFICATION_CEILING = BAND_REVIEW_MIN - 1
# Not every proof says the same thing, so not every proof caps the score at
# the same place (scoring.modification_level picks the level). Until
# 2026-11-13 there was one ceiling: 19 of the 32 forged corpus documents
# scored exactly 49, a compressed file like one whose text had changed.
#   content_changed  the changed content itself is shown (a revision diff, two
#                    fonts in one word). Same ceiling as hard tamper evidence,
#                    under BAND_SUSPICIOUS_CRITICAL_MAX: risk CRITICAL.
#   page_edited      an editor wrote on the page; what it changed is not known.
#   not_original     the file was saved again by another tool; nothing shows
#                    that the page changed. Saved again by a desktop program and
#                    nothing else found: no proof, REVIEW (scoring.only_saved_again).
MODIFICATION_CEILINGS: dict[str, int] = {
    "content_changed": HARD_NEGATIVE_CEILING,
    "page_edited": 35,
    "not_original": PROVEN_MODIFICATION_CEILING,
}


@dataclass
class AggregateResult:
    score: int
    band: str          # GENUINE | REVIEW | SUSPICIOUS | UNVERIFIABLE
    risk_level: str    # LOW | MEDIUM | HIGH | CRITICAL | UNVERIFIABLE
    score_low: int
    score_high: int
    ledger: list  # list[Evidence]


def _band_and_risk(score: int) -> tuple[str, str]:
    if score >= BAND_GENUINE_MIN:
        return "GENUINE", "LOW"
    if score >= BAND_REVIEW_MIN:
        return "REVIEW", "MEDIUM"
    if score >= BAND_SUSPICIOUS_CRITICAL_MAX:
        return "SUSPICIOUS", "HIGH"
    return "SUSPICIOUS", "CRITICAL"


def _band_width(evidence: list["Evidence"]) -> int:
    soft = [e for e in evidence if e.kind == "soft"]
    mean_conf = (sum(e.confidence for e in soft) / len(soft)) if soft else 1.0
    dirs = {e.direction for e in soft}
    conflict = 1 if {"tamper", "genuine"} <= dirs else 0
    return round(8 * (1 - mean_conf) + 4 * conflict)


def aggregate_evidence(evidence: list["Evidence"], analyzable: bool = True,
                       prior: float = PRIOR_LOG_ODDS,
                       coverage_blind: bool = False,
                       hard_detector_blinded: bool = False,
                       proven_modification: bool = False,
                       origin_unverified: bool = False,
                       modification_level: str = "not_original") -> AggregateResult:
    if not analyzable:
        return AggregateResult(score=0, band="UNVERIFIABLE", risk_level="UNVERIFIABLE",
                               score_low=0, score_high=0, ledger=list(evidence))

    # Genuine evidence must not LAUNDER tamper evidence. Consistency signals
    # (matching e-invoice XML, trusted signature) say "the layers agree" —
    # but when meaningful tamper evidence exists, the document's integrity is
    # already in question, so agreement proves nothing. Without this, a
    # fraudster who leaves the XML intact while patching the visible layer
    # (or its metadata) earns a trust boost that lifts a tampered document
    # back into GENUINE (observed on the tamper corpus: 73/REVIEW → 85).
    #
    # The threshold is the NET group-capped tamper contribution, not any
    # single flag: four stacked mediums are as disqualifying as one high
    # (adversarial review: 4 mediums = 77/REVIEW was laundered to 87/GENUINE
    # under a per-flag test). Genuine evidence still lifts clean documents
    # and offsets small incidental noise — its purpose.
    #
    # Only SOFT genuine evidence is dropped here: a HARD positive
    # (cryptographically verified signature) is never stripped from the
    # ledger — the reader must see it — but its score FLOOR is separately
    # gated below under the same net-tamper threshold.
    has_hard_tamper = any(e.kind == "hard" and e.direction == "tamper" for e in evidence)
    net_tamper = sum(
        _group_capped_soft_sum(items)
        for (_, direction), items in _soft_buckets(evidence).items()
        if direction == "tamper"
    )
    if has_hard_tamper or net_tamper >= SEVERITY_WEIGHTS["high"]:
        evidence = [e for e in evidence
                    if not (e.kind == "soft" and e.direction == "genuine")]

    has_hard_neg = any(e.kind == "hard" and e.direction == "tamper" for e in evidence)
    has_hard_pos = any(e.kind == "hard" and e.direction == "genuine" for e in evidence)

    # Hard positive evidence contributes genuine-direction nats, gated BELOW a
    # single medium finding (0.7 nats) — deliberately tighter than the 1.5-nat
    # gate that strips SOFT genuine evidence. A verified 2D-Doc signature
    # proves the BARCODE's data, not the parts of the page the barcode does not
    # cover, so it must lift a document that has nothing else against it and
    # must never offset an independent finding (adversarial review 2026-08-13:
    # genuine-barcode + edited bank-details scenario). The hard-positive FLAG
    # itself always survives in the ledger — the reader sees both facts.
    hard_pos_applies = has_hard_pos and not has_hard_neg and net_tamper < SEVERITY_WEIGHTS["medium"]
    logit = aggregate_soft(evidence, prior=prior)
    if hard_pos_applies:
        logit -= HARD_POSITIVE_NATS
    score = round(100 * (1 - sigmoid(logit)))
    score = max(0, min(100, score))

    if has_hard_neg:
        score = min(score, HARD_NEGATIVE_CEILING)      # tampering veto wins
    elif hard_pos_applies:
        score = max(score, HARD_POSITIVE_FLOOR)        # backstop; the nats above normally clear it

    # The file is provably not the issuer's original (edited between
    # revisions, re-saved by an online editor, reopened and saved later…).
    # That is a verdict, not one more hint to add up: cap into SUSPICIOUS.
    # Applied BEFORE the coverage gate on purpose — SUSPICIOUS passes that
    # gate, so a modified scan is reported as such, not as UNVERIFIABLE.
    # How low depends on what the proof establishes (MODIFICATION_CEILINGS).
    if proven_modification:
        score = min(score, MODIFICATION_CEILINGS.get(
            modification_level, PROVEN_MODIFICATION_CEILING))

    band, risk = _band_and_risk(score)
    # Coverage gate (spec 2026-07-17, D1/D3): a blind document — no usable
    # text layer, so most modules never saw anything — must not read as a
    # clean bill of health. GENUINE/REVIEW collapse to UNVERIFIABLE; a
    # SUSPICIOUS band passes through untouched, because image-side tamper
    # evidence stands on its own ("a blind document can be proven
    # suspicious, never proven fine").
    if coverage_blind and band in ("GENUINE", "REVIEW"):
        return AggregateResult(score=0, band="UNVERIFIABLE",
                               risk_level="UNVERIFIABLE",
                               score_low=0, score_high=0,
                               ledger=list(evidence))
    # A detector that could have produced HARD tamper evidence crashed, so the
    # strongest proof this tool can offer was never looked for. Crashing must
    # never be cheaper for an attacker than being caught: with overlay working,
    # a confirmed cover-and-retype scores 15; with overlay crashed on the same
    # document it scored 98. Deny the GENUINE band — the analysis is incomplete
    # in exactly the direction that matters. Same "never proven fine" principle
    # as the coverage gate, applied to a blinded detector instead of a blind
    # document. SUSPICIOUS passes through untouched: surviving modules that did
    # find tamper evidence still stand on their own.
    # Same cap when the file's origin cannot be checked at all: an issued
    # document re-printed through a virtual printer (scoring.UNVERIFIED_ORIGIN_CODES),
    # or a document of unknown genre that an editor touched
    # (scoring.edited_unknown_codes). No proof of tampering, so REVIEW, not SUSPICIOUS.
    if (hard_detector_blinded or origin_unverified) and band == "GENUINE":
        score = min(score, BAND_GENUINE_MIN - 1)
        band, risk = _band_and_risk(score)
    half = _band_width(evidence)
    return AggregateResult(
        score=score, band=band, risk_level=risk,
        score_low=max(0, score - half), score_high=min(100, score + half),
        ledger=list(evidence),
    )


def module_contributions(ledger: list["Evidence"]) -> dict[str, dict]:
    """Per-group evidence contributions, for DISPLAY (audit item 23).

    Returns, for each correlation group (usually the module name), the same
    group-capped soft sums `aggregate_evidence` adds to the prior — so a UI
    built on this explains the score with the formula that actually produced
    it (the old per-module weighted-average formula no longer exists).

    Returns:
        {group: {"tamper": float, "genuine": float,
                 "hard_tamper": bool, "hard_genuine": bool}}
    """
    out: dict[str, dict] = {}

    def _slot(group: str) -> dict:
        return out.setdefault(group, {"tamper": 0.0, "genuine": 0.0,
                                      "hard_tamper": False, "hard_genuine": False})

    for (group, direction), items in _soft_buckets(ledger).items():
        _slot(group)[direction] = _group_capped_soft_sum(items)
    for e in ledger:
        if e.kind == "hard":
            _slot(e.group)["hard_tamper" if e.direction == "tamper"
                           else "hard_genuine"] = True
    return out
