"""The scoring flags of a verified 2D-Doc."""


from src.models import Flag
from src.modules.twod_doc.model import TwoDocVerificationResult
from src.modules.twod_doc.persons import HOLDER_IDENTITY_DIS


# Severity policy (spec D1, 2026-07-12): a field mismatch is SOFT evidence —
# text matching misses on layout/accents/hyphenation, so it is never a hard
# veto. Tiered off the comparison confidence already encoded per field:
# >= 0.95 (amounts, RFR, fiscal/invoice numbers, postal code, calculated
# balance) -> high; below (name, address, city, income estimate) -> medium.
# Severities are PROVISIONAL until a real 2D-Doc sample joins the corpus.
_EXACT_CONFIDENCE = 0.95

# Positive signal (spec D2): a fully-matching 2D-Doc with >= 2 compared fields
# is soft GENUINE evidence (TWOD_DOC_CONSISTENT in evidence.GENUINE_CODES) —
# same policy as ARITH_XML_CONSISTENT; the anti-laundering guard strips it
# whenever meaningful tamper evidence exists.
_MIN_COMPARISONS_FOR_CONSISTENT = 2


def _flags_from_verification(result: TwoDocVerificationResult) -> list[Flag]:
    """Convert one 2D-Doc verification into scoring flags.

    Pure function (no I/O): the unit-testable core of analyze_twod_doc.

    Example:
        >>> res = verify_2d_doc_against_pdf(td, pdf_text)   # doctest: +SKIP
        >>> [f.code for f in _flags_from_verification(res)]  # doctest: +SKIP
        ['TWOD_DOC_CONSISTENT']
    """
    flags: list[Flag] = []
    for c in result.comparisons:
        if c.match:
            continue
        severity = "high" if c.confidence >= _EXACT_CONFIDENCE else "medium"
        if c.pdf_value is not None:
            # Found-but-inconsistent, not absent: every OTHER comparison sets
            # match = (found is not None), so pdf_value is None whenever
            # match=False -- EXCEPT the income/plausibility check
            # (di="INCOME_CHECK"), whose pdf_value IS the income figure that
            # WAS found in the visible text; it's flagged because it's
            # implausible against the tax bracket implied by the signed
            # 2D-Doc amount, not because it's missing. "was not found" would
            # be factually wrong here.
            message = (f"The visible {c.field_name} (\"{c.pdf_value}\") is "
                       f"inconsistent with the value implied by the signed "
                       f"2D-Doc barcode (\"{c.twod_doc_value}\").")
        else:
            message = (f"The document's signed 2D-Doc barcode contains "
                       f"{c.field_name} = \"{c.twod_doc_value}\", but that value "
                       f"was not found in the visible text. The visible layer "
                       f"may have been edited (the barcode data cannot be).")
        flags.append(Flag(
            severity=severity,
            code="TWOD_DOC_FIELD_MISMATCH",
            message=message,
            details={"di": c.di, "field": c.field_name,
                     "expected": c.twod_doc_value,
                     "comparison_confidence": c.confidence},
        ))

    if (not flags and len(result.comparisons) >= _MIN_COMPARISONS_FOR_CONSISTENT
            and result.overall_match):
        flags.append(Flag(
            severity="medium",  # weight comes from GENUINE_CODES direction
            code="TWOD_DOC_CONSISTENT",
            message=(f"All {len(result.comparisons)} fields of the document's "
                     "signed 2D-Doc barcode match the visible text — "
                     "machine-verified consistency evidence."),
            details={
                "fields_compared": len(result.comparisons),
                "content_fields": sum(c.di not in HOLDER_IDENTITY_DIS for c in result.comparisons),
            },
        ))
    return flags


def _signature_flags(check, verification_flags: list[Flag]) -> list[Flag]:
    """Convert one signature-verification outcome into scoring flags.

    Pure function. The security-critical gate lives here:

    - HARD POSITIVE (`TWOD_DOC_SIGNATURE_VALID`) requires BOTH a valid
      ECDSA signature AND the field-vs-visible-text consistency check
      having passed (TWOD_DOC_CONSISTENT present). A valid signature alone
      proves the BARCODE is authentic, not the document — a fraudster can
      paste a genuine barcode into a forged PDF, and only the field
      cross-check binds the barcode to the page it sits on. A valid
      signature whose fields do NOT all match stays flagless here: the
      TWOD_DOC_FIELD_MISMATCH flags already carry the tamper evidence, and
      they are exactly the "authentic barcode, edited page" signature.

    - `TWOD_DOC_SIGNATURE_INVALID` (cert resolved, math failed) is CRITICAL
      but SOFT tamper evidence, not a hard veto: certificate resolution from
      the ANTS snapshot is candidate-ID matching, and a resolver mismatch
      must never brand a genuine document as forged. SOFT keeps that
      promise — a lone critical lands in REVIEW ("verify this"), not in the
      fraud bands. It was raised from HIGH because a lone high scored
      92/GENUINE under the -4.0-nat prior: the tool reported "no issues
      detected" on a document whose government barcode had been fabricated.
      PROVISIONAL until a real signed corpus exists (same posture as the
      field severities).

    - "malformed" gives the same finding. The barcode corrects its own reading
      errors: when its text is read, its signature zone is read too, and a
      zone that cannot be a signature was never signed by anybody.

    - Everything else (cert_not_found / no_signature / unavailable /
      error) is neutral: recorded in the module details,
      never scored. An issuer missing from our committed snapshot is a
      snapshot-freshness problem, not evidence about the document.

    Args:
        check: SignatureCheck from verify_twod_doc_signature.
        verification_flags: flags already produced by
            _flags_from_verification for the SAME barcode.
    """
    # Identity fields alone prove who the record is about, not what it says:
    # a record whose points were edited in Acrobat would otherwise have its
    # editor traces excused (scoring.VERIFIED_DOCUMENT_CODES) and read GENUINE.
    consistent = any(f.code == "TWOD_DOC_CONSISTENT"
                     and (f.details or {}).get("content_fields", 1) > 0
                     for f in verification_flags)

    if check.status == "valid" and consistent:
        return [Flag(
            severity="medium",  # kind=hard comes from HARD_POSITIVE_CODES
            code="TWOD_DOC_SIGNATURE_VALID",
            message=("The 2D-Doc barcode's ECDSA signature verifies against "
                     f"the issuer's ANTS-published certificate ({check.ca_id} "
                     f"{check.cert_id}), and every barcode field matches the "
                     "visible text: the document's key data is "
                     "cryptographically authentic."),
            details={"ca_id": check.ca_id, "cert_id": check.cert_id,
                     "cert_subject": check.cert_subject,
                     "fields_cross_checked": True},
        )]

    if check.status in ("invalid", "malformed"):
        message = (f"The 2D-Doc barcode's ECDSA signature does NOT verify against the issuer's "
                   f"certificate ({check.ca_id} {check.cert_id}): the barcode data was altered "
                   "or the barcode was fabricated.")
        if check.status == "malformed":
            message = "The signature zone of the 2D-Doc barcode holds no signature: the barcode was fabricated."
        return [Flag(
            severity="critical",
            code="TWOD_DOC_SIGNATURE_INVALID",
            message=message,
            details={"ca_id": check.ca_id, "cert_id": check.cert_id,
                     "cert_subject": check.cert_subject,
                     "detail": check.detail},
        )]

    return []


# Good for the document: never lower the module score, never kept next to the
# code of another document.
_POSITIVE_CODES = frozenset({"TWOD_DOC_CONSISTENT", "TWOD_DOC_SIGNATURE_VALID"})
