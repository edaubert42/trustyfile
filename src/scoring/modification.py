"""
Whether a file is proven not to be the original of its issuer, or only shows that an editor was there.
"""

from src.models import Flag
from src.scoring.authenticity import (
    VERIFIED_DOCUMENT_CODES, _EINVOICE_MISMATCH_CODES, _SIGNATURE_PRESENT_CODES,
)
from src.scoring.proofs import MODIFICATION_PROOF_CODES, PROVENANCE_BREAK_CODES

# The provenance codes that a legitimate re-save pipeline also produces
# (signing, attaching Factur-X XML, a library that skips the field).
_PIPELINE_EXCUSABLE_CODES: frozenset[str] = frozenset({
    "META_DOCUMENT_MODIFIED", "STRUCT_XMP_EDITOR_MISMATCH", "META_NO_CREATION_DATE",
})

# Genres an issuer generates once and hands over untouched.
ISSUED_DOCUMENT_TYPES: frozenset[str] = frozenset({
    "invoice", "identity", "certificate", "attestation", "tax_document", "payslip",
    "bank_statement", "official_record",
})


def proven_modification_codes(flags: list[Flag], document_type: str,
                              coverage_blind: bool = False,
                              einvoice_xml: bool = False) -> list[str]:
    """Return the flag codes proving the file is not the issuer's original.

    A non-empty result forces the SUSPICIOUS band (see
    evidence.PROVEN_MODIFICATION_CEILING), unless the file was only saved
    again (only_saved_again): REVIEW, or UNVERIFIABLE for a scan. Low-severity flags never count:
    a module grades a finding "low" exactly when it judged it harmless (a
    re-save that changed nothing, a scanner-to-viewer pipeline).

    Provenance codes only count on issued documents, or on scans (blind
    documents carry no text, so their genre is always "unknown"). For the
    _PIPELINE_EXCUSABLE_CODES, "high" is required: the medium date-gap grade
    means under 30 minutes, the normal scan-then-save or generate-then-view
    pipeline.

    Two legitimate pipelines re-save a finished PDF, so they excuse the
    _PIPELINE_EXCUSABLE_CODES (never a converter):
      - signing it (a signature appends a revision);
      - attaching a Factur-X/ZUGFeRD XML (einvoice_xml=True). Measured: 40 of
        126 ZUGFeRD reference invoices carry a ModDate days after creation.
        The excuse is void when the XML contradicts the visible page — an
        edited visible layer no longer matches the XML written before it.

    Examples:
        >>> f = Flag(severity="high", code="META_ONLINE_CONVERTER", message="")
        >>> proven_modification_codes([f], "invoice")
        ['META_ONLINE_CONVERTER']
        >>> proven_modification_codes([f], "scientific")
        []
    """
    issued = document_type in ISSUED_DOCUMENT_TYPES or coverage_blind

    found = {f.code for f in flags
             if f.severity != "low" and f.code in MODIFICATION_PROOF_CODES}
    if issued:
        found |= _unexcused_provenance_codes(flags, einvoice_xml)
    return sorted(found)


def _unexcused_provenance_codes(flags: list[Flag], einvoice_xml: bool) -> set[str]:
    """Return the PROVENANCE_BREAK_CODES that no legitimate pipeline explains.

    Low flags never count. A date gap, an Acrobat XMP or a missing creation
    date is excused when the file is signed or carries a consistent e-invoice
    XML, or when its module graded it only "medium" (see
    proven_modification_codes for the measurements behind each excuse).

    A verified 2D-Doc (VERIFIED_DOCUMENT_CODES) excuses every provenance code.

    Examples:
        >>> edit = Flag(severity="high", code="STRUCT_ACROBAT_TEXT_EDIT", message="")
        >>> _unexcused_provenance_codes([edit], einvoice_xml=False)
        {'STRUCT_ACROBAT_TEXT_EDIT'}
        >>> barcode = Flag(severity="medium", code="TWOD_DOC_SIGNATURE_VALID", message="")
        >>> _unexcused_provenance_codes([edit, barcode], einvoice_xml=False)
        set()
    """
    codes = {f.code for f in flags}
    if codes & VERIFIED_DOCUMENT_CODES:
        return set()
    signed = bool(codes & _SIGNATURE_PRESENT_CODES)
    einvoice_ok = einvoice_xml and not (codes & _EINVOICE_MISMATCH_CODES)

    found = set()
    for f in flags:
        if f.severity == "low" or f.code not in PROVENANCE_BREAK_CODES:
            continue
        excusable = f.code in _PIPELINE_EXCUSABLE_CODES
        if excusable and (signed or einvoice_ok or f.severity == "medium"):
            continue
        found.add(f.code)
    return found


# The provenance codes that show a TOOL touched the file, as opposed to a
# date that moved. Used on documents whose genre is unknown (see
# edited_unknown_codes). Dates are left out on purpose: measured 2026-11-12,
# 4 of the 13 local legit non-issued documents have a ModDate after their
# CreationDate (3 scientific articles, one re-saved 5 minutes later).
EDITOR_TRACE_CODES: frozenset[str] = PROVENANCE_BREAK_CODES - {
    "META_DOCUMENT_MODIFIED", "META_NO_CREATION_DATE", "META_MALFORMED_DATE",
}


def edited_unknown_codes(flags: list[Flag], document_type: str,
                         einvoice_xml: bool = False) -> list[str]:
    """Return the editor traces that deny GENUINE to an unclassified document.

    The SUSPICIOUS rule (proven_modification_codes) only trusts provenance
    codes on issued documents, since a CV or an article is legitimately edited
    by its author. But "unknown" only means the classifier found too few
    keywords: it may well be an invoice. A restaurant invoice with no word
    "facture", re-saved in Acrobat, scored GENUINE 81 (2026-11-12). So on an
    unknown document an editor trace caps the band at REVIEW: someone edited
    this file, look at it. Not SUSPICIOUS, because it may be a CV.

    Measured on the corpus: no legit document leaves GENUINE (the only hit,
    a CV edited in Acrobat, was already REVIEW).

    Examples:
        >>> f = Flag(severity="high", code="STRUCT_XMP_EDITOR_MISMATCH", message="")
        >>> edited_unknown_codes([f], "unknown")
        ['STRUCT_XMP_EDITOR_MISMATCH']
        >>> edited_unknown_codes([f], "scientific")
        []
    """
    if document_type != "unknown":
        return []
    found = _unexcused_provenance_codes(flags, einvoice_xml) & EDITOR_TRACE_CODES
    codes = {f.code for f in flags}
    if not codes & VERIFIED_DOCUMENT_CODES:
        # A mark that explains the save, but Acrobat was there; a program that changes PDF files; a name taken out
        found |= codes & {"STRUCT_ACROBAT_MARK", "META_PDF_EDITOR", "META_REOPENED_IN_DRAW", "META_NAMES_ERASED",
                          "PROVENANCE_PDF_CONVERTED"}
        # Written again by a PDF library after the program it names, or for no named program at all.
        # A name nobody can check ("unknown_name") may be that of a program built on the library.
        found |= {f.code for f in flags if f.code == "PROVENANCE_WRITER_UNVERIFIED"
                  and (f.details or {}).get("reason") in ("no_name", "rewritten")}
    return sorted(found)
