"""
What a signature, a verified 2D-Doc or an e-invoice outweighs or explains.
"""

from dataclasses import replace

from src.models import Flag, ModuleResult
from src.scoring.proofs import MODIFICATION_PROOF_CODES, PROVENANCE_BREAK_CODES

# A 2D-Doc whose ECDSA signature verifies AND whose every field matches the
# visible page (twod_doc emits this code only when both hold). User rule,
# 2026-11-13: such a document is GENUINE. The issuer signed what the page
# shows, so a trace that only says "a tool touched this file" proves nothing
# against it. Measured: a tax notice carries 4 Acrobat edit markers next to
# its template labels, the issuer's own template work.
#
# It excuses PROVENANCE_BREAK_CODES only. Proof that visible content changed
# (MODIFICATION_PROOF_CODES) and every other finding keep their full effect:
# the barcode does not cover every field on the page.
# Same for a PDF signature made by the issuer the page names
# (STRUCT_SIGNATURE_ISSUER_VERIFIED, user rule 2026-11-14).
VERIFIED_DOCUMENT_CODES: frozenset[str] = frozenset({
    "TWOD_DOC_SIGNATURE_VALID", "STRUCT_SIGNATURE_ISSUER_VERIFIED",
})

# A PDF signature that covers every byte, by the issuer the page names
# (structure.check_signature). Beyond VERIFIED_DOCUMENT_CODES, it also
# outweighs the soft page findings (fonts, ELA, images): nothing can have
# changed after the issuer signed. Measured 2026-11-14: one of 38 EDF
# invoices (a weight suffix read as a font change, an ELA region) stayed
# REVIEW without this.
ISSUER_SIGNED_CODES: frozenset[str] = frozenset({"STRUCT_SIGNATURE_ISSUER_VERIFIED"})


def outweighed_codes(flags: list[Flag]) -> set[str]:
    """Return the codes a proof of authenticity outweighs.

    Those findings stay in the full details, but are neither scored nor
    listed as reasons next to the verdict (summary.top_reasons and the
    bullets use this too, so what the reader is told matches the score):
      - a verified document (VERIFIED_DOCUMENT_CODES) outweighs the
        provenance codes: traces that only say a tool touched the file;
      - an issuer's whole-file signature (ISSUER_SIGNED_CODES) also
        outweighs every soft tamper finding. Hard tamper evidence, proof of
        modification and a check that crashed are never outweighed.

    Examples:
        >>> sig = Flag(severity="medium", code="STRUCT_SIGNATURE_ISSUER_VERIFIED", message="")
        >>> font = Flag(severity="high", code="FONTS_MIDLINE_CHANGE", message="")
        >>> sorted(outweighed_codes([sig, font]))
        ['FONTS_MIDLINE_CHANGE']
        >>> outweighed_codes([font])
        set()
    """
    from src.evidence import GENUINE_CODES, HARD_NEGATIVE_CODES

    codes = {f.code for f in flags}
    outweighed: set[str] = set()
    if codes & VERIFIED_DOCUMENT_CODES:
        outweighed |= codes & PROVENANCE_BREAK_CODES
    if codes & ISSUER_SIGNED_CODES:
        never = GENUINE_CODES | HARD_NEGATIVE_CODES | MODIFICATION_PROOF_CODES | {"MODULE_ERROR"}
        never -= {"OVERLAY_IMAGE_SHOWS_OTHER_VALUE"}    # the picture was there when the issuer signed
        outweighed |= {c for c in codes if c not in never}
    return outweighed


# Signing a PDF appends a revision and rewrites ModDate: on a signed document,
# a date gap is the signature itself. INVALID and MODIFIED_AFTER_SIGNING
# are not an excuse.
_SIGNATURE_PRESENT_CODES: frozenset[str] = frozenset({
    "STRUCT_SIGNATURE_ISSUER_VERIFIED",
    "STRUCT_SIGNATURE_TRUSTED", "STRUCT_SIGNATURE_TRUSTED_EXPIRED",
    "STRUCT_SIGNATURE_NOT_TRUSTED", "STRUCT_SIGNATURE_UNVERIFIED",
    "STRUCT_SIGNATURE_SELF_SIGNED", "STRUCT_SIGNATURE_UNVERIFIABLE",
})

# The e-invoice XML disagrees with the visible page: the visible layer was
# edited after the XML was written. Cancels the e-invoice date excuse below.
_EINVOICE_MISMATCH_CODES: frozenset[str] = frozenset({
    "ARITH_XML_VISIBLE_MISMATCH", "ARITH_IBAN_MISMATCH",
})


def _excuse_modify_date_gap(module_results: list[ModuleResult],
                            einvoice_xml: bool) -> list[ModuleResult]:
    """Grade the XMP modification-date gap "low" when a pipeline explains it.

    Signing a PDF, or attaching a Factur-X/ZUGFeRD XML, saves the file again
    and can leave /ModDate behind xmp:ModifyDate. Only the ModifyDate variant
    of STRUCT_XMP_DATE_MISMATCH is concerned: backdating the creation date is
    not something those pipelines do. Low keeps the finding in the details but
    out of the reasons given with the verdict.

    Args:
        module_results: Results of the analysis modules. Not modified.
        einvoice_xml: True when the file carries an e-invoice XML.

    Returns:
        The same list, or a copy with the excused flags replaced.

    Example:
        A signed file with a ModifyDate gap -> that flag comes back "low".
    """
    codes = {f.code for r in module_results for f in r.flags}
    signed = bool(codes & _SIGNATURE_PRESENT_CODES)
    einvoice_ok = einvoice_xml and not (codes & _EINVOICE_MISMATCH_CODES)
    if not (signed or einvoice_ok):
        return module_results

    def regrade(f: Flag) -> Flag:
        if (f.code == "STRUCT_XMP_DATE_MISMATCH"
                and (f.details or {}).get("date_field") == "ModifyDate"):
            return replace(f, severity="low")
        return f

    return [replace(r, flags=[regrade(f) for f in r.flags])
            for r in module_results]
