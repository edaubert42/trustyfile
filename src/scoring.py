"""
Scoring System - Combines all module results into a final trust score.

`create_analysis_result` (the entry point) builds an evidence ledger from
module FLAGS and aggregates it in log-odds space — see src/evidence.py for the
math. Each flag becomes an Evidence item (`flag_to_evidence`), optionally
down-weighted per document type (`apply_doc_type_suppression`), and the
ledger is combined by `aggregate_evidence` to produce the final score.

Risk levels:
- LOW (80-100): Document appears legitimate
- MEDIUM (50-79): Some concerns, manual verification recommended
- HIGH (20-49): Multiple red flags, likely manipulated
- CRITICAL (0-19): Strong evidence of fraud
"""

from dataclasses import replace
from src.models import ModuleResult, AnalysisResult, Flag, DocumentType


# =============================================================================
# PER-(DOCUMENT TYPE, FLAG CODE) SOFT-WEIGHT MULTIPLIERS
# =============================================================================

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


# =============================================================================
# PROVEN MODIFICATION -> SUSPICIOUS band (user decisions 2026-11-12, see
# docs/superpowers/plans/2026-11-12-scoring-provenance-rules.md)
# =============================================================================

# Proof that visible content changed after the file was first written. True
# for any document genre: a revision diff does not depend on what the text says.
MODIFICATION_PROOF_CODES: frozenset[str] = frozenset({
    "OVERLAY_REVISION_TEXT_CHANGED",   # text differs between two revisions
    "OVERLAY_REVISION_VALUE_CHANGED",  # an amount/date/ID differs between revisions
    "OVERLAY_ANNOTATION_OVER_VALUE",   # an amount/date/IBAN typed over another one
                                       # in an annotation: the page still holds the old
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE",  # the same, with a picture of the new value
    "FONTS_MIDWORD_CHANGE",            # two font families inside ONE word
                                       # (no legit hit, local corpus 2026-11-12)
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING",  # signed bytes changed, or a
                                       # revision appended after signing changed
                                       # the content (pyHanko diff analysis)
    "STRUCT_OTHER_PAGE_VERSION",       # the file still holds the page with other
                                       # values. 0 of 228 legit files, 2026-12-22
    # Not STRUCT_HIDDEN_MODIFICATION: legit Factur-X toolkits (Symtrax) append
    # the XML without touching ModDate — measured on the ZUGFeRD corpus.
})

# Proof that the file is not what the issuer's software produced: it went
# through a consumer editor, or was reopened and saved later. Only meaningful
# for documents an issuer generates once and sends (invoices, official papers);
# a CV or an article is legitimately edited by its own author.
PROVENANCE_BREAK_CODES: frozenset[str] = frozenset({
    "META_ONLINE_CONVERTER",       # iLovePDF, PDF Candy, Sejda...
    "META_IMAGE_EDITOR",           # Photoshop, GIMP... in the Producer chain
    "META_DOCUMENT_MODIFIED",      # ModDate > CreationDate (high = gap over 30 min)
    "STRUCT_XMP_EDITOR_MISMATCH",  # XMP says Acrobat edited it, Producer says otherwise
    "META_NO_CREATION_DATE",       # creation date dropped by a rebuilding tool (Smallpdf)
    "STRUCT_MARKUP_ANNOTATIONS",   # ink, text box, highlight added by a reader
    "OVERLAY_DUPLICATED_TEXT",     # a line pasted again on top of itself
    "OVERLAY_FREEHAND_DRAWING",    # a pen stroke flattened into the page
    "META_MALFORMED_DATE",         # a metadata date that is not a date (hand-edited)
    "STRUCT_ACROBAT_TEXT_EDIT",    # Acrobat's "Edit text" marker in the page itself:
                                   # survives a full rewrite of the file
    "STRUCT_EDITOR_MARKER",        # another editor's own marker in the page (Adobe
                                   # Fill & Sign, Wondershare, Infix): survives a
                                   # rewrite too. 0 of 176 legit files, 2026-11-13
    "STRUCT_EMPTY_TEXT_OPERATOR",  # a text operator left with no characters: an
                                   # editor deleted text. 0 of 176 legit files
    "PROVENANCE_FILE_REWRITTEN",   # bytes laid out by PyMuPDF, pdf-lib or PDFium
                                   # while the Producer names a known other tool:
                                   # the file was written again afterwards (the pass
                                   # that wipes an edit's traces). 0 legit files
                                   # (measures in modules/provenance/)
    "PROVENANCE_PAGE_OTHER_WRITER",  # the page is not written by the software the
                                   # file names. 0 honest file of 1500 from the web
                                   # (measures in modules/provenance/page_dialect.py)
})

# Among the provenance codes, the ones showing that an editor WROTE ON THE
# PAGE (typed, drew, deleted), as opposed to a tool that only saved the file
# again. What was written before is not known: no earlier version to compare.
PAGE_EDIT_CODES: frozenset[str] = frozenset({
    "STRUCT_ACROBAT_TEXT_EDIT", "STRUCT_EDITOR_MARKER", "STRUCT_EMPTY_TEXT_OPERATOR",
    "STRUCT_MARKUP_ANNOTATIONS", "OVERLAY_DUPLICATED_TEXT", "OVERLAY_FREEHAND_DRAWING",
})


def modification_level(proven: list[str]) -> str | None:
    """Return what the strongest proof in `proven` establishes.

    Three levels, strongest first. Each has its own score ceiling
    (evidence.MODIFICATION_CEILINGS) and its own verdict sentence (summary):

      "content_changed"  a MODIFICATION_PROOF_CODES entry: the changed content
                         itself is shown (text before and after, two fonts in
                         one word).
      "page_edited"      a PAGE_EDIT_CODES entry: an editor wrote on the page,
                         what it changed is not known.
      "not_original"     any other proven code: the file was saved again by
                         another tool (converter, compressor, later re-save);
                         nothing shows that the page changed.

    Args:
        proven: Result of proven_modification_codes().

    Returns:
        The level name, or None when nothing is proven.

    Examples:
        >>> modification_level(["META_ONLINE_CONVERTER"])
        'not_original'
        >>> modification_level(["META_ONLINE_CONVERTER", "STRUCT_ACROBAT_TEXT_EDIT"])
        'page_edited'
        >>> modification_level(["STRUCT_ACROBAT_TEXT_EDIT", "OVERLAY_REVISION_TEXT_CHANGED"])
        'content_changed'
        >>> modification_level([]) is None
        True
    """
    if not proven:
        return None
    codes = set(proven)
    if codes & MODIFICATION_PROOF_CODES:
        return "content_changed"
    if codes & PAGE_EDIT_CODES:
        return "page_edited"
    return "not_original"


# The two traces that a mere save leaves: a later date, a desktop editor named in
# the XMP. People open and save honest papers in Acrobat, so alone they ask for a
# check, they do not accuse (user decision 2026-12-30, see only_saved_again).
SAVE_TRACE_CODES: frozenset[str] = frozenset({
    "META_DOCUMENT_MODIFIED", "STRUCT_XMP_EDITOR_MISMATCH",
})

# The kinds (details["kind"]) of finding that a save explains as well: whoever keeps
# one page of an honest file leaves the letters of the others in its fonts.
SAVE_TRACE_KINDS: frozenset[tuple[str, str]] = frozenset({("LAYOUT_VALUE_APART", "letters")})


# Programs that join, fill or shrink finished files: a pass through one is one more save.
ONE_MORE_SAVE: frozenset[str] = frozenset({"pdftk", "Ghostscript"})


def only_saved_again(flags: list[Flag], proven: list[str]) -> bool:
    """Whether the file was saved again and nothing else is found.

    Any other finding keeps the document SUSPICIOUS: a date gap beside a retyped
    amount is no longer a mere save. So does an online editor (user rule 2026-11-12),
    an origin already in doubt, even graded "low" (a page printed to PDF, then saved),
    and a module that crashed: what it looks for may be there.
    A company number missing from the page says nothing about a change. A pass
    through a program of ONE_MORE_SAVE changes nothing either.

    Args:
        flags: The flags as scored.
        proven: Result of proven_modification_codes().

    Examples:
        >>> late = Flag("high", "META_DOCUMENT_MODIFIED", "")
        >>> only_saved_again([late], ["META_DOCUMENT_MODIFIED"])
        True
        >>> only_saved_again([late, Flag("medium", "FONTS_MIDLINE_CHANGE", "")], ["META_DOCUMENT_MODIFIED"])
        False
    """
    from src.evidence import GENUINE_CODES

    harmless = SAVE_TRACE_CODES | GENUINE_CODES | {"CONTENT_MISSING_COMPANY_ID"}
    return bool(proven) and SAVE_TRACE_CODES.issuperset(proven) and not any(
        f.code in UNVERIFIED_ORIGIN_CODES | {"MODULE_ERROR"} and (f.details or {}).get("engine") not in ONE_MORE_SAVE
        or f.severity != "low" and (f.code not in harmless or (f.details or {}).get("online_editor"))
        for f in flags if (f.code, (f.details or {}).get("kind")) not in SAVE_TRACE_KINDS)


# The provenance codes that a legitimate re-save pipeline also produces
# (signing, attaching Factur-X XML, a library that skips the field).
_PIPELINE_EXCUSABLE_CODES: frozenset[str] = frozenset({
    "META_DOCUMENT_MODIFIED", "STRUCT_XMP_EDITOR_MISMATCH", "META_NO_CREATION_DATE",
})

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

# Genres an issuer generates once and hands over untouched.
ISSUED_DOCUMENT_TYPES: frozenset[str] = frozenset({
    "invoice", "identity", "certificate", "attestation", "tax_document", "payslip",
    "bank_statement", "official_record",
})

# Signing a PDF appends a revision and rewrites ModDate: on a signed document,
# a date gap is the signature itself. INVALID and MODIFIED_AFTER_SIGNING
# are not an excuse.
_SIGNATURE_PRESENT_CODES: frozenset[str] = frozenset({
    "STRUCT_SIGNATURE_ISSUER_VERIFIED",
    "STRUCT_SIGNATURE_TRUSTED", "STRUCT_SIGNATURE_TRUSTED_EXPIRED",
    "STRUCT_SIGNATURE_NOT_TRUSTED", "STRUCT_SIGNATURE_UNVERIFIED",
    "STRUCT_SIGNATURE_SELF_SIGNED", "STRUCT_SIGNATURE_UNVERIFIABLE",
})


# The file's origin cannot be verified: an issued document re-printed through a
# virtual printer may be the issuer's own export or a screen edit printed again.
# Nothing proves tampering, so it is capped at REVIEW (never GENUINE), not forced
# into SUSPICIOUS. Measured 2026-11-12: 2 legit invoices use one (both already
# REVIEW for other reasons), and no suspicious corpus doc needs it.
#
# Same reasoning for PROVENANCE_WRITER_UNVERIFIED (2026-11-13): the bytes were
# laid out by a general-purpose tool (qpdf, pdftk, or PyMuPDF under a Producer name
# that cannot be checked). An issuer's own pipeline does that, and so does the
# one pass that erases an edit's traces. Measured then, for qpdf and PyMuPDF: 0 legit
# issued document carries it; all 12 rewritten copies of the 6 forgeries that scored GENUINE do.
UNVERIFIED_ORIGIN_CODES: frozenset[str] = frozenset({
    "META_VIRTUAL_PRINTER", "PROVENANCE_WRITER_UNVERIFIED",
    "META_PDF_EDITOR", "META_REOPENED_IN_DRAW", "CONTENT_REMADE_AFTER_ISSUE", "PROVENANCE_PDF_CONVERTED",
    "META_NAMES_ERASED",                    # an earlier version names other software
    "STRUCT_SIGNATURE_SELF_SIGNED",         # anyone can write any name in such a certificate
    "STRUCT_ACROBAT_MARK",                  # "COPIE" or a black box explains the last save,
                                            # not what may have been done before it
})


# The document contradicts itself, or announces something it does not hold. The
# issuer may have made the mistake, so nothing is proven: a person must look at
# it. One such finding is enough for that, while in the ledger a lone "high"
# weighs 1.5 nats and scores 92, GENUINE. Low-severity flags never count.
# The score then stops at evidence.CONTRADICTION_CEILING, lower than for a doubt
# on the origin; the WEIGHTLESS_KINDS below stay with those doubts.
CONTRADICTION_CODES: frozenset[str] = frozenset({
    "LAYOUT_VALUE_APART",                   # one value is not written like the rest of its page
    "PROVENANCE_PAGE_APART",                # one page was saved again, the rest of the file was not
    "READINGS_DIFFER",                      # the eye and the file do not find the same value
    "COHERENCE_IDENTIFIER",                 # a number whose own check digits are wrong
    "COHERENCE_BANK_DETAILS",               # RIB, IBAN and BIC are not of the same account
    "COHERENCE_SUM",                        # a list does not make its total, a balance does not follow
    "COHERENCE_CALENDAR",                   # 31 September, a wrong weekday, a number of days its dates do not make
    "COHERENCE_DATE",                       # a rate, a line, a name that did not exist on the day of the document
    "CONTENT_INCONSISTENT_REFERENCES",      # two numbers for one invoice
    "CONTENT_FOREIGN_IBAN_FR_ISSUER",       # a French company paid on a foreign account only
    "ARITH_XML_HIDDEN_IBAN",                # the same, and only the e-invoice XML says so
    "ARITH_XML_DOC_TYPE_MISMATCH",          # an invoice on the page, a credit note in its XML
    "CONTENT_INVALID_SIRET", "CONTENT_INVALID_SIREN", "CONTENT_INVALID_VAT",
    "CONTENT_INVALID_NIR", "CONTENT_INVALID_IBAN",
    "STRUCT_CLAIMED_SIG_MISSING",           # "signed electronically", no signature
    "TWOD_DOC_OTHER_DOCUMENT",              # a tax notice with the 2D-Doc of a bill
    "TWOD_DOC_FIELD_MISMATCH",              # a name, an IBAN, an amount that its 2D-Doc does not sign
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH",
    "VISUAL_QR_SUSPICIOUS_TLD",
    "VISUAL_GENERATOR_LEFTOVER",            # "null", "######", "«Adresse_2»" printed on the page
})

# Among them, the kinds (details["kind"]) that honest programs leave as well. They
# ask for a check and weigh nothing: a name printed by a server on a template is
# also seen by STRUCT_PAGE_TWO_WRITERS, and twice the same trace would accuse.
WEIGHTLESS_KINDS: frozenset[tuple[str, str]] = frozenset({
    ("LAYOUT_VALUE_APART", "font"),
    ("LAYOUT_VALUE_APART", "added"),
    ("LAYOUT_VALUE_APART", "letters"),
    ("PROVENANCE_PAGE_APART", "recompressed"),
})

# The 2D-Doc fields (details["di"]) that an honest page may write in a way
# twod_doc does not recognise: not found, they stay a hint in the ledger. Any
# other field, a new one included, asks for a check on its own.
LOOSE_TWOD_DOC_FIELDS: frozenset[str] = frozenset({
    "22", "25", "6A",                       # street, town, birthplace: "av.", "St Denis"
    "CALC", "INCOME_CHECK",                 # worked out by us, not signed
})


def _asks_for_a_check(flag: Flag, verified: bool) -> bool:
    """Whether this finding alone is a contradiction that denies GENUINE.

    A verified document (VERIFIED_DOCUMENT_CODES) excuses them, with two exceptions:
      - a field that contradicts its 2D-Doc: another code of the page may be the valid one;
      - a retyped text: a 2D-Doc signs a few fields, not the page (#444). A text it signs
        is "low" already (twod_doc/signed_text.py), and the caller sets aside what an
        issuer's signature of the whole file outweighs.

    Examples:
        >>> name = Flag("medium", "TWOD_DOC_FIELD_MISMATCH", "", {"di": "10"})
        >>> _asks_for_a_check(name, verified=True)
        True
        >>> _asks_for_a_check(replace(name, details={"di": "22"}), verified=False)
        False
    """
    if flag.severity == "low" or flag.code not in CONTRADICTION_CODES:
        return False
    if flag.code == "TWOD_DOC_FIELD_MISMATCH":
        return (flag.details or {}).get("di") not in LOOSE_TWOD_DOC_FIELDS
    return not verified or flag.code == "LAYOUT_VALUE_APART"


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


def proven_modification_codes(flags: list[Flag], document_type: str,
                              coverage_blind: bool = False,
                              einvoice_xml: bool = False) -> list[str]:
    """Return the flag codes proving the file is not the issuer's original.

    A non-empty result forces the SUSPICIOUS band (see
    evidence.PROVEN_MODIFICATION_CEILING), unless the file was only saved
    again (only_saved_again): then REVIEW. Low-severity flags never count:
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
    # falsified the invariant asserted at the top of this module. An MRZ that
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
