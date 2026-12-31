"""
Rich Template-Based Summary Generator for trustyfile.

Groups flags by user-facing themes (not modules) and produces a natural-feeling
two-part summary: a short verdict + a multi-sentence explanation.

All template-based — no LLM, free, instant, works offline.
"""

from collections.abc import Collection

from src import kind_sentences
from src.kind_sentences import kind_sentence
from src.models import AnalysisResult, AnalysisSummary, ModuleResult, Flag
from src.preview import with_regions_of
from src.scoring import collect_all_flags


# =============================================================================
# "WHAT NOW?" ADVICE — depends on the band AND on what kind of document it is
# =============================================================================
# The original copy was written for invoices: "do not pay or sign". Under an
# employer attestation, a tax notice or an ID card that advice is off-topic —
# nobody pays them; they are ACCEPTED into a rental, hiring or loan file, and
# the right check is with the organisation that issued them.
#
#   payment -> invoice                        : don't pay / don't sign
#   proof   -> attestation, certificate,
#              tax_document, payslip,
#              bank_statement, official_record,
#              identity                       : don't accept it; check with the issuer
#   generic -> everything else, incl. unknown : don't rely on it
#
# "unknown" is generic, not payment, on purpose: a neutral sentence under a
# misclassified invoice is mildly vague; "do not pay" under a CV is absurd.
NEXT_STEP_FAMILY: dict[str, str] = {
    "invoice": "payment",
    "attestation": "proof",
    "certificate": "proof",
    "tax_document": "proof",
    "payslip": "proof",
    "bank_statement": "proof",
    "official_record": "proof",
    "identity": "proof",
}


def next_step_key(band: str, document_type: str) -> str:
    """Translation key of the "What now?" sentence for a result.

    Args:
        band: GENUINE | REVIEW | SUSPICIOUS | UNVERIFIABLE.
        document_type: the classifier's label (src/models.py DocumentType).

    Returns:
        A key present in both translation files.

    Examples:
        >>> next_step_key("SUSPICIOUS", "invoice")
        'next_step_SUSPICIOUS'                 # the original invoice copy
        >>> next_step_key("SUSPICIOUS", "attestation")
        'next_step_SUSPICIOUS_proof'
        >>> next_step_key("REVIEW", "scientific")
        'next_step_REVIEW_generic'
        >>> next_step_key("UNVERIFIABLE", "attestation")
        'next_step_UNVERIFIABLE'               # "ask for the original PDF" fits every type
    """
    if band == "UNVERIFIABLE":
        return "next_step_UNVERIFIABLE"
    family = NEXT_STEP_FAMILY.get(document_type, "generic")
    if family == "payment":
        return f"next_step_{band}"  # keys predate the families; kept as-is
    return f"next_step_{band}_{family}"


# =============================================================================
# THEME DEFINITIONS
# =============================================================================

# Each flag code is mapped to a user-facing theme.
# Themes group related findings so the summary reads naturally.
FLAG_THEME_MAP: dict[str, str] = {
    # origin: online converters, AI tools, suspicious software
    "META_AI_GENERATED": "origin",
    "META_ONLINE_CONVERTER": "origin",
    "META_SUSPICIOUS_PRODUCER": "origin",
    "META_PDF_EDITOR": "origin",
    "META_REOPENED_IN_DRAW": "origin",
    "CONTENT_REMADE_AFTER_ISSUE": "origin",
    "META_NO_METADATA": "origin",
    "META_NO_PRODUCER": "origin",
    "META_NO_CREATION_DATE": "origin",
    "META_MALFORMED_DATE": "origin",
    "META_VIRTUAL_PRINTER": "origin",
    "META_IMAGE_EDITOR": "origin",
    "META_IMAGE_CONVERSION": "origin",
    "PROVENANCE_PRODUCER_MISMATCH": "origin",
    "PROVENANCE_LAUNDERED": "origin",
    "PROVENANCE_FILE_REWRITTEN": "origin",
    "PROVENANCE_WRITER_UNVERIFIED": "origin",

    # tampering: incremental edits, paste artifacts, font mixing, deleted objects
    "STRUCT_INCREMENTAL_UPDATES": "tampering",
    "STRUCT_DELETED_OBJECTS": "tampering",
    "STRUCT_HIDDEN_MODIFICATION": "tampering",
    "FONTS_EXCESSIVE_DIVERSITY": "tampering",
    "FONTS_HIGH_DIVERSITY": "tampering",
    "FONTS_MIXED_SUBSETS": "tampering",
    "FONTS_MIDLINE_CHANGE": "tampering",
    "FONTS_MIDWORD_CHANGE": "tampering",
    "FONTS_TOUNICODE_DIGIT_COLLISION": "tampering",
    "FONTS_DUPLICATE_MICRO_SUBSET": "tampering",
    "FONTS_CROSSLINE_RARE_VALUE_FAMILY": "tampering",
    "IMAGES_PASTE_NOISE_ANOMALY": "tampering",

    # tampering: opaque-box cover-and-retype / edit-trace overlays (Phase 2)
    "OVERLAY_COVER_AND_RETYPE": "tampering",
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED": "tampering",
    "OVERLAY_OPAQUE_FILL_OVER_TEXT": "tampering",
    "OVERLAY_CONFLICTING_TEXT": "tampering",
    "OVERLAY_REVISION_VALUE_CHANGED": "tampering",
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED": "tampering",
    "OVERLAY_REVISION_TEXT_CHANGED": "tampering",
    "OVERLAY_IMAGE_OVER_VALUE": "tampering",
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE": "tampering",
    "OVERLAY_IMAGE_OVER_TEXT": "tampering",
    "OVERLAY_DUPLICATED_TEXT": "tampering",
    "OVERLAY_FREEHAND_DRAWING": "tampering",
    "OVERLAY_ANNOTATION_OVER_VALUE": "tampering",
    "OVERLAY_VECTOR_OUTLINED_TOTAL": "tampering",
    "STRUCT_MARKUP_ANNOTATIONS": "tampering",
    "STRUCT_ACROBAT_TEXT_EDIT": "tampering",
    "STRUCT_EDITOR_MARKER": "tampering",
    "STRUCT_EMPTY_TEXT_OPERATOR": "tampering",
    "STRUCT_OTHER_PAGE_VERSION": "tampering",
    "STRUCT_HIDDEN_PAGE": "tampering",
    "STRUCT_ATTACHED_OTHER_VERSION": "tampering",
    "STRUCT_FORM_VALUE_MISMATCH": "tampering",
    "STRUCT_FORM_BOX_MISMATCH": "tampering",
    "STRUCT_FORM_TOTAL_MISMATCH": "tampering",
    "STRUCT_FORM_VALUE_TOO_LONG": "tampering",

    # tampering: invisible text that conflicts with or is injected beside the
    # visible page content (an extraction-vs-display mismatch)
    "INVISIBLE_TEXT_VALUE_CONFLICT": "tampering",
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED": "tampering",
    "INVISIBLE_TEXT_INJECTION": "tampering",

    # tampering: arithmetic inconsistencies (e-invoice numbers that don't add up)
    "ARITH_XML_INTERNAL_INCONSISTENT": "tampering",
    "ARITH_XML_VISIBLE_MISMATCH": "tampering",
    "ARITH_IBAN_MISMATCH": "tampering",
    "ARITH_XML_DOC_TYPE_MISMATCH": "tampering",
    "ARITH_VISIBLE_TOTALS_MISMATCH": "tampering",
    "ARITH_VISIBLE_VAT_RATE_MISMATCH": "tampering",
    "ARITH_VISIBLE_LINES_MISMATCH": "tampering",
    "ARITH_XML_CONSISTENT": "tampering",       # genuine-direction; bullets skip it

    # tampering: payslip figures that contradict each other
    "PAYSLIP_NET_MISMATCH": "tampering",
    "PAYSLIP_PAS_RATE_MISMATCH": "tampering",
    "PAYSLIP_TRANSFER_MISMATCH": "tampering",
    "PAYSLIP_NET_EXCEEDS_GROSS": "tampering",
    "PAYSLIP_GROSS_CONTRIB_MISMATCH": "tampering",
    "PAYSLIP_TAXABLE_EXCEEDS_CUMUL": "tampering",
    "ARITH_BANK_TOTALS_MISMATCH": "tampering",
    "ARITH_BANK_BALANCE_MISMATCH": "tampering",
    "CONTENT_AMOUNT_WORDS_MISMATCH": "tampering",
    "PAYSLIP_PAID_BEFORE_PERIOD": "tampering",

    # tampering: signed 2D-Doc barcode vs visible text consistency
    "TWOD_DOC_FIELD_MISMATCH": "tampering",
    "TWOD_DOC_CONSISTENT": "tampering",        # genuine-direction; bullets skip it
    "TWOD_DOC_SIGNATURE_VALID": "tampering",   # hard genuine-direction; bullets skip it
    "TWOD_DOC_SIGNATURE_INVALID": "tampering",

    # tampering: modification time gap, impossible dates in metadata
    "META_DOCUMENT_MODIFIED": "tampering",
    "META_DOCUMENT_REPAIRED": "tampering",
    "META_FUTURE_CREATION_DATE": "tampering",
    "META_IMPOSSIBLE_DATES": "tampering",

    # tampering: Error Level Analysis (image re-compression forensics)
    "FORENSICS_ELA_MAJOR_EDIT": "tampering",
    "FORENSICS_ELA_MINOR_EDIT": "tampering",

    # dates: content-level date inconsistencies (anachronisms, future dates in text)
    "CONTENT_FAR_FUTURE_DATE": "dates",
    "CONTENT_VERY_OLD_DATE": "dates",
    "CONTENT_ANACHRONISM_SERVICE": "dates",
    "CONTENT_ANACHRONISM_DUE": "dates",
    "CONTENT_ANACHRONISM_ORDER": "dates",
    "CONTENT_FUTURE_DOCUMENT_DATE": "dates",
    "CONTENT_DATE_CREATION_MISMATCH": "dates",
    "CONTENT_EXPIRED_DOCUMENT": "dates",

    # identity: invalid SIRET/SIREN/VAT, company mismatch
    "CONTENT_INVALID_SIRET": "identity",
    "CONTENT_INVALID_IBAN": "identity",
    "CONTENT_FOREIGN_IBAN_FR_ISSUER": "identity",
    "ARITH_XML_HIDDEN_IBAN": "identity",
    "CONTENT_INVALID_NIR": "identity",
    "CONTENT_INVALID_SIREN": "identity",
    "CONTENT_INVALID_VAT": "identity",
    "CONTENT_SIREN_VAT_MISMATCH": "identity",
    "CONTENT_MISSING_COMPANY_ID": "identity",
    "CONTENT_INCONSISTENT_REFERENCES": "identity",
    "CONTENT_REFERENCE_DATE_MISMATCH": "identity",
    "EXTERNAL_SIRET_NOT_FOUND": "identity",
    "EXTERNAL_SIREN_NOT_FOUND": "identity",
    "EXTERNAL_COMPANY_CLOSED": "identity",
    "EXTERNAL_COMPANY_NAME_MISMATCH": "identity",
    "EXTERNAL_VAT_INVALID": "identity",
    "EXTERNAL_SIRET_VERIFICATION_FAILED": "identity",
    "EXTERNAL_SIREN_VERIFICATION_FAILED": "identity",
    "EXTERNAL_VAT_VERIFICATION_FAILED": "identity",

    # identity (MRZ family — machine-readable zone of ID documents)
    "MRZ_DOC_NUMBER_CHECK_FAIL": "identity",
    "MRZ_DOB_CHECK_FAIL": "identity",
    "MRZ_DOB_IMPOSSIBLE": "identity",
    "MRZ_EXPIRY_CHECK_FAIL": "identity",
    "MRZ_DOCUMENT_EXPIRED": "identity",
    "MRZ_OPTIONAL_CHECK_FAIL": "identity",
    "MRZ_FINAL_CHECK_FAIL": "identity",
    "MRZ_INVALID_SEX": "identity",
    "MRZ_DOC_TYPE_UNEXPECTED": "identity",
    "MRZ_PASSPORT_TYPE_UNUSUAL": "identity",
    "MRZ_ISSUER_FORMAT_INVALID": "identity",
    "MRZ_NAME_FORMAT_INVALID": "identity",
    "MRZ_NATIONALITY_FORMAT_INVALID": "identity",
    "MRZ_DOC_NUMBER_FORMAT_INVALID": "identity",
    "MRZ_CNI_TYPE_UNEXPECTED": "identity",
    "MRZ_CNI_OPTIONAL2_NOT_EMPTY": "identity",
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH": "identity",
    "MRZ_US_VALIDITY_PERIOD_UNEXPECTED": "identity",
    "MRZ_VALIDITY_PERIOD_UNUSUAL": "identity",

    # identity verification (external registries / account numbers)
    "EXTERNAL_IBAN_INVALID": "identity",
    "EXTERNAL_IBAN_VERIFICATION_FAILED": "identity",

    # visual: QR mismatches, watermarks
    "VISUAL_QR_URL_SHORTENER": "visual",
    "VISUAL_QR_SUSPICIOUS_TLD": "visual",
    "VISUAL_QR_DOMAIN_MISMATCH": "visual",
    "VISUAL_QR_EPC_IBAN_MISMATCH": "tampering",
    "VISUAL_QR_AMOUNT_MISMATCH": "tampering",
    "VISUAL_QR_EPC_AMOUNT_MISMATCH": "tampering",
    "VISUAL_QR_EPC_KEPT_MISMATCH": "tampering",
    "VISUAL_CONVERTER_WATERMARK": "visual",

    # images: screenshots, image-only PDFs, compression issues
    "IMAGES_SCREENSHOT_DETECTED": "images",
    "IMAGES_EXCESSIVE_COUNT": "images",
    "IMAGES_NO_IMAGES": "images",
    "IMAGES_IMAGE_ONLY_PDF": "images",
    "IMAGES_MOSTLY_IMAGE_PDF": "images",
    "IMAGES_EXIF_DATE_AFTER_DOC": "images",
    "IMAGES_EXIF_EDITOR_SOFTWARE": "images",

    # security: JavaScript, embedded files, hidden annotations
    "STRUCT_JAVASCRIPT_DETECTED": "security",
    "STRUCT_HIDDEN_ANNOTATIONS": "security",
    "STRUCT_SUSPICIOUS_ANNOTATIONS": "security",
    "STRUCT_EMBEDDED_FILES": "security",
    "STRUCT_ATTACHMENT_REPLACED": "tampering",
    "STRUCT_EINVOICE_XML_MISSING": "tampering",
    "STRUCT_ACROFORM_DETECTED": "security",
    "STRUCT_XMP_EDITOR_MISMATCH": "tampering",
    "STRUCT_XMP_DATE_MISMATCH": "tampering",
    "STRUCT_DATE_AFTER_LAST_SAVE": "tampering",
    "STRUCT_KEPT_TEXT_DIFFERS": "tampering",
    "STRUCT_PAGE_TWO_WRITERS": "tampering",

    # fonts (standalone, not tampering-level)
    "FONTS_SYSTEM_FONTS": "fonts",
    "FONTS_NOT_EMBEDDED": "fonts",

    # signature — positive codes (TRUSTED*, UNVERIFIED) are low severity and
    # filtered out of bullets by the low-severity skip; negative ones
    # (NOT_TRUSTED, UNVERIFIABLE, INVALID) surface as bullets like any finding.
    "STRUCT_SIGNATURE_ISSUER_VERIFIED": "signature",  # hard genuine-direction; bullets skip it
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING": "tampering",
    "STRUCT_SIGNATURE_REMOVED": "tampering",
    "STRUCT_SIGNATURE_TRUSTED": "signature",
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED": "signature",
    "STRUCT_SIGNATURE_UNVERIFIED": "signature",
    "STRUCT_SIGNATURE_NOT_TRUSTED": "signature",
    "STRUCT_SIGNATURE_SELF_SIGNED": "signature",
    "STRUCT_SIGNATURE_UNVERIFIABLE": "signature",
    "STRUCT_SIGNATURE_INVALID": "signature",
    "STRUCT_CLAIMED_SIG_MISSING": "signature",

    # other (pipeline-status codes — not a finding about the document itself)
    "EXTRACTION_FAILED": "other",
    "MODULE_ERROR": "other",
    "COVERAGE_NO_TEXT_LAYER": "other",

    # families with one sentence per kind (src/kind_sentences.py)
    **kind_sentences.THEMES,
}


# =============================================================================
# SENTENCE TEMPLATES
# =============================================================================

# Each flag code maps to a function that takes a Flag and returns a sentence.
# Using lambdas for simple cases, regular functions for complex ones.
# If a flag code is missing here, we fall back to flag.message.

def _get_converter_name(flag: Flag) -> str:
    """Extract the converter/tool name from flag details, spelled as the file spells it.

    The metadata module matches tools by a lowercase keyword ("ilovepdf");
    the reader should see the name the producer string carries ("iLovePDF").

    Example:
        details {"detected_tool": "ilovepdf", "producer": "iLovePDF"} -> "iLovePDF"
    """
    if not flag.details:
        return "an unknown tool"
    tool = flag.details.get("detected_tool")
    if not tool:
        return flag.details.get("producer", "an unknown tool")
    for field in ("producer", "creator"):
        written = flag.details.get(field) or ""
        start = written.lower().find(tool.lower())
        if start >= 0:
            return written[start:start + len(tool)]
    return tool


def _rewrite_names(flag: Flag) -> tuple[str, str]:
    """Return (engine, stated software) for the two rewrite-engine codes.

    Example:
        details {"engine": "PyMuPDF", "claimed_producer": "Adobe PDF Library 19.8"}
        -> ("PyMuPDF", "Adobe PDF Library 19.8")
    """
    details = flag.details or {}
    engine = details.get("engine") or "a PDF library"
    stated = (details.get("first_writer") or details.get("claimed_producer")
              or details.get("claimed_creator") or "").strip()
    return engine, stated


def _writer_unverified_en(flag: Flag) -> str:
    """English sentence for PROVENANCE_WRITER_UNVERIFIED, one per reason."""
    engine, stated = _rewrite_names(flag)
    reason = (flag.details or {}).get("reason")
    if reason == "rewritten" and stated:
        return (f"This file was saved again by {engine} after {stated} produced it. "
                f"Legitimate tools do that, and so does someone hiding an edit, "
                f"so its origin cannot be checked.")
    if reason == "unknown_name" and stated:
        return (f"This file was written by {engine}, a general-purpose PDF tool, "
                f"under the name {stated}, so its origin cannot be checked.")
    return (f"This file was written by {engine}, a general-purpose PDF tool, "
            f"and names no software, so its origin cannot be checked.")


def _writer_unverified_fr(flag: Flag) -> str:
    """French sentence for PROVENANCE_WRITER_UNVERIFIED, one per reason."""
    engine, stated = _rewrite_names(flag)
    if engine == "a PDF library":
        engine = "une bibliothèque PDF"
    reason = (flag.details or {}).get("reason")
    if reason == "rewritten" and stated:
        return (f"Ce fichier a été réenregistré par {engine} après sa création par "
                f"{stated}. Des outils légitimes le font, une personne qui masque "
                f"une retouche aussi : son origine ne peut pas être vérifiée.")
    if reason == "unknown_name" and stated:
        return (f"Ce fichier a été écrit par {engine}, un outil PDF "
                f"généraliste, sous le nom {stated} : son origine ne peut pas "
                f"être vérifiée.")
    return (f"Ce fichier a été écrit par {engine}, un outil PDF "
            f"généraliste, et ne nomme aucun logiciel : son origine ne peut pas "
            f"être vérifiée.")


def _revisions_sentence(edit_count: object, lang: str) -> str:
    """STRUCT_INCREMENTAL_UPDATES as "title : description", plural-aware.

    Example:
        (3, "fr") -> "3 révisions enregistrées dans le fichier : le PDF a été
                      modifié et réenregistré après sa création."
    """
    if lang == "fr":
        if not isinstance(edit_count, int):
            count = "Plusieurs révisions enregistrées"
        elif edit_count == 1:
            count = "1 révision enregistrée"
        else:
            count = f"{edit_count} révisions enregistrées"
        return f"{count} dans le fichier : le PDF a été modifié et réenregistré après sa création."
    if not isinstance(edit_count, int):
        count = "Several revisions"
    elif edit_count == 1:
        count = "1 revision"
    else:
        count = f"{edit_count} revisions"
    return f"{count} saved in the file: the PDF was edited and saved again after its creation."


def _references_sentence(references: list[str] | None, lang: str) -> str:
    """CONTENT_INCONSISTENT_REFERENCES: how many numbers, then the first five by name.

    Sorted because the numbers come from a set: same document, same sentence.

    Example:
        (["INV-2", "INV-1"], "en") -> "The document contains 2 different reference
                                       numbers (INV-1, INV-2), which is suspicious."
    """
    numbers = sorted(references or [])
    names = ", ".join(numbers[:5]) + (", …" if len(numbers) > 5 else "")
    named = f" ({names})" if numbers else ""
    if lang == "fr":
        return (f"Le document contient {len(numbers) or 'plusieurs'} numéros de référence "
                f"différents{named}, ce qui est suspect.")
    return (f"The document contains {len(numbers) or 'multiple'} different reference "
            f"numbers{named}, which is suspicious.")


def _first(flag: Flag) -> dict:
    """The first place a flag points at: the sentence quotes one example.

    Example:
        details {"instances": [{"name": "total", ...}, ...]} -> {"name": "total", ...}
    """
    return flag.details["instances"][0]


def _named(flag: Flag, before: str, after: str) -> str:
    """The name of what the flag points at between its quotes, nothing when it has no name."""
    return f"{before}{flag.details['name']}{after}" if flag.details["name"] else ""


# What is younger than the last save (STRUCT_DATE_AFTER_LAST_SAVE), when it is not a date written in the file
_LATER_EN = {
    "font": "a font it contains{name} was built later",
    "colour profile": "the colour profile it contains was made later",
    "toolkit": "the tool that wrote its properties{name} was built later",
    "software": "the software it names{name} came out later",
}
# Where a kept text was found (src/modules/structure/kept_text.py).
_KEPT_TEXT_EN = {
    "drawing": "a line of text switched off in its drawing instructions",
    "screen reader text": "a text meant for screen readers",
    "form data": "a total in the data of its form",
    "property": "a total in its properties",
    "earlier title": "an earlier title",
}


def _count(number, singular: str, plural: str = "") -> str:
    """
    A number with its word, in the singular or the plural.

    Args:
        number: An int, or "?" when the finding does not give it.
        singular: The word for one.
        plural: The word for several; by default the singular plus "s".

    Example:
        _count(1, "jour") -> "1 jour"; _count(3, "day") -> "3 days"
    """
    return f"{number} {singular if number == 1 else plural or singular + 's'}"


def _decimal_fr(value: float) -> str:
    """One decimal at most, with a comma: 1.8 -> "1,8", 2.0 -> "2"."""
    return f"{round(value, 1):g}".replace(".", ",")

SENTENCE_TEMPLATES: dict[str, callable] = {
    **{code: lambda f: kind_sentence(f, "en") for code in kind_sentences.SENTENCES},
    # --- origin ---
    "META_AI_GENERATED": lambda f: (
        f"The document was generated by {_get_converter_name(f)}, an AI tool."
    ),
    "META_ONLINE_CONVERTER": lambda f: (
        f"Processed by {_get_converter_name(f)}, an online editor: a document "
        f"normally comes from its issuer's software, not from a web editor."
    ),
    "CONTENT_REMADE_AFTER_ISSUE": lambda f: (
        f"The file was written {f.details['gap_days']} days after the date of the document, "
        f"by {f.details['producer']}, a program that turns a PDF into another one."
    ),
    "META_REOPENED_IN_DRAW": lambda f: (
        f"The document was exported by {_get_converter_name(f)}, which opens a PDF to change it."
    ),
    "META_PDF_EDITOR": lambda f: (
        f"The document was saved by {_get_converter_name(f)}, a program made to change PDF files."
    ),
    "META_SUSPICIOUS_PRODUCER": lambda f: (
        f"The document was created with {_get_converter_name(f)}, "
        f"which is unusual for a professional document."
    ),
    "META_NO_METADATA": lambda f: (
        "The document metadata has been completely stripped, "
        "which may indicate an attempt to hide its origin."
    ),
    "META_NO_PRODUCER": lambda f: (
        "No software information is present in the document metadata."
    ),
    "META_VIRTUAL_PRINTER": lambda f: (
        "The file was printed to PDF through a virtual printer: it is a re-print, "
        "not the file the issuer's software wrote, so its origin cannot be checked."
    ),
    # --- 2026-11-12: codes that had no sentence and showed the raw English
    # module message, also on the French page.
    "ARITH_XML_CONSISTENT": lambda f: (
        "The e-invoice data embedded in the file matches the visible page"
        + (" (total checked)" if (f.details or {}).get("total_verified") else "")
        + (" (IBAN checked)" if (f.details or {}).get("iban_verified") else "") + "."
    ),
    "FONTS_NOT_EMBEDDED": lambda f: (
        "Some fonts are not embedded in the file "
        f"({', '.join((f.details or {}).get('non_embedded_fonts', []))}): common "
        "with office software."
    ),
    "FONTS_SYSTEM_FONTS": lambda f: (
        "The document uses common system fonts "
        f"({', '.join((f.details or {}).get('system_fonts', []))}), like most "
        "office software."
    ),
    "IMAGES_EXCESSIVE_COUNT": lambda f: (
        f"The document holds many images ({(f.details or {}).get('image_count', '?')} "
        f"for {_count((f.details or {}).get('page_count', '?'), 'page')})."
    ),
    "META_DOCUMENT_REPAIRED": lambda f: (
        "The file's internal structure was broken and had to be repaired to open: "
        "a sloppy generator, or bytes edited by hand."
    ),
    "STRUCT_ACROFORM_DETECTED": lambda f: (
        f"The PDF contains {_count((f.details or {}).get('total_count', '?'), 'fillable form field')}: "
        "anyone who opens it can change their values."
    ),
    "STRUCT_SIGNATURE_ISSUER_VERIFIED": lambda f: (
        "The document is signed by the company it names, with an EU-trusted "
        f"certificate ({(f.details or {}).get('signer', 'unknown signer')}), "
        "and nothing changed since it was signed."
    ),
    "STRUCT_SIGNATURE_TRUSTED": lambda f: (
        "The document carries a valid EU-trusted digital signature "
        f"({(f.details or {}).get('signer', 'unknown signer')})."
    ),
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED": lambda f: (
        "The document carries an EU-trusted digital signature "
        f"({(f.details or {}).get('signer', 'unknown signer')}); its certificate "
        "may have expired since."
    ),
    "STRUCT_SIGNATURE_UNVERIFIED": lambda f: (
        "The document carries a digital signature, but it could not be checked here."
    ),
    "META_MALFORMED_DATE": lambda f: (
        f"A date in the file's properties is not a date "
        f"({(f.details or {}).get('value', '')}): no software writes that, "
        "a hand edit does."
    ),
    "META_NO_CREATION_DATE": lambda f: (
        "The file keeps a modification date but its creation date was removed: "
        "another tool rebuilt it."
        if f.severity == "high" else
        "The file records no creation date."
    ),
    "STRUCT_MARKUP_ANNOTATIONS": lambda f: (
        "Someone drew, highlighted or wrote on the document after it was issued."
    ),
    "STRUCT_ACROBAT_TEXT_EDIT": lambda f: (
        "Text in this document was changed with Adobe Acrobat's text editing tool."
    ),
    "STRUCT_EDITOR_MARKER": lambda f: (
        f"Content was added or changed on this document with "
        f"{', '.join(sorted((f.details or {}).get('editors') or [])) or 'a PDF editor'}, "
        f"which left its mark in the page."
    ),
    "STRUCT_EMPTY_TEXT_OPERATOR": lambda f: (
        "Text was deleted from this document with a PDF editor: the instruction "
        "that drew it is still in the page, emptied."
    ),
    "STRUCT_OTHER_PAGE_VERSION": lambda f: (
        f"The file still holds another version of the page, which no reader shows: it says "
        f"\"{_first(f)['old']}\" where the page says \"{_first(f)['new']}\"."
    ),
    "STRUCT_HIDDEN_PAGE": lambda f: (
        f"The file holds a page that no reader shows any more. It starts with: "
        f"\"{f.details['text']}\"."
    ),
    "STRUCT_ATTACHED_OTHER_VERSION": lambda f: (
        f"A PDF attached to this file is the same document with other values: it says "
        f"\"{_first(f)['old']}\" where the page says \"{_first(f)['new']}\"."
    ),
    "STRUCT_FORM_VALUE_MISMATCH": lambda f: (
        f"The form field \"{_first(f)['name']}\" shows \"{_first(f)['shown']}\" on the page, "
        f"but the file stores \"{_first(f)['stored']}\"."
    ),
    "STRUCT_FORM_BOX_MISMATCH": lambda f: (
        f"The box \"{_first(f)['name']}\" is ticked on the page, but the file stores it "
        f"as not ticked."
    ),
    "STRUCT_FORM_TOTAL_MISMATCH": lambda f: (
        f"The form computes the field \"{_first(f)['name']}\" itself: its fields add up to "
        f"{_first(f)['stored']}, but it holds {_first(f)['shown']}."
    ),
    "STRUCT_FORM_VALUE_TOO_LONG": lambda f: (
        f"The form field \"{_first(f)['name']}\" holds \"{_first(f)['shown']}\", longer than "
        f"the {_first(f)['stored']} characters it accepts: it was not typed in the form."
    ),
    "OVERLAY_DUPLICATED_TEXT": lambda f: (
        "A line of text was pasted a second time on top of itself."
    ),
    "OVERLAY_FREEHAND_DRAWING": lambda f: (
        "A hand-drawn stroke was merged into the page."
    ),
    "META_IMAGE_EDITOR": lambda f: (
        "The document was produced with an image editor "
        f"({f.details.get('producer') or f.details.get('creator') or 'unknown tool'}) "
        "rather than an office or business tool."
        if f.details else
        "The document was produced with an image editor rather than an "
        "office or business tool."),
    "META_IMAGE_CONVERSION": lambda f: (
        "The document was converted from an image, which erases the original "
        "text layer and its history."),

    # --- tampering ---
    "STRUCT_INCREMENTAL_UPDATES": lambda f: (
        "The PDF was saved again after its creation, but its pages look exactly "
        "like the original: only metadata or attachments changed."
        if f.details and f.details.get('visible_content_changed') is False
        else "The PDF was written in several saves, starting from a blank page."
        if f.details and f.details.get('original_blank')
        else _revisions_sentence(f.details.get('edit_count'), "en")
        if f.details else "The PDF has been edited after its initial creation."
    ),
    "STRUCT_DELETED_OBJECTS": lambda f: (
        "The PDF contains deleted objects (ghost data), suggesting content "
        "was removed but traces remain."
    ),
    "STRUCT_HIDDEN_MODIFICATION": lambda f: (
        "The file was saved again without updating its modification date, but "
        "no existing content was altered."
        if f.details and f.details.get('nothing_altered')
        else "The file was edited after its creation, but its modification date "
             "was left unchanged — as if to hide the edit."),
    "FONTS_EXCESSIVE_DIVERSITY": lambda f: (
        f"The document uses {f.details.get('font_count', 'many')} different fonts, "
        f"which is unusual for a professional document."
        if f.details else "The document uses an excessive number of fonts."
    ),
    "FONTS_HIGH_DIVERSITY": lambda f: (
        f"The document uses {f.details.get('font_count', 'several')} different fonts, "
        f"more than typical for a professional document."
        if f.details else "The document uses more fonts than typical."
    ),
    "FONTS_MIXED_SUBSETS": lambda f: (
        f"The font \"{f.details.get('font_name', 'unknown')}\" appears in both "
        f"subset and full forms, which can indicate text editing."
        if f.details else "A font appears in mixed forms, suggesting editing."
    ),
    "FONTS_MIDLINE_CHANGE": lambda f: (
        f"A font change was detected mid-line, suggesting text was edited after creation."
    ),
    "FONTS_MIDWORD_CHANGE": lambda f: (
        "Part of a word is written in a different font, as if those characters "
        "had been retyped over the original."
    ),
    "FONTS_TOUNICODE_DIGIT_COLLISION": lambda f: (
        "The letter's template still holds an older version of the letter, which is "
        "not visible. The values signed by its 2D-Doc match the page."
        if f.details and f.details.get('letter_template')
        else f"The page shows a {f.details['hits'][0]['shown']}, but the file says it is a "
        f"{f.details['hits'][0]['read']}: what you see is not what software reads."
        if f.details and f.details.get('hits')
        else "Some digits on the page are not the ones software reads in the file."
    ),
    "FONTS_DUPLICATE_MICRO_SUBSET": lambda f: (
        f"\"{f.details['hits'][0]['text']}\" is written with its own copy of the font, "
        f"as if it had been retyped."
        if f.details and f.details.get('hits')
        else "An amount is written with its own copy of the font, as if it had been retyped."
    ),
    "FONTS_CROSSLINE_RARE_VALUE_FAMILY": lambda f: (
        f"\"{f.details['hits'][0]['text']}\" is not in the same font as its label "
        f"\"{f.details['hits'][0]['label']}\", as if the value had been retyped."
        if f.details and f.details.get('hits')
        else "A value is not in the same font as its label, as if it had been retyped."
    ),
    "IMAGES_PASTE_NOISE_ANOMALY": lambda f: (
        "A region of the document shows abnormal noise patterns consistent "
        "with a copy-paste operation."
    ),
    "OVERLAY_COVER_AND_RETYPE": lambda f: (
        f"A value appears to have been covered and replaced: "
        f"\"{f.details.get('covered', '')}\" was hidden and "
        f"\"{f.details.get('replacement', '')}\" placed over it."
        if f.details and f.details.get('covered') is not None
        else "A value appears to have been covered by a box and retyped over it."
    ),
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED": lambda f: (
        f"A value was covered and replaced: "
        f"\"{f.details.get('covered', '')}\" was hidden and "
        f"\"{f.details.get('replacement', '')}\" placed over it. This is "
        f"corroborated by the document's Producer/Creator, which shows it "
        f"was saved by an interactive editing tool."
        if f.details and f.details.get('covered') is not None
        else ("A value was covered by a box and retyped over it, corroborated "
              "by the document's Producer/Creator showing an interactive "
              "editing tool was used.")
    ),
    "OVERLAY_OPAQUE_FILL_OVER_TEXT": lambda f: (
        f"An opaque box covers still-present text "
        f"(\"{f.details.get('hidden', '')}\"), which remains recoverable underneath."
        if f.details and f.details.get('hidden')
        else "An opaque box covers text that is still recoverable underneath it."
    ),
    "OVERLAY_CONFLICTING_TEXT": lambda f: (
        "The letter's template still holds an older version of the letter, which is "
        "not visible. The values signed by its 2D-Doc match the page."
        if f.details and f.details.get('letter_template')
        else "Two conflicting values overlap at the same position, "
        "suggesting the original value was retyped."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED": lambda f: (
        f"A value changed between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\"."
        if f.details and f.details.get('old_value') is not None
        else "A value changed between two saved revisions of this document."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED": lambda f: (
        f"A value changed between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\". This is corroborated by the "
        f"revision that made the change having been saved by an interactive "
        f"editing tool."
        if f.details and f.details.get('old_value') is not None
        else ("A value changed between two saved revisions of this document, "
              "corroborated by the changing revision having been saved by an "
              "interactive editing tool.")
    ),
    "OVERLAY_REVISION_TEXT_CHANGED": lambda f: (
        f"The mention \"{f.details['old_value']}\" was removed between two saved "
        f"revisions of this document."
        if f.details and f.details.get('old_value') and not f.details.get('new_value') else
        f"Text was rewritten between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\"."
        if f.details and f.details.get('old_value') is not None
        else "Text was rewritten between two saved revisions of this document."
    ),
    "OVERLAY_ANNOTATION_OVER_VALUE": lambda f: (
        f"Someone typed \"{f.details['new_value']}\" over \"{f.details['old_value']}\", "
        f"which the page still holds underneath."
    ),
    "OVERLAY_VECTOR_OUTLINED_TOTAL": lambda f: (
        "The total to pay is drawn as shapes, not written: no text stands behind "
        "its digits, unlike the rest of the page."
    ),
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE": lambda f: (
        f"A picture shows \"{f.details['new_value']}\" over \"{f.details['old_value']}\", "
        f"which the page still holds underneath."
    ),
    "OVERLAY_IMAGE_OVER_VALUE": lambda f: (
        f"An image is placed over a still-present value "
        f"(\"{f.details.get('covered', '')}\"), which remains recoverable "
        f"underneath it."
        if f.details and f.details.get('covered')
        else "An image is placed over a value that is still recoverable underneath it."
    ),
    "OVERLAY_IMAGE_OVER_TEXT": lambda f: (
        f"An image is placed over still-present text "
        f"(\"{f.details.get('covered', '')}\"), which remains recoverable "
        f"underneath it."
        if f.details and f.details.get('covered')
        else "An image is placed over text that is still recoverable underneath it."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT": lambda f: (
        f"An invisible copy of a value disagrees with what is shown on the "
        f"page: hidden text reads \"{f.details.get('instances', [{}])[0].get('hidden', '')}\" "
        f"while the visible text reads "
        f"\"{f.details.get('instances', [{}])[0].get('visible', '')}\" — a reader "
        f"extracting the text would get a different value than what a human sees."
        if f.details and f.details.get('instances')
        else "An invisible copy of a value disagrees with what is shown on the page."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED": lambda f: (
        f"An invisible copy of a value disagrees with what is shown on the "
        f"page: hidden text reads \"{f.details.get('instances', [{}])[0].get('hidden', '')}\" "
        f"while the visible text reads "
        f"\"{f.details.get('instances', [{}])[0].get('visible', '')}\". This is "
        f"corroborated by the document's Producer/Creator, which shows it was "
        f"saved by an interactive editing tool."
        if f.details and f.details.get('instances')
        else ("An invisible copy of a value disagrees with what is shown on the "
              "page, corroborated by the document's Producer/Creator showing an "
              "interactive editing tool was used.")
    ),
    "INVISIBLE_TEXT_INJECTION": lambda f: (
        f"Invisible value-bearing text "
        f"(\"{f.details.get('instances', [{}])[0].get('hidden', '')}\") is hidden "
        f"in a blank area of the page."
        if f.details and f.details.get('instances')
        else "Invisible value-bearing text is hidden in a blank area of the page."
    ),
    "PROVENANCE_PRODUCER_MISMATCH": lambda f: (
        f"The PDF's internal structure matches "
        f"{(f.details or {}).get('structural_tool', 'a conversion tool').replace('_', ' ')}, "
        f"which contradicts the software named in its metadata."
    ),
    "PROVENANCE_LAUNDERED": lambda f: (
        f"The PDF's internal structure shows it was rewritten by "
        f"{(f.details or {}).get('structural_tool', 'a conversion tool').replace('_', ' ')}, "
        f"but the Producer metadata was stripped."
    ),
    "PROVENANCE_FILE_REWRITTEN": lambda f: (
        f"The metadata says this file comes from {_rewrite_names(f)[1] or 'another software'}, "
        f"but the file was written by {_rewrite_names(f)[0]}: it was saved again "
        f"after it was issued, which erases the traces an edit leaves."
    ),
    "PROVENANCE_WRITER_UNVERIFIED": _writer_unverified_en,
    "ARITH_VISIBLE_TOTALS_MISMATCH": lambda f: (
        f"The invoice does not add up: {f.details['net']:,.2f} before tax plus "
        f"{f.details['vat']:,.2f} of VAT gives {f.details['expected']:,.2f}, but the total "
        f"shown is {f.details['gross']:,.2f}."
        if f.details["vat"] else
        f"The invoice does not add up: it shows {f.details['net']:,.2f} before tax and a total of "
        f"{f.details['gross']:,.2f}, and no amount printed explains the gap."
    ),
    "ARITH_VISIBLE_VAT_RATE_MISMATCH": lambda f: (
        f"The VAT is wrong: {f.details['rate']:g}% of {f.details['net']:,.2f} is "
        f"{f.details['expected']:,.2f}, but the invoice shows {f.details['vat']:,.2f}."
    ),
    "ARITH_VISIBLE_LINES_MISMATCH": lambda f: (
        f"The lines of the invoice add up to {f.details['lines']:,.2f}, but the total before "
        f"tax shown is {f.details['net']:,.2f}."
    ),
    "ARITH_IBAN_MISMATCH": lambda f: (
        f"The e-invoice data embedded in the file names a bank account that the page does "
        f"not show (IBAN {', '.join(f.details['hidden_ibans'])}). Accounting software reads "
        f"the data, not the page: check the account before paying."
        if (f.details or {}).get("hidden_ibans") else
        f"The bank account shown on the page (IBAN "
        f"{', '.join(f.details.get('visible_ibans', []))}) does not match the "
        f"payment account in the document's embedded e-invoice data "
        f"({', '.join(f.details.get('xml_ibans', []))}) — the signature of a "
        f"payment-redirection edit."
        if f.details else ("The visible bank account (IBAN) does not match the "
                           "embedded e-invoice payment data.")
    ),
    "ARITH_XML_INTERNAL_INCONSISTENT": lambda f: (
        f"The embedded e-invoice data does not add up: basis "
        f"{f.details.get('basis', 0):,.2f} + tax {f.details.get('tax', 0):,.2f} "
        f"does not equal the grand total {f.details.get('grand', 0):,.2f}."
        if f.details else "The embedded e-invoice totals do not add up."
    ),
    "ARITH_XML_VISIBLE_MISMATCH": lambda f: (
        f"The e-invoice data embedded in the file asks for {f.details['due']:,.2f}, while the invoice "
        f"comes to {f.details['grand']:,.2f} and the page does not show the higher amount. "
        f"Accounting software pays the amount of the data."
        if (f.details or {}).get("due") else
        f"The total printed on the page ({f.details.get('visible', 0):,.2f}) does "
        f"not match any total in the document's embedded e-invoice data. The "
        f"visible and machine-readable amounts disagree."
        if f.details else ("The printed total does not match the embedded "
                            "e-invoice data.")
    ),
    "ARITH_XML_DOC_TYPE_MISMATCH": lambda f: (
        "The page is an invoice to pay, but the e-invoice data embedded in the file declares a credit "
        "note: accounting software would record the opposite of what the page says."
    ),
    "ARITH_BANK_TOTALS_MISMATCH": lambda f: (
        f"The statement does not add up: its {f.details['side']} operations come to "
        f"{f.details['operations']:,.2f}, but the total shown is {f.details['printed']:,.2f}."
    ),
    "ARITH_BANK_BALANCE_MISMATCH": lambda f: (
        f"The statement does not add up: its opening balance and its operations lead to "
        f"{f.details['expected']:,.2f}, but the closing balance shown is {f.details['printed']:,.2f}."
    ),
    "CONTENT_AMOUNT_WORDS_MISMATCH": lambda f: (
        f"The amount written in words ({f.details['words']:,.2f}) is not the one "
        + (f"in figures next to it ({f.details['figures']:,.2f})."
           if f.details['figures'] is not None else "in figures: no figure in the document matches it.")
    ),
    "PAYSLIP_NET_EXCEEDS_GROSS": lambda f: (
        f"The net before tax ({f.details['net_before_tax']:,.2f}) is higher than the gross "
        f"pay ({f.details['gross']:,.2f})."
    ),
    "PAYSLIP_GROSS_CONTRIB_MISMATCH": lambda f: (
        f"Gross pay ({f.details['gross']:,.2f}) minus contributions "
        f"({f.details['contributions']:,.2f}) gives {f.details['expected']:,.2f}, but the net "
        f"before tax shown is {f.details['net_before_tax']:,.2f}."
    ),
    "PAYSLIP_TAXABLE_EXCEEDS_CUMUL": lambda f: (
        f"The taxable net of the month ({f.details['taxable_net']:,.2f}) is higher than the "
        f"total since January ({f.details['taxable_cumul']:,.2f})."
    ),
    "PAYSLIP_TRANSFER_MISMATCH": lambda f: (
        f"The payslip announces a bank transfer of {f.details['transfer']:,.2f}, but the net "
        f"paid shown is {f.details['net_paid']:,.2f}."
    ),
    "PAYSLIP_NET_MISMATCH": lambda f: (
        f"The payslip does not add up: net before tax {f.details['net_before_tax']:,.2f} "
        f"minus withholding tax {f.details['pas_amount']:,.2f} gives "
        f"{f.details['expected']:,.2f}, but the net paid shown is {f.details['net_paid']:,.2f}."
        if f.details else "The payslip's net paid does not match its other amounts."
    ),
    "PAYSLIP_PAS_RATE_MISMATCH": lambda f: (
        f"The withholding tax shown ({f.details['amount']:,.2f}) does not match its base "
        f"{f.details['base']:,.2f} at the rate shown ({f.details['rate']:g} %), which gives "
        f"{f.details['expected']:,.2f}."
        if f.details else "The withholding tax does not match its base and rate."
    ),
    "PAYSLIP_PAID_BEFORE_PERIOD": lambda f: (
        f"The salary is dated as paid on {f.details['payment_date']}, before the pay "
        f"period even started ({f.details['period_start']})."
        if f.details else "The payment date is before the pay period."
    ),
    "TWOD_DOC_FIELD_MISMATCH": lambda f: (
        f"The signed 2D-Doc barcode says {f.details.get('field', 'a field')} "
        f"= \"{f.details.get('expected', '')}\", but the visible text shows "
        "something else — the printed value may have been edited."
        if f.details else
        "A field in the signed 2D-Doc barcode does not match the visible text."),
    "TWOD_DOC_CONSISTENT": lambda f: (
        "All fields of the signed 2D-Doc barcode match the visible text."),
    "TWOD_DOC_SIGNATURE_VALID": lambda f: (
        "The 2D-Doc barcode's cryptographic signature is valid and its fields "
        "match the visible text: the document's key data is authentic."),
    "TWOD_DOC_SIGNATURE_INVALID": lambda f: (
        "The 2D-Doc barcode's cryptographic signature does not verify: the "
        "barcode data was altered or fabricated."),
    "FORENSICS_ELA_MAJOR_EDIT": lambda f: (
        "Error-level analysis shows a region whose compression history differs "
        "sharply from the rest of the page — consistent with a pasted or "
        "edited area."),
    "FORENSICS_ELA_MINOR_EDIT": lambda f: (
        "Error-level analysis shows a small region with a different "
        "compression history — possibly an edited area."),

    # --- dates ---
    "META_FUTURE_CREATION_DATE": lambda f: (
        "The PDF creation date is set in the future, which is impossible "
        "for a legitimate document."
    ),
    "META_DOCUMENT_MODIFIED": lambda f: (
        "The file's information was updated after creation, but its pages look "
        "exactly like the original."
        if f.details and f.details.get('visible_content_changed') is False
        else f"The file was saved again by {f.details['delivered_by']}, a tool used by servers. "
        "It added nothing to the pages."
        if f.details and f.details.get('delivered_by')
        else "The file was made in one go from a Word document, whose dates it copies."
        if f.details and f.details.get('word_dates')
        else f"The document was modified "
        f"{_count(int(f.details['time_difference_hours'] // 24), 'day')} after creation."
        if f.details and f.details.get('time_difference_hours', 0) >= 24
        else f"The document was modified "
        f"{round(f.details['time_difference_hours'], 1)}h after creation."
        if f.details and f.details.get('time_difference_hours', 0) >= 1
        else f"The document was modified "
        f"{_count(int(f.details['time_difference_hours'] * 60), 'minute')} after creation."
        if f.details and f.details.get('time_difference_hours')
        else "The document was modified after its initial creation."
    ),
    "META_IMPOSSIBLE_DATES": lambda f: (
        "The modification date is before the creation date, "
        "which indicates metadata tampering."
    ),
    "CONTENT_FAR_FUTURE_DATE": lambda f: (
        f"A date far in the future was found"
        f" ({f.details.get('date', '')})"
        f"{' near: ' + f.details.get('context', '') if f.details and f.details.get('context') else ''}."
        if f.details else "A date far in the future was found in the document."
    ),
    "CONTENT_VERY_OLD_DATE": lambda f: (
        "A suspiciously old date (before 2000) was found in the document."
    ),
    "CONTENT_ANACHRONISM_SERVICE": lambda f: (
        "The service date comes after the invoice date, which is inconsistent."
    ),
    "CONTENT_ANACHRONISM_DUE": lambda f: (
        "The due date is before the invoice date, which is inconsistent."
    ),
    "CONTENT_ANACHRONISM_ORDER": lambda f: (
        "The order date comes after the invoice date, which is inconsistent."
    ),
    "CONTENT_FUTURE_DOCUMENT_DATE": lambda f: (
        "The document date is in the future."
    ),
    "CONTENT_DATE_CREATION_MISMATCH": lambda f: (
        "The file was created after the date written in it — usually a "
        "duplicate or a document downloaded again later."
        if f.details and f.details.get("direction") == "created_after"
        else "The file was created before the date written in it: unusual, "
             "and the typical sign of a date that was changed."),
    "CONTENT_EXPIRED_DOCUMENT": lambda f: (
        "The document refers to a validity period that has already expired."),

    # --- identity ---
    "CONTENT_INVALID_SIRET": lambda f: (
        f"The SIRET number ({f.details.get('siret', 'unknown')}) has an invalid checksum."
        if f.details else "A SIRET number with invalid checksum was found."
    ),
    "CONTENT_INVALID_SIREN": lambda f: (
        f"The SIREN number ({f.details.get('siren', 'unknown')}) has an invalid checksum."
        if f.details else "A SIREN number with invalid checksum was found."
    ),
    "CONTENT_INVALID_VAT": lambda f: (
        f"The VAT number ({f.details.get('vat', 'unknown')}) is invalid."
        if f.details else "An invalid VAT number was found."
    ),
    "CONTENT_SIREN_VAT_MISMATCH": lambda f: (
        "The SIREN number derived from the VAT number does not match "
        "the SIREN/SIRET found in the document."
    ),
    "CONTENT_MISSING_COMPANY_ID": lambda f: (
        "No SIRET, SIREN, or RCS number was found, which is required "
        "on French invoices."
    ),
    "CONTENT_INCONSISTENT_REFERENCES": lambda f: (
        _references_sentence(f.details.get("unique_references"), "en")
        if f.details else "Inconsistent reference numbers were found."
    ),
    "CONTENT_REFERENCE_DATE_MISMATCH": lambda f: (
        "The invoice reference number does not match the invoice date."
    ),
    "EXTERNAL_SIRET_NOT_FOUND": lambda f: (
        f"The SIRET number ({f.details.get('siret', 'unknown')}) was not found "
        f"in the official French registry."
        if f.details else "A SIRET number was not found in the official registry."
    ),
    "EXTERNAL_SIREN_NOT_FOUND": lambda f: (
        f"The SIREN number ({f.details.get('siren', 'unknown')}) was not found "
        f"in the official French registry."
        if f.details else "A SIREN number was not found in the official registry."
    ),
    "EXTERNAL_COMPANY_CLOSED": lambda f: (
        f"The company \"{f.details.get('company_name', 'unknown')}\" is registered "
        f"as closed/inactive"
        + (f" since {f.details['closure_date']}." if f.details.get("closure_date") else ".")
        if f.details else "The company is registered as closed/inactive."
    ),
    "EXTERNAL_COMPANY_NAME_MISMATCH": lambda f: (
        f"The company name in the document does not match the official registry "
        f"(expected \"{f.details.get('name_in_registry', 'unknown')}\")."
        if f.details else "The company name does not match the official registry."
    ),
    "EXTERNAL_VAT_INVALID": lambda f: (
        f"The VAT number ({f.details.get('vat', 'unknown')}) is invalid "
        f"according to the EU VIES system."
        if f.details else "A VAT number is invalid according to EU VIES."
    ),
    "CONTENT_FOREIGN_IBAN_FR_ISSUER": lambda f: (
        f"A French company asks to be paid only on a foreign account (IBAN "
        f"{(f.details or {}).get('iban', '')}). Check it with the company, by a number you already have."
    ),
    "ARITH_XML_HIDDEN_IBAN": lambda f: (
        f"The e-invoice data embedded in the file has a French company paid on a foreign account "
        f"that the page does not show (IBAN {(f.details or {}).get('iban', '')}). Check it with the "
        f"company, by a number you already have."
    ),
    "CONTENT_INVALID_IBAN": lambda f: (
        f"The IBAN {f.details['iban']} printed on the document fails its mod-97 "
        "check digits — a typo or a fabricated account number."
        if f.details and f.details.get("iban")
        else "An IBAN printed on the document fails its check digits."
    ),
    "CONTENT_INVALID_NIR": lambda f: (
        f"The social security number {f.details['nir']} on the document fails its "
        "two-digit key — a typo or a fabricated number."
        if f.details and f.details.get("nir")
        else "A social security number on the document fails its check key."
    ),
    "EXTERNAL_IBAN_INVALID": lambda f: (
        "A bank account number (IBAN) printed on the document fails its "
        "checksum — it cannot be a real account."),
    "EXTERNAL_IBAN_VERIFICATION_FAILED": lambda f: (
        "The bank account number (IBAN) could not be verified."),
    # The raw API error (proxy, timeout, HTTP status) stays in the server log:
    # it is meaningless to the reader and leaks internals.
    "EXTERNAL_SIRET_VERIFICATION_FAILED": lambda f: (
        f"The official company register could not be reached to check SIRET "
        f"{(f.details or {}).get('siret', '')} — this says nothing about the "
        f"document; try again later."),
    "EXTERNAL_SIREN_VERIFICATION_FAILED": lambda f: (
        f"The official company register could not be reached to check SIREN "
        f"{(f.details or {}).get('siren', '')} — this says nothing about the "
        f"document; try again later."),
    "EXTERNAL_VAT_VERIFICATION_FAILED": lambda f: (
        f"The EU VAT service (VIES) could not be reached to check "
        f"{(f.details or {}).get('vat', '')} — this says nothing about the "
        f"document; try again later."),

    # --- identity (MRZ family — identity/ messages are hardcoded French;
    # these EN templates are what English users see) ---
    "MRZ_DOC_NUMBER_CHECK_FAIL": lambda f: (
        "The ID document number fails its MRZ check digit — genuine documents "
        "cannot fail this."),
    "MRZ_DOB_CHECK_FAIL": lambda f: (
        "The date of birth fails its MRZ check digit."),
    "MRZ_DOB_IMPOSSIBLE": lambda f: (
        "The date of birth encoded in the MRZ is impossible."),
    "MRZ_EXPIRY_CHECK_FAIL": lambda f: (
        "The expiry date fails its MRZ check digit."),
    "MRZ_DOCUMENT_EXPIRED": lambda f: (
        "The identity document is expired."),
    "MRZ_OPTIONAL_CHECK_FAIL": lambda f: (
        "The MRZ optional-data field fails its check digit."),
    "MRZ_FINAL_CHECK_FAIL": lambda f: (
        "The MRZ global check digit fails — the machine-readable zone has "
        "been altered or mistyped."),
    "MRZ_INVALID_SEX": lambda f: (
        "The MRZ sex field holds an invalid value."),
    "MRZ_DOC_TYPE_UNEXPECTED": lambda f: (
        "The MRZ document-type code does not match this kind of document."),
    "MRZ_PASSPORT_TYPE_UNUSUAL": lambda f: (
        "The passport MRZ type code is unusual."),
    "MRZ_ISSUER_FORMAT_INVALID": lambda f: (
        "The MRZ issuing-country code is malformed."),
    "MRZ_NAME_FORMAT_INVALID": lambda f: (
        "The MRZ name field is malformed."),
    "MRZ_NATIONALITY_FORMAT_INVALID": lambda f: (
        "The MRZ nationality code is malformed."),
    "MRZ_DOC_NUMBER_FORMAT_INVALID": lambda f: (
        "The MRZ document number is malformed."),
    "MRZ_CNI_TYPE_UNEXPECTED": lambda f: (
        "The French ID card MRZ type code is unexpected."),
    "MRZ_CNI_OPTIONAL2_NOT_EMPTY": lambda f: (
        "A French ID card MRZ field that must be empty is not."),
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH": lambda f: (
        "The US passport-card issuer field contradicts the document type."),
    "MRZ_US_VALIDITY_PERIOD_UNEXPECTED": lambda f: (
        "The US document's validity period is not the standard one."),
    "MRZ_VALIDITY_PERIOD_UNUSUAL": lambda f: (
        "The document's validity period is unusual for its type."),

    # --- visual ---
    "VISUAL_QR_URL_SHORTENER": lambda f: (
        f"A QR code uses a URL shortener ({f.details.get('domain', 'unknown')}), "
        f"which can hide the real destination."
        if f.details else "A QR code uses a URL shortener."
    ),
    "VISUAL_QR_SUSPICIOUS_TLD": lambda f: (
        f"A QR code points to a suspicious domain "
        f"({f.details.get('domain', 'unknown')})."
        if f.details else "A QR code points to a suspicious domain."
    ),
    "VISUAL_QR_EPC_IBAN_MISMATCH": lambda f: (
        f"The payment QR code pays the account {(f.details or {}).get('qr_iban', '')}, "
        f"but the page shows {(f.details or {}).get('iban', 'another one')}."
    ),
    "VISUAL_QR_EPC_KEPT_MISMATCH": lambda f: (
        "An image in the file is a payment QR code that does not match the page: it "
        + (f"pays the account {f.details['qr_iban']}, but the page shows {f.details['iban']}"
           if "qr_iban" in (f.details or {}) else
           f"asks for {(f.details or {}).get('qr_amount', 0):.2f} EUR, an amount printed nowhere in the document")
        + ". Either the document was changed, or the image comes from an older one used as a model."
    ),
    "VISUAL_QR_AMOUNT_MISMATCH": lambda f: (
        f"The QR code of the document says {f.details['amount']}, which is not the total printed."
    ),
    "VISUAL_QR_EPC_AMOUNT_MISMATCH": lambda f: (
        f"The payment QR code asks for {(f.details or {}).get('qr_amount', 0):.2f} EUR, "
        "an amount printed nowhere in the document."
    ),
    "VISUAL_QR_DOMAIN_MISMATCH": lambda f: (
        f"A QR code points to {f.details.get('qr_domain', 'an unexpected domain')}, "
        f"which is not an expected domain."
        if f.details else "A QR code domain doesn't match the expected domain."
    ),
    "VISUAL_CONVERTER_WATERMARK": lambda f: (
        f"A visible watermark from a converter/editor was detected "
        f"(\"{f.details.get('matched_text', '')}\")."
        if f.details and f.details.get('matched_text')
        else "A visible converter/editor watermark was detected."
    ),

    # images
    "IMAGES_SCREENSHOT_DETECTED": lambda f: (
        "An image with screen-like dimensions was detected, "
        "suggesting the document may be a screenshot."
    ),
    "IMAGES_IMAGE_ONLY_PDF": lambda f: (
        "The document is images only, with no text: a scan, a photo or a screenshot."
    ),
    "IMAGES_MOSTLY_IMAGE_PDF": lambda f: (
        "The document is mostly images with very little text."
    ),
    "IMAGES_NO_IMAGES": lambda f: (
        "The document contains no images (no logo or letterhead), which is "
        "unusual for a professional document."),
    "IMAGES_EXIF_DATE_AFTER_DOC": lambda f: (
        "An embedded image carries an EXIF timestamp LATER than the document's "
        "creation date — it was made after the document supposedly existed."),
    "IMAGES_EXIF_EDITOR_SOFTWARE": lambda f: (
        "An embedded image was saved by an image editor (per its EXIF data). "
        "Common for logos; meaningful only alongside other findings."),

    # security
    "STRUCT_JAVASCRIPT_DETECTED": lambda f: (
        "The PDF contains JavaScript code, which is suspicious "
        "and potentially dangerous."
    ),
    "STRUCT_EMBEDDED_FILES": lambda f: (
        f"The PDF contains {_count(f.details.get('file_count', '?'), 'embedded file')}, "
        f"which could be malicious."
        if f.details else "The PDF contains embedded files."
    ),
    "STRUCT_ATTACHMENT_REPLACED": lambda f: (
        "A file attached to the document does not have the checksum or the size written next to it: "
        "it was probably replaced."
    ),
    "STRUCT_EINVOICE_XML_MISSING": lambda f: (
        "The document says it is an electronic invoice, but its data file is gone "
        "(some tools that compress PDFs also lose it): the amounts printed cannot be checked against it."
    ),
    "STRUCT_HIDDEN_ANNOTATIONS": lambda f: (
        "Hidden annotations were found in the PDF."
    ),
    "STRUCT_SUSPICIOUS_ANNOTATIONS": lambda f: (
        "Suspicious annotation types were found in the PDF "
        "(file attachments, multimedia, etc.)."
    ),
    "STRUCT_XMP_EDITOR_MISMATCH": lambda f: (
        f"The scan bears the trace of {(f.details or {}).get('detected_editor', 'another tool')}."
        if (f.details or {}).get("is_scanned") else
        f"Created with {(f.details or {}).get('original_producer') or 'one tool'}, "
        f"then saved with {(f.details or {}).get('detected_editor', 'another tool')}."
    ),
    "STRUCT_XMP_DATE_MISMATCH": lambda f: (
        f"The file's XMP metadata records a change "
        f"{f.details['difference_days']} days after the visible modification "
        f"date."
        if f.details and f.details.get("date_field") == "ModifyDate" else
        f"The visible creation date is "
        f"{f.details['difference_days']} days earlier than the one stored in "
        f"the file's XMP metadata — a sign the date was moved back."
        if f.details and f.details.get("difference_days")
        else "The visible creation date disagrees with the one stored in the "
        "file's XMP metadata."
    ),
    "STRUCT_PAGE_TWO_WRITERS": lambda f: (
        f"Two programs wrote page {f.details['page_number']}: a drawing on the line \"{f.details['text']}\" "
        "does not come from the same one as the rest of the page. A value hidden or drawn again "
        "leaves this, and so does a small image that software adds."
        if f.details.get("drawn") else
        f"Two programs wrote page {f.details['page_number']}: \"{f.details['text']}\" does not come "
        "from the same one as the rest of the page. A text typed over a document leaves this, "
        "and so does a mention that software adds to it."
    ),
    "STRUCT_KEPT_TEXT_DIFFERS": lambda f: (
        f"The file keeps {_KEPT_TEXT_EN[f.details['place']]}"
        + (f" that does not match the page (“{f.details['text']}”)" if f.details["text"] else "")
        + ": either the page was changed since, or it comes from an older document used as a model."
        if f.details else "The file keeps a text that does not match the page."
    ),
    "STRUCT_DATE_AFTER_LAST_SAVE": lambda f: (
        f"The file says it was last saved on {f.details['last_save']}, but "
        f"{_LATER_EN.get(f.details['place'], 'it holds a later date').format(name=_named(f, ', “', '”,'))} "
        f"({f.details['date']}): it was probably made or changed since "
        f"(some tools also rebuild an old document and keep its dates)."
        if f.details else "The file holds a date later than its last recorded save."
    ),
    # --- signature (negative findings only; positive codes never bullet) ---
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING": lambda f: (
        "The document was changed after it was signed: its digital signature "
        "no longer covers what the page shows."
    ),
    "STRUCT_SIGNATURE_REMOVED": lambda f: (
        "The document holds an empty digital signature, which protects nothing: either it was "
        "erased, or the document was sent before it was signed."
        if (f.details or {}).get("trace") == "emptied"
        else "The document was signed, and its signature has been removed: the file still holds "
             "traces of it (some tools that compress or merge PDFs also lose it)."
    ),
    "STRUCT_CLAIMED_SIG_MISSING": lambda f: (
        "The page says it holds a certified electronic signature, but the file has none "
        "(a signed document printed again to PDF also loses it)."
    ),
    "STRUCT_SIGNATURE_INVALID": lambda f: (
        "The document's digital signature failed cryptographic verification: "
        "it was not made with the key of the certificate it carries."
    ),
    "STRUCT_SIGNATURE_SELF_SIGNED": lambda f: (
        "The document is signed with a certificate its signer made: anyone can write any name in it."
    ),
    "STRUCT_SIGNATURE_NOT_TRUSTED": lambda f: (
        "The document is signed, but the certificate is not on the EU trusted list."
    ),
    "STRUCT_SIGNATURE_UNVERIFIABLE": lambda f: (
        "The document has a signature in a format that could not be verified."
    ),

    # --- other (pipeline-status codes) ---
    "EXTRACTION_FAILED": lambda f: (
        "The file is password-protected and could not be read. "
        "Send a copy without the password."
        if (f.details or {}).get("encrypted")
        else "The file could not be read as a valid PDF, so it cannot "
             "be verified."),
    "MODULE_ERROR": lambda f: (
        f"One analysis ({f.details.get('module', '?')}) failed on this "
        "document and was skipped."
        if f.details else "One analysis failed on this document and was skipped."),
    "COVERAGE_NO_TEXT_LAYER": lambda f: (
        "The document has too little text: the content checks could not run."
        if not (f.details or {}).get("scan", True) else
        "The document is a scan. The text that software reads in it is a hidden "
        "copy of the picture, and nothing proves that the two say the same."
        if (f.details or {}).get("ocr_layer") else
        "The document has no machine-readable text layer (scan or photo), "
        "so content checks could not run."),
}


def _eur_fr(value: float) -> str:
    """French money format: thin-space thousands, comma decimals.

    Example:
        >>> _eur_fr(2400)
        '2 400,00'
    """
    return f"{value:,.2f}".replace(",", "\u202f").replace(".", ",")


def _date_fr(iso: str) -> str:
    """ISO date to French order ("2024-02-28" -> "28/02/2024")."""
    year, month, day = iso.split("-")
    return f"{day}/{month}/{year}"


_LATER_FR = {
    "font": "une police qu'il contient{name} a été fabriquée plus tard",
    "colour profile": "le profil de couleur qu'il contient a été fabriqué plus tard",
    "toolkit": "l'outil qui a écrit ses propriétés{name} a été fabriqué plus tard",
    "software": "le logiciel qu'il nomme{name} est sorti plus tard",
}
_KEPT_TEXT_FR = {
    "drawing": "une ligne de texte désactivée dans ses instructions de dessin",
    "screen reader text": "un texte destiné aux lecteurs d'écran",
    "form data": "un total dans les données de son formulaire",
    "property": "un total dans ses propriétés",
    "earlier title": "un ancien titre",
}

SENTENCE_TEMPLATES_FR: dict[str, callable] = {
    **{code: lambda f: kind_sentence(f, "fr") for code in kind_sentences.SENTENCES},
    # --- origin ---
    "META_AI_GENERATED": lambda f: (
        f"Le document a été généré par {_get_converter_name(f)}, un outil IA."
    ),
    "META_ONLINE_CONVERTER": lambda f: (
        f"Traité par {_get_converter_name(f)}, un éditeur en ligne : un document "
        f"sort normalement du logiciel de son émetteur, pas d'un éditeur web."
    ),
    "CONTENT_REMADE_AFTER_ISSUE": lambda f: (
        f"Le fichier a été écrit {f.details['gap_days']} jours après la date du document, "
        f"par {f.details['producer']}, un programme qui transforme un PDF en un autre."
    ),
    "META_REOPENED_IN_DRAW": lambda f: (
        f"Le document a été exporté par {_get_converter_name(f)}, qui ouvre un PDF pour le modifier."
    ),
    "META_PDF_EDITOR": lambda f: (
        f"Le document a été enregistré par {_get_converter_name(f)}, un logiciel fait pour modifier des PDF."
    ),
    "META_SUSPICIOUS_PRODUCER": lambda f: (
        f"Le document a été créé avec {_get_converter_name(f)}, "
        f"ce qui est inhabituel pour un document professionnel."
    ),
    "META_NO_METADATA": lambda f: (
        "Les métadonnées du document ont été entièrement supprimées, "
        "ce qui peut indiquer une tentative de masquer son origine."
    ),
    "META_NO_PRODUCER": lambda f: (
        "Aucune information logicielle n'est présente dans les métadonnées du document."
    ),
    "META_VIRTUAL_PRINTER": lambda f: (
        "Le fichier a été imprimé en PDF par une imprimante virtuelle : c'est une "
        "réimpression, pas le fichier produit par le logiciel de l'émetteur, donc "
        "son origine ne peut pas être vérifiée."
    ),
    # --- 2026-11-12 : codes sans phrase, qui affichaient le message anglais
    # brut du module, y compris sur la page française.
    "ARITH_XML_CONSISTENT": lambda f: (
        "Les données de facture électronique intégrées au fichier correspondent à la page"
        + (" (total vérifié)" if (f.details or {}).get("total_verified") else "")
        + (" (IBAN vérifié)" if (f.details or {}).get("iban_verified") else "") + "."
    ),
    "FONTS_NOT_EMBEDDED": lambda f: (
        "Certaines polices ne sont pas intégrées au fichier "
        f"({', '.join((f.details or {}).get('non_embedded_fonts', []))}) : courant "
        "avec les logiciels de bureautique."
    ),
    "FONTS_SYSTEM_FONTS": lambda f: (
        "Le document utilise des polices système courantes "
        f"({', '.join((f.details or {}).get('system_fonts', []))}), comme la plupart "
        "des logiciels de bureautique."
    ),
    "IMAGES_EXCESSIVE_COUNT": lambda f: (
        f"Le document contient beaucoup d'images ({(f.details or {}).get('image_count', '?')} "
        f"pour {_count((f.details or {}).get('page_count', '?'), 'page')})."
    ),
    "META_DOCUMENT_REPAIRED": lambda f: (
        "La structure interne du fichier était cassée et a dû être réparée pour "
        "l'ouvrir : un générateur peu soigneux, ou des octets modifiés à la main."
    ),
    "STRUCT_ACROFORM_DETECTED": lambda f: (
        f"Le PDF contient {_count((f.details or {}).get('total_count', '?'), 'champ')} de "
        "formulaire : toute personne qui l'ouvre peut en changer la valeur."
    ),
    "STRUCT_SIGNATURE_ISSUER_VERIFIED": lambda f: (
        "Le document est signé par l'entreprise qu'il nomme, avec un certificat "
        f"reconnu par l'UE ({(f.details or {}).get('signer', 'signataire inconnu')}), "
        "et rien n'a changé depuis la signature."
    ),
    "STRUCT_SIGNATURE_TRUSTED": lambda f: (
        "Le document porte une signature numérique valide reconnue par l'UE "
        f"({(f.details or {}).get('signer', 'signataire inconnu')})."
    ),
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED": lambda f: (
        "Le document porte une signature numérique reconnue par l'UE "
        f"({(f.details or {}).get('signer', 'signataire inconnu')}) ; son certificat "
        "a peut-être expiré depuis."
    ),
    "STRUCT_SIGNATURE_UNVERIFIED": lambda f: (
        "Le document porte une signature numérique, mais elle n'a pas pu être vérifiée ici."
    ),
    "META_MALFORMED_DATE": lambda f: (
        f"Une date des propriétés du fichier n'est pas une date "
        f"({(f.details or {}).get('value', '')}) : aucun logiciel n'écrit ça, "
        "une retouche à la main oui."
    ),
    "META_NO_CREATION_DATE": lambda f: (
        "Le fichier garde une date de modification mais sa date de création a "
        "été supprimée : un autre outil l'a reconstruit."
        if f.severity == "high" else
        "Le fichier n'indique aucune date de création."
    ),
    "STRUCT_MARKUP_ANNOTATIONS": lambda f: (
        "Quelqu'un a dessiné, surligné ou écrit sur le document après son émission."
    ),
    "STRUCT_ACROBAT_TEXT_EDIT": lambda f: (
        "Du texte de ce document a été modifié avec l'outil d'édition de texte "
        "d'Adobe Acrobat."
    ),
    "STRUCT_EDITOR_MARKER": lambda f: (
        f"Du contenu a été ajouté ou modifié sur ce document avec "
        f"{', '.join(sorted((f.details or {}).get('editors') or [])) or 'un éditeur PDF'}, "
        f"qui a laissé sa marque dans la page."
    ),
    "STRUCT_EMPTY_TEXT_OPERATOR": lambda f: (
        "Du texte a été supprimé de ce document avec un éditeur PDF : "
        "l'instruction qui le dessinait est encore dans la page, vidée."
    ),
    "STRUCT_OTHER_PAGE_VERSION": lambda f: (
        f"Le fichier contient encore une autre version de la page, qu'aucun lecteur n'affiche : "
        f"elle indique « {_first(f)['old']} » là où la page indique « {_first(f)['new']} »."
    ),
    "STRUCT_HIDDEN_PAGE": lambda f: (
        f"Le fichier contient une page qu'aucun lecteur n'affiche plus. Elle commence par : "
        f"« {f.details['text']} »."
    ),
    "STRUCT_ATTACHED_OTHER_VERSION": lambda f: (
        f"Un PDF joint à ce fichier est le même document avec d'autres valeurs : il indique "
        f"« {_first(f)['old']} » là où la page indique « {_first(f)['new']} »."
    ),
    "STRUCT_FORM_VALUE_MISMATCH": lambda f: (
        f"Le champ « {_first(f)['name']} » du formulaire affiche « {_first(f)['shown']} », "
        f"mais le fichier enregistre « {_first(f)['stored']} »."
    ),
    "STRUCT_FORM_BOX_MISMATCH": lambda f: (
        f"La case « {_first(f)['name']} » est cochée sur la page, mais le fichier "
        f"l'enregistre comme non cochée."
    ),
    "STRUCT_FORM_TOTAL_MISMATCH": lambda f: (
        f"Le formulaire calcule lui-même le champ « {_first(f)['name']} » : ses champs font "
        f"{_first(f)['stored']}, mais il contient {_first(f)['shown']}."
    ),
    "STRUCT_FORM_VALUE_TOO_LONG": lambda f: (
        f"Le champ « {_first(f)['name']} » du formulaire contient « {_first(f)['shown']} », plus "
        f"long que les {_first(f)['stored']} caractères qu'il accepte : la valeur n'a pas été "
        f"saisie dans le formulaire."
    ),
    "OVERLAY_DUPLICATED_TEXT": lambda f: (
        "Une ligne de texte a été collée une seconde fois par-dessus elle-même."
    ),
    "OVERLAY_FREEHAND_DRAWING": lambda f: (
        "Un trait dessiné à la main a été intégré à la page."
    ),
    "META_IMAGE_EDITOR": lambda f: (
        "Le document a été produit avec un éditeur d'images "
        f"({f.details.get('producer') or f.details.get('creator') or 'outil inconnu'}) "
        "plutôt qu'un outil bureautique ou métier."
        if f.details else
        "Le document a été produit avec un éditeur d'images plutôt qu'un "
        "outil bureautique ou métier."),
    "META_IMAGE_CONVERSION": lambda f: (
        "Le document a été converti depuis une image, ce qui efface la couche "
        "texte d'origine et son historique."),

    # --- tampering ---
    "STRUCT_INCREMENTAL_UPDATES": lambda f: (
        "Le PDF a été réenregistré après sa création, mais ses pages sont "
        "identiques à l'original : seules des métadonnées ou pièces jointes ont changé."
        if f.details and f.details.get('visible_content_changed') is False
        else "Le PDF a été écrit en plusieurs enregistrements, à partir d'une page blanche."
        if f.details and f.details.get('original_blank')
        else _revisions_sentence(f.details.get('edit_count'), "fr")
        if f.details else "Le PDF a été modifié après sa création initiale."
    ),
    "STRUCT_DELETED_OBJECTS": lambda f: (
        "Le PDF contient des objets supprimés (données fantômes), "
        "suggérant que du contenu a été retiré mais des traces subsistent."
    ),
    "STRUCT_HIDDEN_MODIFICATION": lambda f: (
        "Le fichier a été réenregistré sans mettre à jour sa date de "
        "modification, mais aucun contenu existant n'a été modifié."
        if f.details and f.details.get('nothing_altered')
        else "Le fichier a été modifié après sa création, mais sa date de "
             "modification n'a pas été mise à jour — comme pour cacher la retouche."),
    "FONTS_EXCESSIVE_DIVERSITY": lambda f: (
        f"Le document utilise {f.details.get('font_count', 'beaucoup de')} polices différentes, "
        f"ce qui est inhabituel pour un document professionnel."
        if f.details else "Le document utilise un nombre excessif de polices."
    ),
    "FONTS_HIGH_DIVERSITY": lambda f: (
        f"Le document utilise {f.details.get('font_count', 'plusieurs')} polices différentes, "
        f"plus que la normale pour un document professionnel."
        if f.details else "Le document utilise plus de polices que la normale."
    ),
    "FONTS_MIXED_SUBSETS": lambda f: (
        f"La police \"{f.details.get('font_name', 'inconnue')}\" apparaît en formes "
        f"sous-ensemble et complète, ce qui peut indiquer une modification de texte."
        if f.details else "Une police apparaît sous formes mixtes, suggérant une modification."
    ),
    "FONTS_MIDLINE_CHANGE": lambda f: (
        "Un changement de police a été détecté en milieu de ligne, "
        "suggérant que le texte a été modifié après sa création."
    ),
    "FONTS_MIDWORD_CHANGE": lambda f: (
        "Une partie d'un mot est écrite dans une autre police, comme si ces "
        "caractères avaient été retapés par-dessus l'original."
    ),
    "FONTS_TOUNICODE_DIGIT_COLLISION": lambda f: (
        "Le modèle du courrier contient encore une ancienne version, qui n'est pas "
        "visible. Les valeurs signées par son 2D-Doc correspondent à la page."
        if f.details and f.details.get('letter_template')
        else f"La page montre un {f.details['hits'][0]['shown']}, mais le fichier déclare un "
        f"{f.details['hits'][0]['read']} : ce que vous voyez n'est pas ce que lisent les logiciels."
        if f.details and f.details.get('hits')
        else "Certains chiffres de la page ne sont pas ceux que les logiciels lisent dans le fichier."
    ),
    "FONTS_DUPLICATE_MICRO_SUBSET": lambda f: (
        f"« {f.details['hits'][0]['text']} » est écrit avec sa propre copie de la police, "
        f"comme si on l'avait retapé."
        if f.details and f.details.get('hits')
        else "Un montant est écrit avec sa propre copie de la police, comme s'il avait été retapé."
    ),
    "FONTS_CROSSLINE_RARE_VALUE_FAMILY": lambda f: (
        f"« {f.details['hits'][0]['text']} » n'est pas dans la même police que son libellé "
        f"« {f.details['hits'][0]['label']} », comme si la valeur avait été retapée."
        if f.details and f.details.get('hits')
        else "Une valeur n'est pas dans la même police que son libellé, comme si elle avait été retapée."
    ),
    "IMAGES_PASTE_NOISE_ANOMALY": lambda f: (
        "Une zone du document présente des patterns de bruit anormaux "
        "cohérents avec une opération de copier-coller."
    ),
    "OVERLAY_COVER_AND_RETYPE": lambda f: (
        f"Une valeur semble avoir été masquée puis remplacée : "
        f"« {f.details.get('covered', '')} » a été cachée et "
        f"« {f.details.get('replacement', '')} » placée par-dessus."
        if f.details and f.details.get('covered') is not None
        else "Une valeur semble avoir été masquée par un rectangle puis ressaisie par-dessus."
    ),
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED": lambda f: (
        f"Une valeur a été masquée puis remplacée : "
        f"« {f.details.get('covered', '')} » a été cachée et "
        f"« {f.details.get('replacement', '')} » placée par-dessus. Ceci est "
        f"corroboré par les métadonnées Producer/Creator du document, qui "
        f"indiquent qu'il a été enregistré par un outil d'édition interactif."
        if f.details and f.details.get('covered') is not None
        else ("Une valeur a été masquée par un rectangle puis ressaisie "
              "par-dessus, corroboré par les métadonnées Producer/Creator du "
              "document indiquant l'usage d'un outil d'édition interactif.")
    ),
    "OVERLAY_OPAQUE_FILL_OVER_TEXT": lambda f: (
        f"Un rectangle opaque recouvre du texte toujours présent "
        f"(« {f.details.get('hidden', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('hidden')
        else "Un rectangle opaque recouvre du texte encore récupérable en dessous."
    ),
    "OVERLAY_CONFLICTING_TEXT": lambda f: (
        "Le modèle du courrier contient encore une ancienne version, qui n'est pas "
        "visible. Les valeurs signées par son 2D-Doc correspondent à la page."
        if f.details and f.details.get('letter_template')
        else "Deux valeurs contradictoires se superposent au même endroit, "
        "suggérant que la valeur d'origine a été ressaisie."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED": lambda f: (
        f"Une valeur a changé entre deux versions : "
        f"« {f.details.get('old_value', '')} » est devenue "
        f"« {f.details.get('new_value', '')} »."
        if f.details and f.details.get('old_value') is not None
        else "Une valeur a changé entre deux versions."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED": lambda f: (
        f"Une valeur a changé entre deux versions : "
        f"« {f.details.get('old_value', '')} » est devenue "
        f"« {f.details.get('new_value', '')} ». Ceci est corroboré par le fait "
        f"que la version ayant introduit ce changement a été enregistrée par "
        f"un outil d'édition interactif."
        if f.details and f.details.get('old_value') is not None
        else ("Une valeur a changé entre deux versions, "
              "corroboré par le fait que la version ayant introduit "
              "ce changement a été enregistrée par un outil d'édition "
              "interactif.")
    ),
    "OVERLAY_REVISION_TEXT_CHANGED": lambda f: (
        f"La mention « {f.details['old_value']} » a été retirée entre deux versions "
        f"enregistrées de ce document."
        if f.details and f.details.get('old_value') and not f.details.get('new_value') else
        f"Un texte a été réécrit entre deux versions enregistrées de ce "
        f"document : « {f.details.get('old_value', '')} » est devenu "
        f"« {f.details.get('new_value', '')} »."
        if f.details and f.details.get('old_value') is not None
        else "Un texte a été réécrit entre deux versions enregistrées de ce document."
    ),
    "OVERLAY_ANNOTATION_OVER_VALUE": lambda f: (
        f"Quelqu'un a saisi « {f.details['new_value']} » par-dessus "
        f"« {f.details['old_value']} », que la page contient encore dessous."
    ),
    "OVERLAY_VECTOR_OUTLINED_TOTAL": lambda f: (
        "Le total à payer est dessiné, pas écrit : aucun texte ne se trouve derrière "
        "ses chiffres, contrairement au reste de la page."
    ),
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE": lambda f: (
        f"Une image montre « {f.details['new_value']} » par-dessus "
        f"« {f.details['old_value']} », que la page contient encore dessous."
    ),
    "OVERLAY_IMAGE_OVER_VALUE": lambda f: (
        f"Une image est placée sur une valeur toujours présente "
        f"(« {f.details.get('covered', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('covered')
        else "Une image est placée sur une valeur encore récupérable en dessous."
    ),
    "OVERLAY_IMAGE_OVER_TEXT": lambda f: (
        f"Une image est placée sur du texte toujours présent "
        f"(« {f.details.get('covered', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('covered')
        else "Une image est placée sur du texte encore récupérable en dessous."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT": lambda f: (
        f"Une copie invisible d'une valeur ne correspond pas à ce qui est "
        f"affiché sur la page : le texte caché indique "
        f"« {f.details.get('instances', [{}])[0].get('hidden', '')} » alors que le "
        f"texte visible indique "
        f"« {f.details.get('instances', [{}])[0].get('visible', '')} » — un lecteur "
        f"extrayant le texte obtiendrait une valeur différente de celle vue par "
        f"un humain."
        if f.details and f.details.get('instances')
        else ("Une copie invisible d'une valeur ne correspond pas à ce qui est "
              "affiché sur la page.")
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED": lambda f: (
        f"Une copie invisible d'une valeur ne correspond pas à ce qui est "
        f"affiché sur la page : le texte caché indique "
        f"« {f.details.get('instances', [{}])[0].get('hidden', '')} » alors que le "
        f"texte visible indique "
        f"« {f.details.get('instances', [{}])[0].get('visible', '')} ». Ceci est "
        f"corroboré par les métadonnées Producer/Creator du document, qui "
        f"indiquent qu'il a été enregistré par un outil d'édition interactif."
        if f.details and f.details.get('instances')
        else ("Une copie invisible d'une valeur ne correspond pas à ce qui est "
              "affiché sur la page, corroboré par les métadonnées "
              "Producer/Creator du document indiquant l'usage d'un outil "
              "d'édition interactif.")
    ),
    "INVISIBLE_TEXT_INJECTION": lambda f: (
        f"Du texte invisible porteur d'une valeur "
        f"(« {f.details.get('instances', [{}])[0].get('hidden', '')} ») est "
        f"caché dans une zone vide de la page."
        if f.details and f.details.get('instances')
        else "Du texte invisible porteur d'une valeur est caché dans une zone vide de la page."
    ),
    "PROVENANCE_PRODUCER_MISMATCH": lambda f: (
        f"La structure interne du PDF correspond à "
        f"{(f.details or {}).get('structural_tool', 'un outil de conversion').replace('_', ' ')}, "
        f"ce qui contredit le logiciel indiqué dans ses métadonnées."
    ),
    "PROVENANCE_LAUNDERED": lambda f: (
        f"La structure interne du PDF montre qu'il a été réécrit par "
        f"{(f.details or {}).get('structural_tool', 'un outil de conversion').replace('_', ' ')}, "
        f"mais les métadonnées Producer ont été supprimées."
    ),
    "PROVENANCE_FILE_REWRITTEN": lambda f: (
        f"Les métadonnées donnent {_rewrite_names(f)[1] or 'un autre logiciel'} "
        f"comme logiciel d'origine, mais le fichier a été écrit par "
        f"{_rewrite_names(f)[0] if (f.details or {}).get('engine') else 'une bibliothèque PDF'} : "
        f"il a été réenregistré après son émission, ce qui efface les traces "
        f"que laisse une retouche."
    ),
    "PROVENANCE_WRITER_UNVERIFIED": _writer_unverified_fr,
    "ARITH_VISIBLE_TOTALS_MISMATCH": lambda f: (
        f"La facture ne tombe pas juste : {_eur_fr(f.details['net'])} hors taxes plus "
        f"{_eur_fr(f.details['vat'])} de TVA donne {_eur_fr(f.details['expected'])}, mais le "
        f"total affiché est {_eur_fr(f.details['gross'])}."
        if f.details["vat"] else
        f"La facture ne tombe pas juste : elle affiche {_eur_fr(f.details['net'])} hors taxes et un "
        f"total de {_eur_fr(f.details['gross'])}, et aucun montant imprimé n'explique l'écart."
    ),
    "ARITH_VISIBLE_VAT_RATE_MISMATCH": lambda f: (
        f"La TVA est fausse : {str(f.details['rate']).removesuffix('.0').replace('.', ',')} % de {_eur_fr(f.details['net'])} donne "
        f"{_eur_fr(f.details['expected'])}, mais la facture affiche {_eur_fr(f.details['vat'])}."
    ),
    "ARITH_VISIBLE_LINES_MISMATCH": lambda f: (
        f"Les lignes de la facture font {_eur_fr(f.details['lines'])} au total, mais le total "
        f"hors taxes affiché est {_eur_fr(f.details['net'])}."
    ),
    "ARITH_IBAN_MISMATCH": lambda f: (
        f"Les données de facture électronique intégrées au fichier contiennent un compte "
        f"bancaire que la page n'affiche pas (IBAN {', '.join(f.details['hidden_ibans'])}). "
        f"Un logiciel de comptabilité lit ces données, pas la page : vérifiez le compte avant de payer."
        if (f.details or {}).get("hidden_ibans") else
        f"Le compte bancaire indiqué sur la page (IBAN "
        f"{', '.join(f.details.get('visible_ibans', []))}) ne correspond pas au "
        f"compte de paiement des données de facture électronique intégrées "
        f"({', '.join(f.details.get('xml_ibans', []))}) — signature d'une "
        f"redirection de paiement."
        if f.details else ("Le compte bancaire (IBAN) visible ne correspond pas "
                           "aux données de paiement de la facture électronique intégrée.")
    ),
    "ARITH_XML_INTERNAL_INCONSISTENT": lambda f: (
        f"Les données de la facture électronique intégrée ne sont pas cohérentes : "
        f"base {f.details.get('basis', 0):,.2f} + taxe {f.details.get('tax', 0):,.2f} "
        f"ne correspond pas au total {f.details.get('grand', 0):,.2f}."
        if f.details else "Les totaux de la facture électronique intégrée ne sont pas cohérents."
    ),
    "ARITH_XML_VISIBLE_MISMATCH": lambda f: (
        f"Les données de facture électronique intégrées au fichier demandent {_eur_fr(f.details['due'])}, "
        f"alors que la facture fait {_eur_fr(f.details['grand'])} et que la page n'affiche pas le montant "
        f"le plus élevé. Un logiciel de comptabilité paie le montant de ces données."
        if (f.details or {}).get("due") else
        f"Le total imprimé sur la page ({f.details.get('visible', 0):,.2f}) ne "
        f"correspond à aucun total des données de facture électronique intégrées. "
        f"Les montants visibles et lisibles par machine divergent."
        if f.details else ("Le total imprimé ne correspond pas aux données de "
                           "facture électronique intégrées.")
    ),
    "ARITH_XML_DOC_TYPE_MISMATCH": lambda f: (
        "La page est une facture à payer, mais les données de facture électronique intégrées au fichier "
        "déclarent un avoir : un logiciel de comptabilité enregistrerait l'inverse de ce que dit la page."
    ),
    "ARITH_BANK_TOTALS_MISMATCH": lambda f: (
        f"Le relevé ne tombe pas juste : ses opérations au {'débit' if f.details['side'] == 'debit' else 'crédit'} font "
        f"{_eur_fr(f.details['operations'])}, mais le total affiché est {_eur_fr(f.details['printed'])}."
    ),
    "ARITH_BANK_BALANCE_MISMATCH": lambda f: (
        f"Le relevé ne tombe pas juste : l'ancien solde et les opérations mènent à "
        f"{_eur_fr(f.details['expected'])}, mais le nouveau solde affiché est {_eur_fr(f.details['printed'])}."
    ),
    "CONTENT_AMOUNT_WORDS_MISMATCH": lambda f: (
        f"Le montant écrit en lettres ({_eur_fr(f.details['words'])}) n'est pas celui "
        + (f"écrit en chiffres à côté ({_eur_fr(f.details['figures'])})."
           if f.details['figures'] is not None else "écrit en chiffres : aucun montant du document n'y correspond.")
    ),
    "PAYSLIP_NET_EXCEEDS_GROSS": lambda f: (
        f"Le net avant impôt ({_eur_fr(f.details['net_before_tax'])}) dépasse le salaire "
        f"brut ({_eur_fr(f.details['gross'])})."
    ),
    "PAYSLIP_GROSS_CONTRIB_MISMATCH": lambda f: (
        f"Le salaire brut ({_eur_fr(f.details['gross'])}) moins les cotisations "
        f"({_eur_fr(f.details['contributions'])}) donne {_eur_fr(f.details['expected'])}, mais "
        f"le net avant impôt affiché est {_eur_fr(f.details['net_before_tax'])}."
    ),
    "PAYSLIP_TAXABLE_EXCEEDS_CUMUL": lambda f: (
        f"Le net imposable du mois ({_eur_fr(f.details['taxable_net'])}) dépasse le cumul "
        f"depuis janvier ({_eur_fr(f.details['taxable_cumul'])})."
    ),
    "PAYSLIP_TRANSFER_MISMATCH": lambda f: (
        f"Le bulletin annonce un virement de {_eur_fr(f.details['transfer'])}, mais le net "
        f"payé affiché est {_eur_fr(f.details['net_paid'])}."
    ),
    "PAYSLIP_NET_MISMATCH": lambda f: (
        f"Le bulletin ne tombe pas juste : net avant impôt {_eur_fr(f.details['net_before_tax'])} "
        f"moins prélèvement à la source {_eur_fr(f.details['pas_amount'])} donne "
        f"{_eur_fr(f.details['expected'])}, mais le net payé affiché est {_eur_fr(f.details['net_paid'])}."
        if f.details else "Le net payé du bulletin ne correspond pas à ses autres montants."
    ),
    "PAYSLIP_PAS_RATE_MISMATCH": lambda f: (
        f"Le prélèvement à la source affiché ({_eur_fr(f.details['amount'])}) ne correspond pas "
        f"à sa base {_eur_fr(f.details['base'])} au taux affiché ({_eur_fr(f.details['rate']).rstrip('0').rstrip(',')} %), "
        f"qui donne {_eur_fr(f.details['expected'])}."
        if f.details else "Le prélèvement à la source ne correspond pas à sa base et à son taux."
    ),
    "PAYSLIP_PAID_BEFORE_PERIOD": lambda f: (
        f"Le salaire est indiqué payé le {_date_fr(f.details['payment_date'])}, avant même "
        f"le début de la période de paie ({_date_fr(f.details['period_start'])})."
        if f.details else "La date de paiement précède la période de paie."
    ),
    "TWOD_DOC_FIELD_MISMATCH": lambda f: (
        f"Le code 2D-Doc signé indique {f.details.get('field', 'un champ')} "
        f"= « {f.details.get('expected', '')} », mais le texte visible montre "
        "autre chose — la valeur imprimée a pu être modifiée."
        if f.details else
        "Un champ du code 2D-Doc signé ne correspond pas au texte visible."),
    "TWOD_DOC_CONSISTENT": lambda f: (
        "Tous les champs du code 2D-Doc signé correspondent au texte visible."),
    "TWOD_DOC_SIGNATURE_VALID": lambda f: (
        "La signature cryptographique du code 2D-Doc est valide et ses champs "
        "correspondent au texte visible : les données clés du document sont "
        "authentiques."),
    "TWOD_DOC_SIGNATURE_INVALID": lambda f: (
        "La signature cryptographique du code 2D-Doc est invalide : les "
        "données du code ont été modifiées ou fabriquées."),
    "FORENSICS_ELA_MAJOR_EDIT": lambda f: (
        "L'analyse des niveaux d'erreur révèle une zone dont l'historique de "
        "compression diffère nettement du reste de la page — compatible avec "
        "un collage ou une retouche."),
    "FORENSICS_ELA_MINOR_EDIT": lambda f: (
        "L'analyse des niveaux d'erreur révèle une petite zone à l'historique "
        "de compression différent — possible retouche."),

    # --- dates ---
    "META_FUTURE_CREATION_DATE": lambda f: (
        "La date de création du PDF est définie dans le futur, "
        "ce qui est impossible pour un document légitime."
    ),
    "META_DOCUMENT_MODIFIED": lambda f: (
        "Les informations du fichier ont été mises à jour après sa création, "
        "mais ses pages sont identiques à l'original."
        if f.details and f.details.get('visible_content_changed') is False
        else f"Le fichier a été réenregistré par {f.details['delivered_by']}, un outil de serveur. "
        "Il n'a rien ajouté aux pages."
        if f.details and f.details.get('delivered_by')
        else "Le fichier a été produit en une fois à partir d'un document Word, dont il reprend les dates."
        if f.details and f.details.get('word_dates')
        else f"Le document a été modifié "
        f"{_count(int(f.details['time_difference_hours'] // 24), 'jour')} après sa création."
        if f.details and f.details.get('time_difference_hours', 0) >= 24
        else f"Le document a été modifié "
        f"{_decimal_fr(f.details['time_difference_hours'])} h après sa création."
        if f.details and f.details.get('time_difference_hours', 0) >= 1
        else f"Le document a été modifié "
        f"{_count(int(f.details['time_difference_hours'] * 60), 'minute')} après sa création."
        if f.details and f.details.get('time_difference_hours')
        else "Le document a été modifié après sa création initiale."
    ),
    "META_IMPOSSIBLE_DATES": lambda f: (
        "La date de modification est antérieure à la date de création, "
        "ce qui indique une anomalie dans les métadonnées."
    ),
    "CONTENT_FAR_FUTURE_DATE": lambda f: (
        f"Une date lointaine dans le futur a été trouvée"
        f" ({f.details.get('date', '')})"
        f"{' près de : ' + f.details.get('context', '') if f.details and f.details.get('context') else ''}."
        if f.details else "Une date lointaine dans le futur a été trouvée dans le document."
    ),
    "CONTENT_VERY_OLD_DATE": lambda f: (
        "Une date suspicieusement ancienne (avant 2000) a été trouvée dans le document."
    ),
    "CONTENT_ANACHRONISM_SERVICE": lambda f: (
        "La date de prestation est postérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_ANACHRONISM_DUE": lambda f: (
        "La date d'échéance est antérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_ANACHRONISM_ORDER": lambda f: (
        "La date de commande est postérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_FUTURE_DOCUMENT_DATE": lambda f: (
        "La date du document est dans le futur."
    ),
    "CONTENT_DATE_CREATION_MISMATCH": lambda f: (
        "Le fichier a été créé après la date écrite dedans — en général un "
        "duplicata ou un document retéléchargé plus tard."
        if f.details and f.details.get("direction") == "created_after"
        else "Le fichier a été créé avant la date écrite dedans : c'est "
             "inhabituel, et typique d'une date modifiée."),
    "CONTENT_EXPIRED_DOCUMENT": lambda f: (
        "Le document fait référence à une période de validité déjà expirée."),

    # --- identity ---
    "CONTENT_INVALID_SIRET": lambda f: (
        f"Le numéro SIRET ({f.details.get('siret', 'inconnu')}) a un checksum invalide."
        if f.details else "Un numéro SIRET avec un checksum invalide a été trouvé."
    ),
    "CONTENT_INVALID_SIREN": lambda f: (
        f"Le numéro SIREN ({f.details.get('siren', 'inconnu')}) a un checksum invalide."
        if f.details else "Un numéro SIREN avec un checksum invalide a été trouvé."
    ),
    "CONTENT_INVALID_VAT": lambda f: (
        f"Le numéro de TVA ({f.details.get('vat', 'inconnu')}) est invalide."
        if f.details else "Un numéro de TVA invalide a été trouvé."
    ),
    "CONTENT_SIREN_VAT_MISMATCH": lambda f: (
        "Le numéro SIREN dérivé du numéro de TVA ne correspond pas "
        "au SIREN/SIRET trouvé dans le document."
    ),
    "CONTENT_MISSING_COMPANY_ID": lambda f: (
        "Aucun numéro SIRET, SIREN ou RCS n'a été trouvé, "
        "ce qui est obligatoire sur les factures françaises."
    ),
    "CONTENT_INCONSISTENT_REFERENCES": lambda f: (
        _references_sentence(f.details.get("unique_references"), "fr")
        if f.details else "Des numéros de référence incohérents ont été trouvés."
    ),
    "CONTENT_REFERENCE_DATE_MISMATCH": lambda f: (
        "Le numéro de référence de la facture ne correspond pas à la date de facture."
    ),
    "EXTERNAL_SIRET_NOT_FOUND": lambda f: (
        f"Le numéro SIRET ({f.details.get('siret', 'inconnu')}) n'a pas été trouvé "
        f"dans le registre officiel français."
        if f.details else "Un numéro SIRET n'a pas été trouvé dans le registre officiel."
    ),
    "EXTERNAL_SIREN_NOT_FOUND": lambda f: (
        f"Le numéro SIREN ({f.details.get('siren', 'inconnu')}) n'a pas été trouvé "
        f"dans le registre officiel français."
        if f.details else "Un numéro SIREN n'a pas été trouvé dans le registre officiel."
    ),
    "EXTERNAL_COMPANY_CLOSED": lambda f: (
        f"L'entreprise \"{f.details.get('company_name', 'inconnue')}\" est enregistrée "
        f"comme fermée/inactive"
        + (f" depuis le {_date_fr(f.details['closure_date'])}." if f.details.get("closure_date") else ".")
        if f.details else "L'entreprise est enregistrée comme fermée/inactive."
    ),
    "EXTERNAL_COMPANY_NAME_MISMATCH": lambda f: (
        f"Le nom de l'entreprise dans le document ne correspond pas au registre officiel "
        f"(attendu : \"{f.details.get('name_in_registry', 'inconnu')}\")."
        if f.details else "Le nom de l'entreprise ne correspond pas au registre officiel."
    ),
    "EXTERNAL_VAT_INVALID": lambda f: (
        f"Le numéro de TVA ({f.details.get('vat', 'inconnu')}) est invalide "
        f"selon le système EU VIES."
        if f.details else "Un numéro de TVA est invalide selon EU VIES."
    ),
    "CONTENT_FOREIGN_IBAN_FR_ISSUER": lambda f: (
        f"Une entreprise française demande à être payée uniquement sur un compte étranger (IBAN "
        f"{(f.details or {}).get('iban', '')}). Vérifiez auprès d'elle, par un numéro que vous avez déjà."
    ),
    "ARITH_XML_HIDDEN_IBAN": lambda f: (
        f"Les données de facture électronique intégrées au fichier font payer une entreprise française "
        f"sur un compte étranger que la page n'affiche pas (IBAN {(f.details or {}).get('iban', '')}). "
        f"Vérifiez auprès d'elle, par un numéro que vous avez déjà."
    ),
    "CONTENT_INVALID_IBAN": lambda f: (
        f"L'IBAN {f.details['iban']} imprimé sur le document échoue à sa clé de "
        "contrôle (mod 97) — faute de frappe ou numéro de compte inventé."
        if f.details and f.details.get("iban")
        else "Un IBAN imprimé sur le document échoue à sa clé de contrôle."
    ),
    "CONTENT_INVALID_NIR": lambda f: (
        f"Le numéro de sécurité sociale {f.details['nir']} figurant sur le document "
        "échoue à sa clé de contrôle — faute de frappe ou numéro inventé."
        if f.details and f.details.get("nir")
        else "Un numéro de sécurité sociale figurant sur le document échoue à sa clé de contrôle."
    ),
    "EXTERNAL_IBAN_INVALID": lambda f: (
        "Un IBAN imprimé sur le document échoue à sa somme de contrôle — ce "
        "ne peut pas être un compte réel."),
    "EXTERNAL_IBAN_VERIFICATION_FAILED": lambda f: (
        "L'IBAN n'a pas pu être vérifié."),
    # L'erreur brute de l'API (proxy, délai, statut HTTP) reste dans les logs
    # serveur : illisible pour le lecteur, et elle expose des détails internes.
    "EXTERNAL_SIRET_VERIFICATION_FAILED": lambda f: (
        f"Le registre officiel des entreprises n'a pas pu être consulté pour "
        f"vérifier le SIRET {(f.details or {}).get('siret', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),
    "EXTERNAL_SIREN_VERIFICATION_FAILED": lambda f: (
        f"Le registre officiel des entreprises n'a pas pu être consulté pour "
        f"vérifier le SIREN {(f.details or {}).get('siren', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),
    "EXTERNAL_VAT_VERIFICATION_FAILED": lambda f: (
        f"Le service européen de la TVA (VIES) n'a pas pu être consulté pour "
        f"vérifier le numéro {(f.details or {}).get('vat', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),

    # --- identity (famille MRZ — formulations dédiées pour la parité EN/FR ;
    # le texte anglais correspondant existe car identity/ ne construit ses
    # messages qu'en français) ---
    "MRZ_DOC_NUMBER_CHECK_FAIL": lambda f: (
        "Le numéro de document échoue à son chiffre de contrôle MRZ — un "
        "document authentique ne peut pas échouer à ce test."),
    "MRZ_DOB_CHECK_FAIL": lambda f: (
        "La date de naissance échoue à son chiffre de contrôle MRZ."),
    "MRZ_DOB_IMPOSSIBLE": lambda f: (
        "La date de naissance encodée dans la MRZ est impossible."),
    "MRZ_EXPIRY_CHECK_FAIL": lambda f: (
        "La date d'expiration échoue à son chiffre de contrôle MRZ."),
    "MRZ_DOCUMENT_EXPIRED": lambda f: (
        "La pièce d'identité est expirée."),
    "MRZ_OPTIONAL_CHECK_FAIL": lambda f: (
        "Le champ optionnel de la MRZ échoue à son chiffre de contrôle."),
    "MRZ_FINAL_CHECK_FAIL": lambda f: (
        "Le chiffre de contrôle global de la MRZ échoue — la zone de lecture "
        "automatique a été altérée ou mal saisie."),
    "MRZ_INVALID_SEX": lambda f: (
        "Le champ sexe de la MRZ contient une valeur invalide."),
    "MRZ_DOC_TYPE_UNEXPECTED": lambda f: (
        "Le code de type de document MRZ ne correspond pas à ce type de pièce."),
    "MRZ_PASSPORT_TYPE_UNUSUAL": lambda f: (
        "Le code de type MRZ du passeport est inhabituel."),
    "MRZ_ISSUER_FORMAT_INVALID": lambda f: (
        "Le code pays émetteur de la MRZ est mal formé."),
    "MRZ_NAME_FORMAT_INVALID": lambda f: (
        "Le champ nom de la MRZ est mal formé."),
    "MRZ_NATIONALITY_FORMAT_INVALID": lambda f: (
        "Le code nationalité de la MRZ est mal formé."),
    "MRZ_DOC_NUMBER_FORMAT_INVALID": lambda f: (
        "Le numéro de document de la MRZ est mal formé."),
    "MRZ_CNI_TYPE_UNEXPECTED": lambda f: (
        "Le code de type MRZ de la carte d'identité française est inattendu."),
    "MRZ_CNI_OPTIONAL2_NOT_EMPTY": lambda f: (
        "Un champ MRZ de la carte d'identité française qui doit rester vide "
        "ne l'est pas."),
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH": lambda f: (
        "Le champ émetteur de la passport card américaine contredit le type "
        "de document."),
    "MRZ_US_VALIDITY_PERIOD_UNEXPECTED": lambda f: (
        "La période de validité du document américain n'est pas la période "
        "standard."),
    "MRZ_VALIDITY_PERIOD_UNUSUAL": lambda f: (
        "La période de validité du document est inhabituelle pour son type."),

    # --- visual ---
    "VISUAL_QR_URL_SHORTENER": lambda f: (
        f"Un QR code utilise un raccourcisseur d'URL ({f.details.get('domain', 'inconnu')}), "
        f"ce qui peut masquer la vraie destination."
        if f.details else "Un QR code utilise un raccourcisseur d'URL."
    ),
    "VISUAL_QR_SUSPICIOUS_TLD": lambda f: (
        f"Un QR code pointe vers un domaine suspect "
        f"({f.details.get('domain', 'inconnu')})."
        if f.details else "Un QR code pointe vers un domaine suspect."
    ),
    "VISUAL_QR_EPC_IBAN_MISMATCH": lambda f: (
        f"Le QR code de paiement crédite le compte {(f.details or {}).get('qr_iban', '')}, "
        f"mais la page affiche {(f.details or {}).get('iban', 'un autre compte')}."
    ),
    "VISUAL_QR_EPC_KEPT_MISMATCH": lambda f: (
        "Une image du fichier est un QR code de paiement qui ne correspond pas à la page : il "
        + (f"paie sur le compte {f.details['qr_iban']}, alors que la page affiche {f.details['iban']}"
           if "qr_iban" in (f.details or {}) else
           f"demande {_eur_fr((f.details or {}).get('qr_amount', 0))} EUR, un montant absent du document")
        + ". Soit le document a été modifié, soit l'image vient d'un ancien document qui a servi de modèle."
    ),
    "VISUAL_QR_AMOUNT_MISMATCH": lambda f: (
        f"Le QR code du document indique {f.details['amount']}, ce n'est pas le total imprimé."
    ),
    "VISUAL_QR_EPC_AMOUNT_MISMATCH": lambda f: (
        f"Le QR code de paiement demande {(f.details or {}).get('qr_amount', 0):.2f} EUR, "
        "un montant qui n'est imprimé nulle part dans le document."
    ),
    "VISUAL_QR_DOMAIN_MISMATCH": lambda f: (
        f"Un QR code pointe vers {f.details.get('qr_domain', 'un domaine inattendu')}, "
        f"qui ne correspond pas aux domaines attendus."
        if f.details else "Un domaine de QR code ne correspond pas au domaine attendu."
    ),
    "VISUAL_CONVERTER_WATERMARK": lambda f: (
        f"Un filigrane de convertisseur/éditeur a été détecté "
        f"(\"{f.details.get('matched_text', '')}\")."
        if f.details and f.details.get('matched_text')
        else "Un filigrane de convertisseur/éditeur a été détecté."
    ),

    # --- images ---
    "IMAGES_SCREENSHOT_DETECTED": lambda f: (
        "Une image aux dimensions typiques d'un écran a été détectée, "
        "suggérant que le document est peut-être une capture d'écran."
    ),
    "IMAGES_IMAGE_ONLY_PDF": lambda f: (
        "Le document n'est fait que d'images, sans texte : scan, photo ou capture d'écran."
    ),
    "IMAGES_MOSTLY_IMAGE_PDF": lambda f: (
        "Le document est principalement composé d'images avec très peu de texte."
    ),
    "IMAGES_NO_IMAGES": lambda f: (
        "Le document ne contient aucune image (pas de logo ni d'en-tête) — "
        "inhabituel pour un document professionnel."
    ),
    "IMAGES_EXIF_DATE_AFTER_DOC": lambda f: (
        "Une image intégrée porte une date EXIF POSTÉRIEURE à la date de "
        "création du document — elle a été créée après le document lui-même."),
    "IMAGES_EXIF_EDITOR_SOFTWARE": lambda f: (
        "Une image intégrée a été enregistrée par un éditeur d'images (selon "
        "ses données EXIF). Courant pour un logo ; significatif seulement "
        "avec d'autres indices."),

    # --- security ---
    "STRUCT_JAVASCRIPT_DETECTED": lambda f: (
        "Le PDF contient du code JavaScript, ce qui est suspect "
        "et potentiellement dangereux."
    ),
    "STRUCT_EMBEDDED_FILES": lambda f: (
        f"Le PDF contient {_count(f.details.get('file_count', '?'), 'fichier embarqué', 'fichiers embarqués')}, "
        + ("qui pourrait être malveillant." if f.details.get('file_count') == 1
           else "qui pourraient être malveillants.")
        if f.details else "Le PDF contient des fichiers embarqués."
    ),
    "STRUCT_ATTACHMENT_REPLACED": lambda f: (
        "Un fichier joint au document n'a pas l'empreinte ou la taille notée à côté de lui : "
        "il a sans doute été remplacé."
    ),
    "STRUCT_EINVOICE_XML_MISSING": lambda f: (
        "Le document se dit facture électronique, mais son fichier de données a disparu "
        "(certains outils qui compressent les PDF le perdent aussi) : les montants imprimés ne peuvent "
        "pas lui être comparés."
    ),
    "STRUCT_HIDDEN_ANNOTATIONS": lambda f: (
        "Des annotations cachées ont été trouvées dans le PDF."
    ),
    "STRUCT_SUSPICIOUS_ANNOTATIONS": lambda f: (
        "Des types d'annotations suspects ont été trouvés dans le PDF "
        "(pièces jointes, multimédia, etc.)."
    ),
    "STRUCT_XMP_EDITOR_MISMATCH": lambda f: (
        f"Le scan porte la trace d'un passage par {(f.details or {}).get('detected_editor', 'un autre outil')}."
        if (f.details or {}).get("is_scanned") else
        f"Créé avec {(f.details or {}).get('original_producer') or 'un outil'}, "
        f"puis enregistré avec {(f.details or {}).get('detected_editor', 'un autre outil')}."
    ),
    "STRUCT_XMP_DATE_MISMATCH": lambda f: (
        f"Les métadonnées XMP du fichier gardent la trace d'un changement "
        f"{f.details['difference_days']} jours après la date de modification "
        f"affichée."
        if f.details and f.details.get("date_field") == "ModifyDate" else
        f"La date de création affichée est antérieure de "
        f"{f.details['difference_days']} jours à celle enregistrée dans les "
        f"métadonnées XMP du fichier — signe d'une date antidatée."
        if f.details and f.details.get("difference_days")
        else "La date de création affichée ne correspond pas à celle "
        "enregistrée dans les métadonnées XMP du fichier."
    ),
    "STRUCT_PAGE_TWO_WRITERS": lambda f: (
        f"Deux programmes ont écrit la page {f.details['page_number']} : un dessin posé sur la ligne "
        f"« {f.details['text']} » ne vient pas du même que le reste de la page. C'est ce que laisse une "
        "valeur cachée ou redessinée, ou une petite image ajoutée par un logiciel."
        if f.details.get("drawn") else
        f"Deux programmes ont écrit la page {f.details['page_number']} : « {f.details['text']} » ne vient "
        "pas du même que le reste de la page. C'est ce que laisse un texte retapé sur un document, "
        "ou une mention ajoutée par un logiciel."
    ),
    "STRUCT_KEPT_TEXT_DIFFERS": lambda f: (
        f"Le fichier garde {_KEPT_TEXT_FR[f.details['place']]}"
        + (f" qui ne correspond pas à la page (« {f.details['text']} »)" if f.details["text"] else "")
        + " : soit la page a été modifiée depuis, soit cela vient d'un ancien document qui a servi de modèle."
        if f.details else "Le fichier garde un texte qui ne correspond pas à la page."
    ),
    "STRUCT_DATE_AFTER_LAST_SAVE": lambda f: (
        f"Le fichier indique un dernier enregistrement le {_date_fr(f.details['last_save'])}, mais "
        f"{_LATER_FR.get(f.details['place'], 'il contient une date postérieure').format(name=_named(f, ', « ', ' »,'))} "
        f"({_date_fr(f.details['date'])}) : il a sans doute été créé ou modifié "
        f"depuis (certains outils régénèrent aussi un ancien document en gardant ses dates)."
        if f.details else "Le fichier contient une date postérieure à son dernier enregistrement."
    ),
    # --- signature (constats négatifs uniquement ; les codes positifs ne
    # produisent jamais de puce) ---
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING": lambda f: (
        "Le document a été modifié après avoir été signé : sa signature "
        "numérique ne couvre plus ce que la page affiche."
    ),
    "STRUCT_SIGNATURE_REMOVED": lambda f: (
        "Le document contient une signature numérique vide, qui ne protège rien : soit elle a été "
        "effacée, soit le document a été envoyé avant d'être signé."
        if (f.details or {}).get("trace") == "emptied"
        else "Le document a été signé, puis sa signature a été retirée : le fichier en garde "
             "des traces (certains outils qui compressent ou fusionnent des PDF la perdent aussi)."
    ),
    "STRUCT_CLAIMED_SIG_MISSING": lambda f: (
        "La page affirme porter une signature électronique certifiée, mais le fichier n'en contient "
        "aucune (un document signé puis réimprimé en PDF la perd aussi)."
    ),
    "STRUCT_SIGNATURE_INVALID": lambda f: (
        "La signature numérique du document a échoué à la vérification "
        "cryptographique : elle n'a pas été faite avec la clé du certificat "
        "qu'elle porte."
    ),
    "STRUCT_SIGNATURE_SELF_SIGNED": lambda f: (
        "Le document est signé avec un certificat fait par le signataire : on peut y écrire n'importe quel nom."
    ),
    "STRUCT_SIGNATURE_NOT_TRUSTED": lambda f: (
        "Le document est signé, mais le certificat ne figure pas sur la liste "
        "de confiance de l'UE."
    ),
    "STRUCT_SIGNATURE_UNVERIFIABLE": lambda f: (
        "Le document porte une signature dans un format qui n'a pas pu être vérifié."
    ),

    # --- other (codes de statut du pipeline) ---
    "EXTRACTION_FAILED": lambda f: (
        "Le fichier est protégé par mot de passe et n'a pas pu être lu. "
        "Envoyez une copie sans mot de passe."
        if (f.details or {}).get("encrypted")
        else "Le fichier n'a pas pu être lu comme un PDF valide et ne peut "
             "donc pas être vérifié."),
    "MODULE_ERROR": lambda f: (
        f"Une analyse ({f.details.get('module', '?')}) a échoué sur ce "
        "document et a été ignorée."
        if f.details else "Une analyse a échoué sur ce document et a été ignorée."),
    "COVERAGE_NO_TEXT_LAYER": lambda f: (
        "Le document contient trop peu de texte : les vérifications de contenu "
        "n'ont pas pu être effectuées."
        if not (f.details or {}).get("scan", True) else
        "Le document est un scan. Le texte que lisent les logiciels est une copie "
        "cachée de l'image, et rien ne prouve que les deux disent la même chose."
        if (f.details or {}).get("ocr_layer") else
        "Le document ne contient aucune couche de texte exploitable (scan ou "
        "photo) ; les vérifications de contenu n'ont pas pu être effectuées."),
}


# =============================================================================
# VERDICT TEMPLATES
# =============================================================================

# Verdicts are selected based on risk level.
# When tampering or dates are the dominant theme, we pick a more specific verdict.
VERDICTS: dict[str, dict[str, str]] = {
    "CRITICAL": {
        "default": "Do not trust this document.",
        "tampering": "This document shows clear signs of modification.",
        "dates": "Dates in this document indicate modifications after its creation.",
        "identity": "Do not trust this document — identity information is fraudulent.",
        "security": "Do not trust this document — it contains dangerous content.",
    },
    "HIGH": {
        "default": "This document is likely fraudulent.",
        "tampering": "This document has been altered after creation.",
        "dates": "This document contains suspicious date inconsistencies.",
        "identity": "The originator of this document could not be verified.",
        "origin": "This document was created with suspicious tools.",
    },
    "MEDIUM": {
        "default": "This document has issues that need verification.",
        "tampering": "This document may have been edited.",
        "dates": "Dates in this document are inconsistent.",
        "origin": "The origin of this document raises questions.",
    },
    "LOW": {
        # Never "no issues detected": the GENUINE/LOW band starts at score 80,
        # which still allows findings, and they are listed right below.
        "default": "This document looks authentic.",
    },
    "UNVERIFIABLE": {
        "default": "This document could not be read or verified. Treat it with caution and request a valid original.",
    },
}

VERDICTS_FR: dict[str, dict[str, str]] = {
    "CRITICAL": {
        "default": "Ne faites pas confiance à ce document.",
        "tampering": "Ce document présente des signes évidents de modification.",
        "dates": "Les dates de ce document indiquent une ou des modifications ultérieures à la date de création.",
        "identity": "Les informations d'identité de ce document sont frauduleuses.",
        "security": "Ce document contient du contenu dangereux.",
    },
    "HIGH": {
        "default": "Ce document est probablement frauduleux.",
        "tampering": "Ce document a été modifié après sa création.",
        "dates": "Ce document contient des incohérences de dates suspectes.",
        "identity": "L'émetteur de ce document n'a pas pu être vérifié.",
        "origin": "Ce document a été créé avec des outils suspects.",
    },
    "MEDIUM": {
        "default": "Ce document présente des anomalies qui nécessitent une vérification.",
        "tampering": "Ce document a peut-être été modifié.",
        "dates": "Les dates de ce document sont incohérentes.",
        "origin": "L'origine de ce document soulève des questions.",
    },
    "LOW": {
        "default": "Ce document semble authentique.",
    },
    "UNVERIFIABLE": {
        "default": "Ce document n'a pas pu être lu ou vérifié. Traitez-le avec prudence et demandez un original valide.",
    },
}


# Verdict when a modification is PROVEN (result.modification_level, see
# scoring.modification_level). It says what the proof establishes, which the
# risk level alone cannot: a compressed file and a changed amount are both
# "HIGH". Used by generate_rich_summary in place of the theme verdict.
MODIFICATION_VERDICTS: dict[str, str] = {
    "content_changed": "The content of this document was changed after it was issued.",
    "page_edited": "This document was edited with a PDF editor after it was issued.",
    "not_original": "This file is not the one the issuer produced: another tool saved it again.",
}
MODIFICATION_VERDICTS_FR: dict[str, str] = {
    "content_changed": "Le contenu de ce document a été modifié après son émission.",
    "page_edited": "Ce document a été retouché avec un éditeur PDF après son émission.",
    "not_original": "Ce fichier n'est pas celui produit par l'émetteur : un autre outil l'a réenregistré.",
}


def _modification_verdict(result: AnalysisResult, lang: str) -> str | None:
    """Verdict for a proven modification, or None to keep the theme verdict.

    "content_changed" always wins: it is the strongest thing this tool can
    say. The two weaker levels only replace the HIGH verdicts. When other
    findings pulled the score down to CRITICAL, "do not trust this document"
    says more than "another tool saved it again".

    Example:
        band SUSPICIOUS, risk HIGH, level "not_original", lang "fr" ->
        "Ce fichier n'est pas celui produit par l'émetteur : un autre outil
        l'a réenregistré."
    """
    level = getattr(result, "modification_level", None)
    if result.band != "SUSPICIOUS" or level is None:
        return None
    if level != "content_changed" and result.risk_level != "HIGH":
        return None
    verdicts = MODIFICATION_VERDICTS_FR if lang == "fr" else MODIFICATION_VERDICTS
    return verdicts.get(level)


# Coverage-specific UNVERIFIABLE verdicts (spec 2026-07-17). Selected by
# explicit code check in generate_rich_summary: the low-severity coverage
# flag can never win severity-weighted theme dominance, so the VERDICTS
# theme mechanism cannot route to it.
COVERAGE_VERDICT = "This scan cannot be verified."
COVERAGE_VERDICT_FR = "Ce scan ne peut pas être vérifié."
# The same for a blind document that is not a picture (drawn text, a blank page).
NO_TEXT_VERDICT = "This document cannot be verified."
NO_TEXT_VERDICT_FR = "Ce document ne peut pas être vérifié."

# A file that needs a password: say what to send instead.
PASSWORD_VERDICT = "This file is password-protected. Send a copy without the password."
PASSWORD_VERDICT_FR = "Ce fichier est protégé par mot de passe. Envoyez une copie sans mot de passe."


# =============================================================================
# POSITIVE SIGNAL TEMPLATES
# =============================================================================

# When a module has score >= 90 and no flags, we mention it as a positive signal.
# Maps module name -> positive sentence.
POSITIVE_SIGNALS: dict[str, str] = {
    "metadata": "The document metadata is consistent and clean.",
    "content": "All dates and references in the document are consistent.",
    "visual": "No suspicious visual elements were detected.",
    "fonts": "Font usage is consistent with a professional document.",
    "images": "Images show no signs of manipulation.",
    "structure": "The PDF structure is clean with no signs of editing.",
    "external": "Company identification numbers were verified successfully.",
}

# Special positive signal for trusted signatures (detected via flag code)
SIGNATURE_POSITIVE = "The document carries a valid EU-trusted digital signature."

POSITIVE_SIGNALS_FR: dict[str, str] = {
    "metadata": "Les métadonnées du document sont cohérentes et propres.",
    "content": "Toutes les dates et références du document sont cohérentes.",
    "visual": "Aucun élément visuel suspect n'a été détecté.",
    "fonts": "L'utilisation des polices est cohérente avec un document professionnel.",
    "images": "Les images ne présentent aucun signe de manipulation.",
    "structure": "La structure PDF est propre, sans signe de modification.",
    "external": "Les numéros d'identification de l'entreprise ont été vérifiés avec succès.",
}

SIGNATURE_POSITIVE_FR = "Le document porte une signature numérique valide reconnue par l'UE."


# =============================================================================
# CORE LOGIC
# =============================================================================

def _group_flags_by_theme(flags: list[Flag]) -> dict[str, list[Flag]]:
    """
    Group flags by user-facing theme.

    Args:
        flags: All flags from all modules, sorted by severity.

    Returns:
        Dict mapping theme name to list of flags in that theme.
        Flags with unknown codes go into "other".
    """
    groups: dict[str, list[Flag]] = {}

    for flag in flags:
        theme = FLAG_THEME_MAP.get(flag.code, "other")
        if theme not in groups:
            groups[theme] = []
        groups[theme].append(flag)

    return groups


def _get_dominant_theme(grouped: dict[str, list[Flag]]) -> str | None:
    """
    Find the theme with the most severe flags.

    We score each theme by summing severity weights of its flags.
    The theme with the highest total wins.

    Args:
        grouped: Flags grouped by theme.

    Returns:
        The dominant theme name, or None if no flags.
    """
    from src.evidence import GENUINE_CODES

    severity_weight = {"critical": 50, "high": 30, "medium": 15, "low": 5}

    # Exclude themes that aren't used for verdict selection
    verdict_themes = {"origin", "tampering", "dates", "identity", "security"}

    best_theme = None
    best_score = 0

    for theme, flags in grouped.items():
        if theme not in verdict_themes:
            continue
        # GENUINE_CODES (ARITH_XML_CONSISTENT, TWOD_DOC_CONSISTENT, ...) are
        # positive evidence, not tamper findings — _build_bullets already
        # excludes them from the bullet list, and this function must match:
        # otherwise a lone consistency flag can crown "tampering" as the
        # dominant theme and produce a false "may have been edited" verdict
        # with zero real tamper evidence behind it.
        total = sum(severity_weight.get(f.severity, 0) for f in flags
                    if f.code not in GENUINE_CODES)
        if total > best_score:
            best_score = total
            best_theme = theme

    return best_theme


def _build_verdict(risk_level: str, dominant_theme: str | None, lang: str = "en") -> str:
    """
    Pick the most appropriate verdict based on risk level and dominant theme.

    Args:
        risk_level: "LOW", "MEDIUM", "HIGH", "CRITICAL", or "UNVERIFIABLE"
        dominant_theme: The most prominent theme, or None.
        lang: Language code ("en" or "fr").

    Returns:
        A short verdict sentence.
    """
    verdicts = VERDICTS_FR if lang == "fr" else VERDICTS
    level_verdicts = verdicts.get(risk_level, verdicts["MEDIUM"])

    # Try theme-specific verdict first, fall back to default
    if dominant_theme and dominant_theme in level_verdicts:
        return level_verdicts[dominant_theme]
    return level_verdicts["default"]


def is_password_protected(flags: list[Flag]) -> bool:
    """True when the file could not be read because it needs a password."""
    return any(f.code == "EXTRACTION_FAILED" and (f.details or {}).get("encrypted") for f in flags)


def _flag_to_sentence(flag: Flag, lang: str = "en") -> str:
    """
    Convert a single flag into a human-readable sentence.

    Uses the template if available, otherwise falls back to flag.message.

    Args:
        flag: A Flag object.
        lang: Language code ("en" or "fr").

    Returns:
        A sentence describing the finding.
    """
    templates = SENTENCE_TEMPLATES_FR if lang == "fr" else SENTENCE_TEMPLATES
    template_fn = templates.get(flag.code)
    if template_fn:
        try:
            return template_fn(flag)
        except (KeyError, TypeError, AttributeError):
            # If the template fails (missing details key, etc.), fall back
            pass
    # Fallback: use the flag's own message
    return flag.message


def _names_change(flag: Flag) -> bool:
    """
    True when the finding gives the value before and after the edit.

    Example:
        "04/11/2026" became "14/11/2026" -> True; "3 revisions saved" -> False
    """
    details = flag.details or {}
    return "new_value" in details or "replacement" in details


def _is_minor(flag: Flag, holding: Collection[str]) -> bool:
    """True for a low finding, unless it holds the verdict: the reader must see why it is not green."""
    return flag.severity == "low" and flag.code not in holding


def _build_bullets(
    grouped: dict[str, list[Flag]],
    module_results: list[ModuleResult],
    lang: str = "en",
    holding: Collection[str] = (),
) -> list[str]:
    """
    Build a concise list of issues found.

    Only shows problems — no positive signals. Keeps it short: the 2 most
    severe findings per theme, one per code. At equal severity, a finding that
    names the changed value comes first; a critical one is always shown.

    Args:
        grouped: Flags grouped by theme.
        module_results: All module results (unused, kept for API compat).
        holding: Codes that hold the verdict (AnalysisResult.holding_codes).

    Returns:
        List of sentences, each one becoming a bullet point in the UI.
        Empty list if no issues (the verdict already says "appears legitimate").
    """
    bullets: list[str] = []

    # Order themes by importance. "signature" IS included: a broken/invalid
    # signature is a real finding the user must see — only the low-severity
    # informational codes (TRUSTED*, UNVERIFIED) are filtered below. (An
    # earlier version silently hid ALL signature findings — audit bug.)
    theme_order = [
        "tampering", "dates", "identity", "origin",
        "security", "signature", "visual", "images", "fonts", "other",
    ]

    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    mentioned_codes: set[str] = set()
    # What a proof of authenticity outweighs is not scored: no bullet either.
    from src.scoring import MODIFICATION_PROOF_CODES, PROVENANCE_BREAK_CODES, outweighed_codes
    proof_codes = MODIFICATION_PROOF_CODES | PROVENANCE_BREAK_CODES
    outweighed = outweighed_codes([f for flags in grouped.values() for f in flags])

    for theme in theme_order:
        if theme not in grouped:
            continue

        flags = grouped[theme]

        sorted_flags = sorted(flags, key=lambda f: (
            severity_order.get(f.severity, 4), not _names_change(f)))

        shown = 0
        for flag in sorted_flags:
            # Two changed values are two flags of one code: both are shown.
            if not (flag.severity == "critical" and _names_change(flag)):
                # Max 2 bullets per theme, plus what holds the verdict. Proofs
                # of modification say the same thing: one of them is enough.
                needed = flag.code in holding and not (
                    flag.code in proof_codes and mentioned_codes & set(holding))
                if shown >= 2 and not needed:
                    continue
                if flag.code in mentioned_codes:
                    continue
            # Skip low-severity flags — not worth a bullet
            if _is_minor(flag, holding):
                continue
            # Skip GENUINE-direction flags — positive evidence is presented in
            # the positive-signals section, never as a finding bullet.
            from src.evidence import GENUINE_CODES
            if flag.code in GENUINE_CODES or flag.code in outweighed:
                continue

            sentence = _flag_to_sentence(flag, lang)
            if sentence and sentence not in bullets:
                bullets.append(sentence)
                mentioned_codes.add(flag.code)
                shown += 1

    return bullets




# =============================================================================
# PUBLIC API
# =============================================================================

def generate_rich_summary(result: AnalysisResult, lang: str = "en") -> AnalysisSummary:
    """
    Generate a rich, template-based summary of the analysis.

    This is the main entry point. It produces a verdict (short bold statement)
    and a list of bullet-point findings.

    Args:
        result: The complete analysis result from TrustyFileAnalyzer.
        lang: Language code ("en" or "fr"). Defaults to "en".

    Returns:
        AnalysisSummary with verdict and bullets.

    Example:
        >>> summary = generate_rich_summary(result, lang="fr")
        >>> print(summary.verdict)
        "Ce document semble authentique."
    """
    all_flags = collect_all_flags(result.modules)

    # Group flags by user-facing theme
    grouped = _group_flags_by_theme(all_flags)

    # Find the dominant theme for verdict selection
    dominant_theme = _get_dominant_theme(grouped)

    # Build verdict. Blind documents (coverage gate) get a scan-specific
    # UNVERIFIABLE verdict via explicit code check — see COVERAGE_VERDICT.
    # A doc that ALSO failed extraction (pipeline crash) is a read failure,
    # not a scan, so EXTRACTION_FAILED takes precedence over the scan wording.
    bullets = _build_bullets(grouped, result.modules, lang, result.holding_codes)

    coverage = next((f for f in all_flags if f.code == "COVERAGE_NO_TEXT_LAYER"), None)
    if is_password_protected(all_flags):
        verdict = PASSWORD_VERDICT_FR if lang == "fr" else PASSWORD_VERDICT
    elif (result.risk_level == "UNVERIFIABLE" and coverage
            and not any(f.code == "EXTRACTION_FAILED" for f in all_flags)):
        if (coverage.details or {}).get("scan", True):
            verdict = COVERAGE_VERDICT_FR if lang == "fr" else COVERAGE_VERDICT
        else:
            verdict = NO_TEXT_VERDICT_FR if lang == "fr" else NO_TEXT_VERDICT
    else:
        verdict = (_modification_verdict(result, lang)
                   or _build_verdict(result.risk_level, dominant_theme, lang))

    return AnalysisSummary(verdict=verdict, bullets=bullets)


def get_flag_sentence(flag: Flag, lang: str = "en") -> str:
    """
    Return a translated human-readable sentence for a single flag.

    Public wrapper around _flag_to_sentence(), intended for use by the UI.

    Args:
        flag: A Flag object from any analysis module.
        lang: Language code ("en" or "fr"). Defaults to "en".

    Returns:
        A translated sentence, or flag.message as fallback.
    """
    return _flag_to_sentence(flag, lang)


# How many findings the results page shows next to the verdict. Everything
# else stays one click away, in the "see all details" block.
MAX_TOP_REASONS = 4


def _merge_same_sentence(flags: list[Flag]) -> list[Flag]:
    """
    One flag per sentence: a value found at several places is one reason.

    Two findings are the same reason when they read the same in French or in
    English (the page is computed once for both). The first one is kept, with
    the regions of all of them, so every place stays framed on the preview.

    Args:
        flags: Flags sorted most severe first; the order is kept.

    Example:
        [hidden "1 200" (box A), revisions, hidden "1 200" (box B)]
        -> [hidden "1 200" (boxes A and B), revisions]
    """
    groups: list[list[Flag]] = []
    group_of: dict[tuple[str, str], list[Flag]] = {}  # (language, sentence) -> its group
    for flag in flags:
        keys = [(lang, get_flag_sentence(flag, lang)) for lang in ("fr", "en")]
        group = next((group_of[key] for key in keys if key in group_of), None)
        if group is None:
            group = []
            groups.append(group)
        group.append(flag)
        group_of.update((key, group) for key in keys)
    return [with_regions_of(group) for group in groups]


# On an UNVERIFIABLE result the headline already says "scan or photo": these
# findings would only repeat it.
SCAN_RESTATING_CODES = frozenset({
    "COVERAGE_NO_TEXT_LAYER", "IMAGES_IMAGE_ONLY_PDF", "IMAGES_MOSTLY_IMAGE_PDF",
})


def top_reasons(flags: list[Flag], limit: int = MAX_TOP_REASONS,
                band: str | None = None, holding: Collection[str] = ()) -> list[Flag]:
    """
    Pick the few findings worth showing next to the verdict.

    A reader cannot weigh eight findings at once, so the results page shows
    at most `limit` of them and folds the rest away. Returns the Flag objects
    rather than sentences, so the caller can still link each reason to its
    highlighted region on the preview.

    Two kinds of flag are never a "reason":
      - low severity: informational, not worth the reader's first look,
        unless the finding holds the verdict (`holding`);
      - genuine-direction codes (e.g. a valid 2D-Doc signature): they argue
        FOR the document, so listing them as a problem would mislead.

    Args:
        flags: Flags sorted most severe first (what collect_all_flags returns).
            The order is kept, so the result is the most severe findings.
        limit: Maximum number of reasons to return.
        band: The verdict, when it is known.
        holding: Codes that hold the verdict (AnalysisResult.holding_codes).

    Findings with the same sentence count as one (see _merge_same_sentence),
    before the limit, so that the other reasons get a place.

    Returns:
        Up to `limit` flags, most severe first. Empty when nothing qualifies.
        When the limit would leave out every finding that holds the verdict,
        the most severe of them takes the last place.

    Example:
        [critical OVERLAY, high VAT, high SIRET, high IBAN, medium REVISION, low IBAN]
        -> [critical OVERLAY, high VAT, high SIRET, high IBAN]
    """
    # Imported here, like the other users in this file, to avoid an import
    # cycle between summary and evidence at module load time.
    from src.evidence import GENUINE_CODES
    from src.scoring import outweighed_codes

    outweighed = outweighed_codes(flags)
    reasons: list[Flag] = []
    for flag in flags:
        if _is_minor(flag, holding):
            continue
        if flag.code in GENUINE_CODES or flag.code in outweighed:
            continue
        if band == "UNVERIFIABLE" and flag.code in SCAN_RESTATING_CODES:
            continue
        reasons.append(flag)

    reasons = _merge_same_sentence(reasons)
    shown = reasons[:limit]
    if any(flag.code in holding for flag in shown):
        return shown
    # None of them explains the verdict: the last place goes to the most severe
    # finding that does. One place only, so the worst findings stay on the page.
    first_holding = [flag for flag in reasons[limit:] if flag.code in holding][:1]
    return shown[:limit - len(first_holding)] + first_holding
