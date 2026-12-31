"""
The theme of each finding, and the theme that weighs the most.
"""

from src import kind_sentences
from src.models import Flag

# Each flag code is mapped to a user-facing theme.
# Themes group related findings so the summary reads naturally.
FLAG_THEME_MAP: dict[str, str] = {
    # origin: online converters, AI tools, suspicious software
    "META_AI_GENERATED": "origin",
    "META_ONLINE_CONVERTER": "origin",
    "META_SUSPICIOUS_PRODUCER": "origin",
    "META_PDF_EDITOR": "origin",
    "META_REOPENED_IN_DRAW": "origin",
    "PROVENANCE_PDF_CONVERTED": "origin",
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
