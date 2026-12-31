"""Proven-modification rule: a file that is provably not the issuer's original
lands in SUSPICIOUS, whatever the sum of the other hints says.

Plan: docs/superpowers/plans/2026-11-12-scoring-provenance-rules.md (step 1).
"""

import pytest

from src.evidence import CONTRADICTION_CEILING, PROVEN_MODIFICATION_CEILING, aggregate_evidence, flag_to_evidence
from src.models import Flag, ModuleResult
from src.modules.metadata.producers import check_producer
from src.scoring import create_analysis_result
from src.scoring.modification import proven_modification_codes


def _flag(code: str, severity: str = "high") -> Flag:
    return Flag(severity=severity, code=code, message=code)


def _result(flags: list[Flag], document_type: str = "invoice", **kw):
    return create_analysis_result(
        "hash", [ModuleResult(module="m", flags=flags, score=50, confidence=1.0)],
        document_type=document_type, **kw)


# --- the decision -------------------------------------------------------------

def test_revision_text_change_counts_for_any_genre():
    flags = [_flag("OVERLAY_REVISION_TEXT_CHANGED")]
    assert proven_modification_codes(flags, "scientific") == ["OVERLAY_REVISION_TEXT_CHANGED"]


def test_online_converter_counts_on_invoice_only():
    flags = [_flag("META_ONLINE_CONVERTER")]
    assert proven_modification_codes(flags, "invoice") == ["META_ONLINE_CONVERTER"]
    assert proven_modification_codes(flags, "scientific") == []


def test_short_date_gap_is_a_pipeline_not_a_proof():
    # medium = ModDate under 30 minutes after CreationDate (generate-then-view)
    assert proven_modification_codes([_flag("META_DOCUMENT_MODIFIED", "medium")], "invoice") == []
    assert proven_modification_codes([_flag("META_DOCUMENT_MODIFIED", "high")], "invoice") \
        == ["META_DOCUMENT_MODIFIED"]


def test_signature_excuses_the_date_gap_but_not_a_converter():
    signed = [_flag("STRUCT_SIGNATURE_UNVERIFIED", "low"), _flag("META_DOCUMENT_MODIFIED")]
    assert proven_modification_codes(signed, "invoice") == []
    signed.append(_flag("META_ONLINE_CONVERTER"))
    assert proven_modification_codes(signed, "invoice") == ["META_ONLINE_CONVERTER"]


def test_invalid_signature_is_no_excuse():
    flags = [_flag("STRUCT_SIGNATURE_INVALID"), _flag("META_DOCUMENT_MODIFIED")]
    assert proven_modification_codes(flags, "invoice") == ["META_DOCUMENT_MODIFIED"]


def test_scan_of_unknown_genre_still_counts():
    # A blind document has no text, so its genre is always "unknown".
    flags = [_flag("META_DOCUMENT_MODIFIED")]
    assert proven_modification_codes(flags, "unknown") == []
    assert proven_modification_codes(flags, "unknown", coverage_blind=True) \
        == ["META_DOCUMENT_MODIFIED"]


def test_low_severity_never_counts():
    flags = [_flag("STRUCT_HIDDEN_MODIFICATION", "low")]
    assert proven_modification_codes(flags, "invoice") == []


# --- the band -----------------------------------------------------------------

def test_single_converter_flag_is_suspicious_not_genuine():
    # Before the rule this exact ledger scored 92/GENUINE (investigation doc 1).
    r = _result([_flag("META_ONLINE_CONVERTER")])
    assert r.band == "SUSPICIOUS"
    assert r.trust_score == PROVEN_MODIFICATION_CEILING


def test_ceiling_never_raises_a_lower_score():
    ev = [flag_to_evidence(_flag("OVERLAY_REVISION_VALUE_CHANGED", "critical"), "m"),
          flag_to_evidence(_flag("OVERLAY_COVER_AND_RETYPE_CONFIRMED", "critical"), "m")]
    agg = aggregate_evidence(ev, proven_modification=True)
    assert agg.score <= 15


def test_modified_file_without_text_nor_picture_is_suspicious():
    # Letters turned into drawings, then saved: no scan explains the missing text
    r = _result([_flag("META_DOCUMENT_MODIFIED")], document_type="unknown",
                coverage_blind=True)
    assert r.band == "SUSPICIOUS"


def test_same_flag_on_a_cv_keeps_its_old_band():
    r = _result([_flag("META_DOCUMENT_MODIFIED")], document_type="unknown")
    assert r.band == "GENUINE"


# --- e-invoice exemption ------------------------------------------------------

def test_einvoice_xml_excuses_the_date_gap():
    # Factur-X toolkits attach the XML days after creating the PDF.
    flags = [_flag("META_DOCUMENT_MODIFIED"), _flag("STRUCT_XMP_EDITOR_MISMATCH")]
    assert proven_modification_codes(flags, "invoice", einvoice_xml=True) == []


def test_einvoice_excuse_void_when_xml_contradicts_the_page():
    flags = [_flag("META_DOCUMENT_MODIFIED"), _flag("ARITH_XML_VISIBLE_MISMATCH", "critical")]
    assert proven_modification_codes(flags, "invoice", einvoice_xml=True) \
        == ["META_DOCUMENT_MODIFIED"]


def test_einvoice_never_excuses_a_converter():
    flags = [_flag("META_ONLINE_CONVERTER")]
    assert proven_modification_codes(flags, "invoice", einvoice_xml=True) \
        == ["META_ONLINE_CONVERTER"]


def test_einvoice_flag_is_read_from_module_details():
    mods = [ModuleResult(module="metadata", flags=[_flag("META_DOCUMENT_MODIFIED")],
                         score=50, confidence=1.0),
            ModuleResult(module="arithmetic", flags=[], score=100, confidence=1.0,
                         details={"einvoice_xml": True})]
    r = create_analysis_result("hash", mods, document_type="invoice")
    assert r.band == "GENUINE"


# --- virtual printer: origin unverifiable -> never GENUINE, never forced lower --

def test_virtual_printer_invoice_is_review_not_genuine():
    result = _result([_flag("META_VIRTUAL_PRINTER", "low")], "invoice")
    assert result.band == "REVIEW"


def test_virtual_printer_on_a_cv_changes_nothing():
    alone = _result([], "unknown")
    printed = _result([_flag("META_VIRTUAL_PRINTER", "low")], "unknown")
    assert (printed.band, printed.trust_score) == (alone.band, alone.trust_score)


def test_virtual_printer_plus_date_gap_is_suspicious():
    # EDF case: Print To PDF, then modified 36 minutes later.
    flags = [_flag("META_VIRTUAL_PRINTER", "low"), _flag("META_DOCUMENT_MODIFIED")]
    assert _result(flags, "invoice").band == "SUSPICIOUS"


def test_virtual_printer_detection():
    from src.modules.metadata.producers import check_virtual_printer
    assert [f.code for f in check_virtual_printer("Microsoft: Print To PDF", None)] \
        == ["META_VIRTUAL_PRINTER"]
    assert [f.code for f in check_virtual_printer("PDFCreator 2.5.3", None)] \
        == ["META_VIRTUAL_PRINTER"]
    assert check_virtual_printer("Skia/PDF m120", "Chromium") == []


def test_garbled_metadata_date_on_invoice_is_suspicious():
    assert _result([_flag("META_MALFORMED_DATE")], "invoice").band == "SUSPICIOUS"


# --- editor trace on an unknown genre -> REVIEW (edited_unknown_codes) -------

def test_acrobat_edit_on_unknown_genre_is_review_not_genuine():
    # Restaurant invoice without the word "facture", re-saved in Acrobat:
    # scored GENUINE 81 while classified "unknown" (2026-11-12).
    flags = [_flag("STRUCT_XMP_EDITOR_MISMATCH"), _flag("META_DOCUMENT_MODIFIED", "medium"),
             _flag("FONTS_MIDLINE_CHANGE", "medium")]
    r = _result(flags, "unknown")
    assert r.band == "REVIEW"
    assert r.forced_codes == {"STRUCT_XMP_EDITOR_MISMATCH": "REVIEW"}


@pytest.mark.parametrize("producer, creator", [
    ("LibreOffice 24.2", "Draw"), ("cairo 1.18.4", "Inkscape 1.4 (https://inkscape.org)"), ("PDFgear 2.1", "")])
def test_a_program_that_changes_pdf_files_asks_for_a_check(producer, creator):
    flags = check_producer(producer, creator)
    assert [_result(flags, kind).band for kind in ("invoice", "unknown", "scientific")] == ["REVIEW", "REVIEW", "GENUINE"]
    signed = [*flags, _flag("TWOD_DOC_SIGNATURE_VALID", "low")]
    assert _result(signed, "unknown").band == "GENUINE"       # the issuer signed what the page shows


@pytest.mark.parametrize("reason, band", [("no_name", "REVIEW"), ("unknown_name", "GENUINE"), ("rewritten", "REVIEW")])
def test_a_file_written_again_by_a_library_asks_for_a_check(reason, band):
    flag = Flag("low", "PROVENANCE_WRITER_UNVERIFIED", "", {"reason": reason})
    assert _result([flag], "unknown").band == band
    assert _result([flag], "scientific").band == "GENUINE"
    assert _result([flag, _flag("TWOD_DOC_SIGNATURE_VALID", "low")], "unknown").band == "GENUINE"


# --- a file that was only saved again -> REVIEW (only_saved_again) -----------

SAVED_AGAIN = [_flag("META_DOCUMENT_MODIFIED"), _flag("STRUCT_XMP_EDITOR_MISMATCH")]


@pytest.mark.parametrize("engine, band", [("pdftk", "REVIEW"), ("Ghostscript", "REVIEW"), ("qpdf", "SUSPICIOUS")])
def test_a_pass_through_pdftk_or_ghostscript_is_one_more_save(engine, band):
    rewritten = Flag("low", "PROVENANCE_WRITER_UNVERIFIED", "", {"engine": engine, "reason": "rewritten"})
    assert _result([*SAVED_AGAIN, rewritten], "invoice").band == band
    assert _result([*SAVED_AGAIN, rewritten, _flag("FONTS_MIDLINE_CHANGE", "medium")], "invoice").band == "SUSPICIOUS"


@pytest.mark.parametrize("flags", [SAVED_AGAIN[:1], SAVED_AGAIN[1:], SAVED_AGAIN,
                                   [*SAVED_AGAIN, _flag("FONTS_SYSTEM_FONTS", "low"),
                                    _flag("CONTENT_MISSING_COMPANY_ID", "medium")]])
@pytest.mark.parametrize("document_type", ["invoice", "payslip", "bank_statement"])
def test_a_file_only_saved_again_is_to_check(flags, document_type):
    r = _result(flags, document_type)
    assert (r.band, r.modification_level) == ("REVIEW", None)
    assert set(r.forced_codes.values()) == {"REVIEW"}


IMAGE_ONLY = _flag("IMAGES_IMAGE_ONLY_PDF", "medium")
SCAN = [IMAGE_ONLY, Flag("low", "COVERAGE_NO_TEXT_LAYER", "", {"only_pictures": True})]


@pytest.mark.parametrize("flags", [SAVED_AGAIN[:1], SAVED_AGAIN[1:], SAVED_AGAIN])
def test_a_scan_only_saved_again_cannot_be_verified(flags):
    r = _result([*flags, *SCAN], "unknown", coverage_blind=True)
    assert (r.band, r.modification_level) == ("UNVERIFIABLE", None)


@pytest.mark.parametrize("other", [
    _flag("FORENSICS_ELA_MINOR_EDIT", "medium"), _flag("IMAGES_PASTE_NOISE_ANOMALY", "medium"),
    _flag("IMAGES_EXIF_EDITOR_SOFTWARE", "low"),
    _flag("META_ONLINE_CONVERTER"), _flag("META_VIRTUAL_PRINTER", "low"), _flag("MODULE_ERROR", "low")])
def test_a_scan_saved_again_beside_another_finding_stays_suspicious(other):
    assert _result([SAVED_AGAIN[0], *SCAN, other], "unknown", coverage_blind=True).band == "SUSPICIOUS", other.code


def test_a_page_that_is_not_only_a_picture_stays_suspicious():
    changed = Flag("low", "COVERAGE_NO_TEXT_LAYER", "", {"only_pictures": False})
    assert _result([SAVED_AGAIN[0], IMAGE_ONLY, changed], "unknown", coverage_blind=True).band == "SUSPICIOUS"
    assert _result([SAVED_AGAIN[0], IMAGE_ONLY], "invoice").band == "SUSPICIOUS"


@pytest.mark.parametrize("other", [
    _flag("FONTS_MIDLINE_CHANGE", "medium"), _flag("OVERLAY_COVER_AND_RETYPE"),
    _flag("LAYOUT_VALUE_APART", "medium"), _flag("STRUCT_ACROBAT_TEXT_EDIT"), _flag("META_ONLINE_CONVERTER"),
    _flag("META_VIRTUAL_PRINTER", "low"), _flag("MODULE_ERROR", "low"),
    Flag("high", "STRUCT_XMP_EDITOR_MISMATCH", "", {"detected_editor": "Sejda", "online_editor": True})])
def test_a_save_beside_another_finding_stays_suspicious(other):
    assert _result([SAVED_AGAIN[0], other]).band == "SUSPICIOUS", other.code


@pytest.mark.parametrize("producer", ["SodaPDF", "Soda PDF 14"])
def test_an_online_editor_named_in_info_stays_suspicious_beside_a_later_date(producer):
    flags = check_producer(producer, None)
    assert [f.code for f in flags] == ["META_ONLINE_CONVERTER"]
    assert _result([SAVED_AGAIN[0], *flags]).band == "SUSPICIOUS"


def test_online_converter_on_unknown_genre_is_review():
    assert _result([_flag("META_ONLINE_CONVERTER")], "unknown").band == "REVIEW"


def test_editor_trace_on_a_known_non_issued_genre_changes_nothing():
    # A scientific article reworked by its publisher in Acrobat stays as before
    alone = _result([], "scientific")
    edited = _result([_flag("STRUCT_XMP_EDITOR_MISMATCH")], "scientific")
    assert edited.forced_codes == {}
    assert edited.band == alone.band


def test_einvoice_xml_still_excuses_acrobat_on_unknown_genre():
    # ZUGFeRD toolkits re-save the PDF to attach the XML
    r = create_analysis_result(
        "hash", [ModuleResult(module="arithmetic", flags=[_flag("STRUCT_XMP_EDITOR_MISMATCH")],
                              score=50, confidence=1.0, details={"einvoice_xml": True})],
        document_type="unknown")
    assert r.forced_codes == {}



# --- Acrobat edit marker, and the verified 2D-Doc that excuses it (2026-11-13) ---

_BARCODE = Flag(severity="medium", code="TWOD_DOC_SIGNATURE_VALID", message="valid")


def test_acrobat_text_edit_on_invoice_is_suspicious():
    res = _result([_flag("STRUCT_ACROBAT_TEXT_EDIT")])
    assert res.band == "SUSPICIOUS"
    assert res.forced_codes == {"STRUCT_ACROBAT_TEXT_EDIT": "SUSPICIOUS"}


def test_acrobat_text_edit_on_unknown_genre_is_review():
    res = _result([_flag("STRUCT_ACROBAT_TEXT_EDIT")], document_type="unknown")
    assert res.band == "REVIEW"


def test_acrobat_text_edit_on_an_article_is_only_a_hint():
    res = _result([_flag("STRUCT_ACROBAT_TEXT_EDIT")], document_type="scientific")
    assert res.band == "GENUINE"
    assert res.forced_codes == {}


def test_verified_barcode_excuses_the_acrobat_marker():
    # The tax notice case: template labels retouched in Acrobat by the issuer.
    with_marker = _result([_flag("STRUCT_ACROBAT_TEXT_EDIT"), _BARCODE],
                          document_type="tax_document")
    barcode_only = _result([_BARCODE], document_type="tax_document")
    assert with_marker.band == "GENUINE"
    assert with_marker.forced_codes == {}
    # The excused flag does not weigh either: same score as without it.
    assert with_marker.trust_score == barcode_only.trust_score


def test_verified_barcode_excuses_every_origin_signal():
    flags = [_flag("META_ONLINE_CONVERTER"), _flag("META_DOCUMENT_MODIFIED"),
             _flag("META_VIRTUAL_PRINTER", "low"), _BARCODE]
    res = _result(flags, document_type="tax_document")
    assert res.band == "GENUINE"
    assert res.forced_codes == {}


def test_verified_barcode_does_not_excuse_a_proven_content_change():
    # The barcode does not cover every field: text that changed between two
    # revisions is still proof, whatever the barcode says.
    res = _result([_flag("OVERLAY_REVISION_TEXT_CHANGED"), _BARCODE],
                  document_type="tax_document")
    assert res.band == "SUSPICIOUS"


def test_excused_flag_is_still_shown_to_the_reader():
    res = _result([_flag("STRUCT_ACROBAT_TEXT_EDIT"), _BARCODE],
                  document_type="tax_document")
    shown = [f.code for m in res.modules for f in m.flags]
    assert "STRUCT_ACROBAT_TEXT_EDIT" in shown


# --- rewrite engines (2026-11-13): PyMuPDF / qpdf bytes ------------------------

def test_file_rewritten_on_invoice_is_suspicious():
    res = _result([_flag("PROVENANCE_FILE_REWRITTEN")])
    assert res.band == "SUSPICIOUS"
    assert res.forced_codes == {"PROVENANCE_FILE_REWRITTEN": "SUSPICIOUS"}


def test_file_rewritten_on_unknown_genre_is_review():
    assert _result([_flag("PROVENANCE_FILE_REWRITTEN")], document_type="unknown").band == "REVIEW"


def test_file_rewritten_on_an_article_is_only_a_hint():
    res = _result([_flag("PROVENANCE_FILE_REWRITTEN")], document_type="scientific")
    assert res.band == "GENUINE"
    assert res.forced_codes == {}


def test_writer_unverified_invoice_is_review_not_genuine():
    res = _result([_flag("PROVENANCE_WRITER_UNVERIFIED", "low")], "invoice")
    assert res.band == "REVIEW"
    assert res.forced_codes == {"PROVENANCE_WRITER_UNVERIFIED": "REVIEW"}


def test_writer_unverified_outside_issued_documents_changes_nothing():
    for genre in ("unknown", "scientific"):
        alone = _result([], genre)
        flagged = _result([_flag("PROVENANCE_WRITER_UNVERIFIED", "low")], genre)
        assert (flagged.band, flagged.trust_score) == (alone.band, alone.trust_score), genre


def test_verified_barcode_excuses_both_rewrite_codes():
    for code, severity in (("PROVENANCE_FILE_REWRITTEN", "high"),
                           ("PROVENANCE_WRITER_UNVERIFIED", "low")):
        res = _result([_flag(code, severity), _BARCODE], document_type="tax_document")
        assert res.band == "GENUINE", code
        assert res.forced_codes == {}, code


# --- marks other editors leave in the page (2026-11-13) -------------------------

def test_editor_marks_on_invoice_are_suspicious():
    for code in ("STRUCT_EDITOR_MARKER", "STRUCT_EMPTY_TEXT_OPERATOR"):
        res = _result([_flag(code)])
        assert res.band == "SUSPICIOUS", code
        assert res.forced_codes == {code: "SUSPICIOUS"}, code


def test_editor_marks_on_unknown_genre_are_review():
    for code in ("STRUCT_EDITOR_MARKER", "STRUCT_EMPTY_TEXT_OPERATOR"):
        assert _result([_flag(code)], document_type="unknown").band == "REVIEW", code


def test_editor_marks_on_an_article_are_only_a_hint():
    for code in ("STRUCT_EDITOR_MARKER", "STRUCT_EMPTY_TEXT_OPERATOR"):
        res = _result([_flag(code)], document_type="scientific")
        assert res.band == "GENUINE", code
        assert res.forced_codes == {}, code


def test_each_forced_code_is_recorded_with_its_band():
    flags = [_flag("META_ONLINE_CONVERTER"), _flag("META_VIRTUAL_PRINTER", "low")]
    assert _result(flags).forced_codes == {"META_ONLINE_CONVERTER": "SUSPICIOUS", "META_VIRTUAL_PRINTER": "REVIEW"}


# --- three levels of proof, three ceilings (2026-11-13) -------------------------

def test_each_level_of_proof_has_its_own_ceiling():
    from src.evidence import MODIFICATION_CEILINGS
    cases = [("META_ONLINE_CONVERTER", "not_original", "HIGH"),            # saved again
             ("STRUCT_ACROBAT_TEXT_EDIT", "page_edited", "HIGH"),          # written on
             ("OVERLAY_REVISION_TEXT_CHANGED", "content_changed", "CRITICAL")]  # shown
    scores = []
    for code, level, risk in cases:
        res = _result([_flag(code)])
        assert res.modification_level == level, code
        assert res.trust_score == MODIFICATION_CEILINGS[level], code
        assert (res.band, res.risk_level) == ("SUSPICIOUS", risk), code
        scores.append(res.trust_score)
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == 3


def test_the_strongest_proof_sets_the_level():
    from src.scoring.proofs import modification_level
    assert modification_level(["META_ONLINE_CONVERTER", "STRUCT_EDITOR_MARKER"]) == "page_edited"
    assert modification_level(
        ["META_ONLINE_CONVERTER", "STRUCT_EDITOR_MARKER", "FONTS_MIDWORD_CHANGE"]) == "content_changed"
    assert modification_level([]) is None


def test_every_proven_code_belongs_to_exactly_one_level():
    from src.scoring.proofs import MODIFICATION_PROOF_CODES, PAGE_EDIT_CODES, PROVENANCE_BREAK_CODES, modification_level
    assert PAGE_EDIT_CODES <= PROVENANCE_BREAK_CODES
    assert not (PAGE_EDIT_CODES & MODIFICATION_PROOF_CODES)
    for code in MODIFICATION_PROOF_CODES | PROVENANCE_BREAK_CODES:
        assert modification_level([code]) in ("content_changed", "page_edited", "not_original")


def test_a_ceiling_never_raises_a_score():
    # Enough other findings to sink the document: the level's ceiling is a
    # maximum, not a value.
    flags = [_flag("META_ONLINE_CONVERTER")] + [_flag(f"OTHER_{i}", "critical") for i in range(4)]
    assert _result(flags).trust_score < 20


def test_no_level_without_a_proof():
    assert _result([], "invoice").modification_level is None
    # An unknown genre is capped at REVIEW, not proven modified.
    assert _result([_flag("STRUCT_ACROBAT_TEXT_EDIT")], "unknown").modification_level is None
    # A verified 2D-Doc excuses the origin codes: nothing left to prove.
    assert _result([_flag("STRUCT_ACROBAT_TEXT_EDIT"), _BARCODE],
                   "tax_document").modification_level is None


def test_the_verdict_names_the_level_in_both_languages():
    from src.summary import (MODIFICATION_VERDICTS, MODIFICATION_VERDICTS_FR,
                             generate_rich_summary)
    for code, level in (("META_ONLINE_CONVERTER", "not_original"),
                        ("STRUCT_ACROBAT_TEXT_EDIT", "page_edited"),
                        ("OVERLAY_REVISION_TEXT_CHANGED", "content_changed")):
        res = _result([_flag(code)])
        assert generate_rich_summary(res, lang="en").verdict == MODIFICATION_VERDICTS[level]
        assert generate_rich_summary(res, lang="fr").verdict == MODIFICATION_VERDICTS_FR[level]


def test_weak_level_does_not_replace_a_critical_verdict():
    # "Another tool saved it again" would undersell a document that other
    # findings pulled down to CRITICAL.
    from src.summary import MODIFICATION_VERDICTS, generate_rich_summary
    flags = [_flag("META_ONLINE_CONVERTER")] + [_flag(f"OTHER_{i}", "critical") for i in range(4)]
    res = _result(flags)
    assert res.risk_level == "CRITICAL" and res.modification_level == "not_original"
    assert generate_rich_summary(res, lang="en").verdict not in MODIFICATION_VERDICTS.values()


def test_a_contradiction_scores_lower_than_a_doubt_on_the_origin():
    doubt = _result([_flag("META_VIRTUAL_PRINTER", "medium")])
    contradiction = _result([_flag("COHERENCE_BANK_DETAILS")])
    assert (doubt.band, contradiction.band) == ("REVIEW", "REVIEW")
    assert contradiction.trust_score == CONTRADICTION_CEILING < doubt.trust_score


def test_a_kind_honest_programs_leave_stays_with_the_doubts():
    assert _result([Flag("medium", "LAYOUT_VALUE_APART", "", {"kind": "letters"})]).trust_score == 79
    assert _result([Flag("medium", "LAYOUT_VALUE_APART", "", {"kind": "order"})]).trust_score == CONTRADICTION_CEILING
    # A harmless grade counts for nothing, a scan stays unreadable
    assert _result([_flag("COHERENCE_BANK_DETAILS", "low")]).band == "GENUINE"
    assert _result([_flag("COHERENCE_BANK_DETAILS")], coverage_blind=True).band == "UNVERIFIABLE"


def test_a_contradiction_weighs_as_much_as_one_critical_finding():
    assert _result([_flag("PAYSLIP_NET_MISMATCH", "critical")], "payslip").trust_score == CONTRADICTION_CEILING
