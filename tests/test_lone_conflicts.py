"""Four high-certainty findings land in REVIEW when alone (issue #123)."""

from datetime import datetime

import pytest

from src.evidence import HARD_NEGATIVE_CODES
from src.models import ModuleResult
from src.modules.content import (check_date_logic, check_legal_mentions,
                                 extract_dates_from_text, identify_date_type)
from src.modules.fonts.font_choice import check_font_diversity
from src.modules.invisible import analyze_invisible
from src.scoring import create_analysis_result
from tests.test_fonts import make_font
from tests.test_invisible import _PdfData, _pdf

MISMATCH_LINE = "SIRET: 55208131766522 - TVA intracommunautaire : FR44732829320\n"


def _score(module, flags, document_type="invoice"):
    return create_analysis_result(
        "h", [ModuleResult(module=module, flags=flags, score=50, confidence=1.0)],
        document_type=document_type)


def _assert_lone_review(module, flags, code):
    assert [f.code for f in flags] == [code]
    assert code not in HARD_NEGATIVE_CODES
    result = _score(module, flags)
    assert (result.trust_score, result.band) == (73, "REVIEW")


def _fonts(count):
    return [make_font(f"Font{i}") for i in range(count)]


def _invisible_conflict(tmp_path, producer=None):
    kwargs = {"producer": producer} if producer else {}
    path = _pdf(tmp_path, "conflict.pdf",
                painted=[(72, 140, "Total:", 12), (120, 140, "1 025,00", 12)],
                invisible=[(120, 140, "2 025,00", 12)], **kwargs)
    return analyze_invisible(_PdfData(path)).flags


def test_lone_invisible_conflict_is_review(tmp_path):
    _assert_lone_review("invisible", _invisible_conflict(tmp_path),
                        "INVISIBLE_TEXT_VALUE_CONFLICT")


def test_invisible_conflict_from_ocr_tool_stays_medium(tmp_path):
    flags = _invisible_conflict(tmp_path, producer="ocrmypdf 16.0")
    assert [f.severity for f in flags] == ["medium"]


def test_lone_siren_vat_mismatch_is_review_even_on_every_page():
    flags = check_legal_mentions(MISMATCH_LINE * 3)
    _assert_lone_review("content", flags, "CONTENT_SIREN_VAT_MISMATCH")


def test_unaccented_due_date_before_billing_date_is_review():
    text = "Date de facturation : 15/03/2024\nDate d'echeance : 15/01/2024\n"
    flags = check_date_logic(extract_dates_from_text(text))
    _assert_lone_review("content", flags, "CONTENT_ANACHRONISM_DUE")


def test_several_early_due_dates_are_one_finding():
    text = ("Date de facturation : 15/03/2024\nEchéance : 15/01/2024\n"
            "Echéance : 15/02/2024\n")
    flags = check_date_logic(extract_dates_from_text(text))
    _assert_lone_review("content", flags, "CONTENT_ANACHRONISM_DUE")


def test_lone_excessive_fonts_is_review():
    _assert_lone_review("fonts", check_font_diversity(_fonts(11)),
                        "FONTS_EXCESSIVE_DIVERSITY")


def test_scientific_document_with_many_fonts_stays_genuine():
    result = _score("fonts", check_font_diversity(_fonts(14)), "scientific")
    assert result.band == "GENUINE"


@pytest.mark.parametrize("context, expected", [
    ("Date d'echeance", "due"),
    ("DATE D'ÉCHÉANCE", "due"),
    ("Date de facturation", "invoice"),
    # the date's own line wins over the line above, even with a shorter keyword
    ("Date de facturation : 01/03/2024\nEchéance : 15/03/2024", "due"),
    # a line naming nothing falls back to the label above
    ("Date d'échéance\n15/03/2024", "due"),
    # "dû", "produit" and "en ligne le" are not "du" / "né le"
    ("Date de facture\nMontant dû : 15/03/2024", "invoice"),
    ("Date de facture\nProduit 15/03/2024", "invoice"),
    ("Date de facture\nPayé en ligne le 15/03/2024", "invoice"),
    # a generic "du" / ", le" does not override the label above
    ("Date de facture\nFacture n° 12 du 15/03/2024", "invoice"),
    ("Date d'échéance\n(à régler), le 15/03/2024", "due"),
    # ... unless that label already has its own date, or there is none
    ("Date de facture : 01/03/2024\nPrestation du 15/02/2024", "service"),
    ("Prestation réalisée\ndu 15/02/2024", "service"),
])
def test_identify_date_type_accents_and_line_order(context, expected):
    assert identify_date_type(context) == expected


def test_unaccented_due_after_billing_date_is_clean():
    dates = extract_dates_from_text(
        "Date de facturation : 15/01/2024\nDate d'echeance : 15/02/2024\n")
    assert [d.date for d in dates] == [datetime(2024, 1, 15), datetime(2024, 2, 15)]
    assert check_date_logic(dates) == []
