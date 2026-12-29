"""Signal 2: writing on the blanks of a form is not a value over another value.

The words and numbers printed on the same line still count: a value followed by
a long row of dots or underscores stays a value.
"""
import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay import analyze_overlay


def _written_over(tmp_path, under, over):
    """`over` is written on `under`, from the same point; tells if a conflict is reported."""
    path = tmp_path / "form.pdf"
    doc = fitz.open()
    page = doc.new_page(width=700)
    page.insert_text((40, 300), under, fontsize=11)
    page.insert_text((40, 300), over, fontsize=11)
    doc.save(path)
    doc.close()
    flags = analyze_overlay(extract_pdf_data(str(path))).flags
    return "OVERLAY_CONFLICTING_TEXT" in {f.code for f in flags}


@pytest.mark.parametrize("under, over", [
    ("Fait à ______________________, le ____/____/20____",
     "           Villeneuve-sur-Orb                14    03    2026"),
    ("____/____/20____", "14 / 03 / 2026"),
    ("____ / ____ / ______", "14 / 03 / 2026"),
    ("__/__/20__", "14/03/2026"),
    ("le __ / __ / 20__", "   14   03   2026"),
    ("../../20..", "14/03/2026"),
])
def test_a_filled_blank_is_not_a_conflict(tmp_path, under, over):
    assert not _written_over(tmp_path, under, over)


@pytest.mark.parametrize("under, over", [
    ("Locataire : Paul Martin " + "." * 40, "Locataire : Jean Durand " + "." * 40),
    ("Locataire : Paul Martin " + "_" * 30, "Locataire : Jean Durand " + "_" * 30),
    ("Montant : 20 EUR " + "_" * 30, "Montant : 80 EUR " + "_" * 30),
    ("Total ........ 1 287,40 EUR", "Total ........ 9 287,40 EUR"),
    ("le ____/____/2025", "le ____/____/2026"),
])
def test_a_value_beside_blanks_is_still_a_value(tmp_path, under, over):
    assert _written_over(tmp_path, under, over)
