"""Signal 2: a value drawn twice at the same spot is a redraw, not a conflict.

Real case: a legit PDFCreator invoice paints its totals row twice, once as
"4 615.09" alone and once as the whole row ending in "4 615.09". The two spans
differ as text, but every overlapping glyph is the same character.
"""
import fitz

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay import analyze_overlay

ROW = "3 845.91      4 615.09"


def _row_then(tmp_path, last):
    """The whole row, then space-padded `last` painted to end where the row ends."""
    path = tmp_path / "row.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((40, 100), ROW, fontname="helv", fontsize=12)
    padded = " " * 12 + last              # wide box, like the real span
    x = 40 + fitz.get_text_length(ROW, fontname="helv", fontsize=12) \
        - fitz.get_text_length(padded, fontname="helv", fontsize=12)
    page.insert_text((x, 100), padded, fontname="helv", fontsize=12)
    page.insert_text((40, 200), "Facture du 07/03/2024", fontname="helv", fontsize=11)
    doc.save(str(path))
    doc.close()
    return str(path)


def _codes(path):
    return {f.code for f in analyze_overlay(extract_pdf_data(path)).flags}


def test_same_value_redrawn_over_its_row_is_not_a_conflict(tmp_path):
    assert "OVERLAY_CONFLICTING_TEXT" not in _codes(_row_then(tmp_path, "4 615.09"))


def test_other_value_retyped_over_the_row_still_conflicts(tmp_path):
    assert "OVERLAY_CONFLICTING_TEXT" in _codes(_row_then(tmp_path, "4 815.09"))
