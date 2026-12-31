"""A value hidden under one thick line, as a pen tool draws it, instead of a filled box."""
import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay import analyze_overlay

WHITE, PALE_BLUE = (1, 1, 1), (.8, .9, 1)


def codes(tmp_path, *lines, typed="980,00"):
    """An invoice total of 120,00, the lines (start, end, thickness, colour, cap), then the typed value."""
    doc = fitz.open()
    page = doc.new_page()
    for row in range(8):
        page.insert_text((60, 60 + 20 * row), f"Line {row} of the invoice", fontsize=11)
    page.insert_text((300, 300), "120,00", fontsize=11)
    for start, end, width, colour, cap in lines:
        page.draw_line(start, end, color=colour, width=width, lineCap=cap)
    if typed:
        page.insert_text((300, 300), typed, fontsize=11)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return {flag.code for flag in analyze_overlay(extract_pdf_data(str(path))).flags}


@pytest.mark.parametrize("start, end, cap", [((297, 296), (338, 296), 0), ((304, 296), (331, 296), 1)])
def test_new_value_over_a_thick_white_line(tmp_path, start, end, cap):
    assert "OVERLAY_COVER_AND_RETYPE" in codes(tmp_path, (start, end, 15, WHITE, cap))


def test_value_hidden_and_nothing_typed(tmp_path):
    assert codes(tmp_path, ((297, 296), (338, 296), 15, WHITE, 0), typed="") == {"OVERLAY_OPAQUE_FILL_OVER_TEXT"}


@pytest.mark.parametrize("line", [
    ((40, 303), (500, 303), 1, WHITE, 0),               # a thin rule of a table
    ((40, 296), (560, 296), 15, WHITE, 0),              # a white band across the page
    ((297, 296), (338, 296), 15, PALE_BLUE, 0),         # a highlighted cell
    ((250, 296), (298, 296), 15, WHITE, 0),             # stops where the value begins
    ((345, 200), (345, 400), 15, WHITE, 0),             # the gutter between two columns
])
def test_lines_of_an_honest_page(tmp_path, line):
    assert codes(tmp_path, line, typed="") == set()
