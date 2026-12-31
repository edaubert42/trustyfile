"""A value hidden under one thick line, as a pen tool draws it, instead of a filled box."""
import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay import analyze_overlay

WHITE, PALE_BLUE = (1, 1, 1), (.8, .9, 1)


def codes(tmp_path, *lines, typed="980,00"):
    """An invoice total of 120,00 (33 points wide), the lines (points, thickness, style), then the typed value."""
    doc = fitz.open()
    page = doc.new_page()
    for row in range(8):
        page.insert_text((60, 60 + 20 * row), f"Line {row} of the invoice", fontsize=11)
    page.insert_text((300, 300), "120,00", fontsize=11)
    for points, width, style in lines:
        shape = page.new_shape()
        for start, end in zip(points[::2], points[1::2]):
            shape.draw_line(start, end)
        shape.finish(width=width, closePath=False, **{"color": WHITE, "lineCap": 0, **style})
        shape.commit()
    if typed:
        page.insert_text((300, 300), typed, fontsize=11)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return {flag.code for flag in analyze_overlay(extract_pdf_data(str(path))).flags}


@pytest.mark.parametrize("points, style", [
    ([(297, 296), (338, 296)], {}),
    ([(308, 296), (326, 296)], {"lineCap": 1}),                         # the round ends hide the rest
    ([(297, 296), (318, 299), (318, 299), (338, 295)], {}),             # a hand that shakes
])
def test_new_value_over_a_thick_white_line(tmp_path, points, style):
    assert "OVERLAY_COVER_AND_RETYPE" in codes(tmp_path, (points, 15, style))


def test_value_hidden_and_nothing_typed(tmp_path):
    line = ([(297, 296), (338, 296)], 15, {})
    assert codes(tmp_path, line, typed="") == {"OVERLAY_OPAQUE_FILL_OVER_TEXT"}


@pytest.mark.parametrize("points, width, style", [
    ([(40, 303), (500, 303)], 1, {}),                                   # a thin rule of a table
    ([(40, 296), (560, 296)], 15, {}),                                  # a white band across the page
    ([(297, 296), (338, 296)], 15, {"color": PALE_BLUE}),               # a highlighted cell
    ([(297, 296), (338, 296)], 15, {"stroke_opacity": .3}),             # a pale veil
    ([(297, 296), (338, 296)], 15, {"dashes": "[1 8] 0"}),              # dashes
    ([(308, 296), (326, 296)], 15, {}),                                 # flat ends: the value sticks out
    ([(270, 296), (290, 296), (345, 296), (365, 296)], 15, {}),         # one on each side of the value
    ([(345, 200), (345, 400)], 15, {}),                                 # the gutter between two columns
    ([(295, 286), (340, 305)], 6, {}),                                  # a slanted line
])
def test_lines_of_an_honest_page(tmp_path, points, width, style):
    assert codes(tmp_path, (points, width, style), typed="") == set()
