"""A value covered or hidden in a text object that holds several lines.

MuPDF returns such an object as ONE span: the modules must still compare lines.
"""
import fitz

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.invisible import analyze_invisible
from src.modules.overlay import analyze_overlay
from src.modules.shared.span_conflict import span_text, split_lines

BLOCK = ["Client : Dupont", "IBAN : FR76 3000 6000 0112 3456 7890 189",
         "Total : 1 200,00", "Merci de votre confiance"]
STYLE = {"fontname": "helv", "fontsize": 11, "lineheight": 1.2}
STEP = 11 * 1.2
SECOND_LINE, THIRD_LINE = 100 + STEP, 100 + 2 * STEP


def _save(doc, tmp_path) -> str:
    path = str(tmp_path / "block.pdf")
    doc.save(path)
    doc.close()
    return path


def _page_with_block(render_mode=0):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), BLOCK, **STYLE, render_mode=render_mode)
    return doc, page


def _codes(result) -> set:
    return {flag.code for flag in result.flags}


def test_block_is_one_span_cut_into_its_lines():
    doc, page = _page_with_block()
    spans = page.get_texttrace()
    assert len(spans) == 1                      # the situation this file is about
    lines = split_lines(spans)
    assert [span_text(line).strip() for line in lines] == BLOCK
    assert all(line["bbox"][3] - line["bbox"][1] < 20 for line in lines)
    assert {line["seqno"] for line in lines} == {spans[0]["seqno"]}


def test_line_of_a_block_covered_and_retyped(tmp_path):
    doc, page = _page_with_block()
    page.draw_rect(fitz.Rect(71, SECOND_LINE - 10, 310, SECOND_LINE + 3),
                   color=None, fill=(1, 1, 1))
    page.insert_text((72, SECOND_LINE), "IBAN : FR03 3000 4028 3700 0105 4321 944",
                     **STYLE)
    assert "OVERLAY_COVER_AND_RETYPE" in _codes(analyze_overlay(extract_pdf_data(_save(doc, tmp_path))))


def test_same_on_a_landscape_page(tmp_path):
    """/Rotate 90 with the text turned back upright: the lines follow x, not y."""
    doc = fitz.open()
    page = doc.new_page()
    page.set_rotation(90)
    page.insert_text((100, 700), BLOCK, **STYLE, rotate=90)
    assert len(page.get_texttrace()) == 1
    page.draw_rect(fitz.Rect(SECOND_LINE - 10, 460, SECOND_LINE + 3, 701), color=None, fill=(1, 1, 1))
    page.insert_text((SECOND_LINE, 700), "IBAN : FR03 3000 4028 3700 0105 4321 944",
                     **STYLE, rotate=90)
    assert "OVERLAY_OPAQUE_FILL_OVER_TEXT" in _codes(analyze_overlay(extract_pdf_data(_save(doc, tmp_path))))


def test_line_of_a_block_retyped_without_a_box(tmp_path):
    doc, page = _page_with_block()
    page.insert_text((72, THIRD_LINE), "Total : 9 200,00", **STYLE)
    assert "OVERLAY_CONFLICTING_TEXT" in _codes(analyze_overlay(extract_pdf_data(_save(doc, tmp_path))))


def test_hidden_block_repeating_the_lines_shown(tmp_path):
    """Same text shown line by line and hidden as one block: nothing contradicts."""
    doc, page = _page_with_block(render_mode=3)
    for number, line in enumerate(BLOCK):
        page.insert_text((72, 100 + STEP * number), line, **STYLE)
    page.insert_text((72, 300), ["Conditions de paiement : trente jours fin de mois."] * 6, **STYLE)
    assert _codes(analyze_invisible(extract_pdf_data(_save(doc, tmp_path)))) == set()


def test_hidden_value_in_a_blank_line_of_the_page(tmp_path):
    """The hidden block starts on a printed line; its third line, the total, is on a blank one."""
    doc, page = _page_with_block(render_mode=3)
    page.insert_text((72, 100), BLOCK[0], **STYLE)
    page.insert_text((72, 300), ["Conditions de paiement : trente jours fin de mois."] * 6, **STYLE)
    assert "INVISIBLE_TEXT_INJECTION" in _codes(analyze_invisible(extract_pdf_data(_save(doc, tmp_path))))


def test_honest_block_and_box_beside_it(tmp_path):
    doc, page = _page_with_block()
    page.draw_rect(fitz.Rect(320, SECOND_LINE - 10, 420, SECOND_LINE + 3), color=None, fill=(1, 1, 1))
    page.insert_text((322, SECOND_LINE), "2 pages", **STYLE)
    data = extract_pdf_data(_save(doc, tmp_path))
    assert _codes(analyze_overlay(data)) == set()
    assert _codes(analyze_invisible(data)) == set()


def test_letters_of_one_line_stay_together():
    """A wide gap or slanted text does not cut a line."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "TOTAL TTC :            1 200,00", **STYLE)
    page.insert_text((300, 400), "PAYE", fontname="helv", fontsize=30,
                     morph=(fitz.Point(300, 400), fitz.Matrix(30)))
    spans = page.get_texttrace()
    assert split_lines(spans) == spans
