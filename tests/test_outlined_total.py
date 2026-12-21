"""OVERLAY_VECTOR_OUTLINED_TOTAL: a grand total drawn as shapes, not written (issue #127)."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.overlay import analyze_overlay
from src.extractors.pdf_extractor import extract_pdf_data

CODE = "OVERLAY_VECTOR_OUTLINED_TOTAL"


def _outline(shape, char: str, x: float, y: float, h: float = 7.5) -> None:
    """Draw one digit as Bézier outlines: `0`-like ring, or a narrow `1`."""
    if char == "1":
        shape.draw_rect(fitz.Rect(x + 1.5, y - h, x + 2.7, y))
        return
    for inset in (0, 1.2):  # outside then hole: two outlines, one digit
        shape.draw_oval(fitz.Rect(x + inset, y - h + inset, x + 5 - inset, y - inset))


def _invoice(tmp_path, label="TOTAL TTC :", value=None, draw=None, size=10):
    """A text invoice whose total row carries `value` (text) and/or `draw`(page)."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    lines = ["FACTURE FA-2026-014", "Novalis Conseil SARL", "12 rue des Lilas 75011 Paris",
             "Prestation de conseil   1 000,00 EUR", "Total HT : 1 000,00 EUR",
             "TVA 20 % : 200,00 EUR"]
    for i, line in enumerate(lines):
        page.insert_text((50, 80 + 20 * i), line, fontsize=size)
    page.insert_text((350, 400), label, fontsize=size)
    if value:
        page.insert_text((460, 400), value, fontsize=size)
    if draw:
        draw(page)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return str(path)


def _flags(path):
    return [f for f in analyze_overlay(extract_pdf_data(path)).flags if f.code == CODE]


def _draw_number(text="1200", one_path=True, x=460, step=6.0):
    def draw(page):
        shape = page.new_shape()
        for i, char in enumerate(text):
            _outline(shape, char, x + i * step, 400)
            if not one_path:
                shape.finish(fill=(0, 0, 0), color=None)
        if one_path:
            shape.finish(fill=(0, 0, 0), color=None)
        shape.commit()
    return draw


@pytest.mark.parametrize("one_path", [True, False], ids=["one compound path", "one path per digit"])
@pytest.mark.parametrize("label", ["TOTAL TTC :", "Net à payer", "Amount due", "Gesamtbetrag"])
def test_drawn_total_is_flagged(tmp_path, label, one_path):
    flags = _flags(_invoice(tmp_path, label, draw=_draw_number(one_path=one_path)))
    assert [f.severity for f in flags] == ["critical"]
    x0, y0, x1, y1 = flags[0].details["bbox"]
    assert flags[0].details["page"] == 0
    assert 455 < x0 < 465 and 478 < x1 < 488 and 390 < y0 < y1 < 402  # the drawn digits only


def test_drawn_total_leaves_genuine(tmp_path):
    path = _invoice(tmp_path, draw=_draw_number())
    assert TrustyFileAnalyzer(enable_external=False).analyze(path).band == "REVIEW"


def _borders(page):
    """A total row with its cell borders, one per column, and a currency icon."""
    shape = page.new_shape()
    for x in (345, 455, 470, 485, 550):
        shape.draw_rect(fitz.Rect(x, 388, x + 0.5, 404))
    shape.draw_rect(fitz.Rect(345, 388, 550, 404))
    shape.finish(color=(0, 0, 0), width=0.5)
    shape.draw_circle(fitz.Point(540, 396), 4)
    shape.finish(fill=(0, 0, 0))
    shape.commit()


def _dotted_leader(page):
    """The dots of a blank to fill in by hand."""
    shape = page.new_shape()
    for i in range(20):
        shape.draw_circle(fitz.Point(440 + 4 * i, 399), 0.6)
    shape.finish(fill=(0, 0, 0))
    shape.commit()


@pytest.mark.parametrize("value, draw", [
    ("1 200,00 EUR", None),
    ("1 200,00 EUR", _borders),
    ("1 200,00 EUR", _draw_number(x=525)),   # a drawn logo next to a written total
    (None, None),                            # blank total
    (None, _borders),                        # blank total in a table
    (None, _dotted_leader),
    (None, _draw_number("10")),              # two shapes are not an amount
], ids=["text", "text in borders", "text and shapes", "blank", "blank in borders",
        "dotted blank", "two shapes"])
def test_honest_total_row_is_silent(tmp_path, value, draw):
    assert _flags(_invoice(tmp_path, value=value, draw=draw)) == []


def test_shapes_next_to_another_label_are_silent(tmp_path):
    assert _flags(_invoice(tmp_path, "Total", draw=_draw_number())) == []
