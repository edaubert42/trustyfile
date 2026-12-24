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


def test_amount_glued_to_its_label_is_written(tmp_path):
    assert _flags(_invoice(tmp_path, "TOTAL TTC:1200,00", draw=_draw_number())) == []


@pytest.mark.parametrize("text, below, flagged", [
    ("1 200,00 EUR", 14, False),        # the shapes on the label's row are a logo
    ("1 200,00 EUR", 60, True),         # further down, it is something else
    ("Dont TVA 20 %", 14, True),        # another line, the total is still missing
    ("Acompte 30 %", 14, True),
    ("1 200,00 EUR TTC *", 14, False),
    ("1 200 EUR", 14, False),
    ("EUR1200,00", 14, False),
    ("200,00 EUR de TVA", 14, False),   # accepted: any amount there counts as the total
    ("21.12.2026", 14, True),
    ("20,00 % de TVA", 14, True),
])
def test_amount_written_under_its_label(tmp_path, text, below, flagged):
    def draw(page):
        page.insert_text((352, 400 + below), text, fontsize=10)
        _draw_number()(page)
    assert bool(_flags(_invoice(tmp_path, draw=draw))) is flagged


@pytest.mark.parametrize("text", ["1'200.00 CHF", "1’200.00 CHF"])
def test_swiss_amount_written_under_its_label(tmp_path, text):
    def draw(page):
        page.insert_font(fontname="F0", fontbuffer=fitz.Font("helv").buffer)    # the default one has no ’
        page.insert_text((352, 414), text, fontname="F0", fontsize=10)
        _draw_number()(page)
    assert _flags(_invoice(tmp_path, draw=draw)) == []


def test_wide_amount_under_its_label_with_a_second_line(tmp_path):
    def draw(page):
        page.insert_text((352, 414), "123 456 789,00 euros", fontsize=11)
        page.insert_text((352, 424), "Dont TVA 20 %", fontsize=8)
        _draw_number()(page)
    assert _flags(_invoice(tmp_path, draw=draw)) == []


def test_text_of_another_column_does_not_hide_the_amount(tmp_path):
    def draw(page):
        page.insert_text((60, 408), "Conditions de paiement", fontsize=9)
        page.insert_text((352, 415), "1 200,00 EUR", fontsize=10)
        _draw_number()(page)
    assert _flags(_invoice(tmp_path, draw=draw)) == []


def test_hidden_text_layer_of_a_drawn_page_is_silent(tmp_path):
    """Every word is a shape, the text layer is there for search only."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((350, 400), "TOTAL TTC :", fontsize=10, render_mode=3)
    page.insert_text((460, 400), "1 200,00", fontsize=10, render_mode=3)
    _draw_number()(page)
    path = tmp_path / "drawn.pdf"
    doc.save(path)
    assert _flags(str(path)) == []


def test_shapes_next_to_another_label_are_silent(tmp_path):
    assert _flags(_invoice(tmp_path, "Total", draw=_draw_number())) == []


def _comb_boxes(stroke=None, fill=None, radius=None):
    """Four empty boxes, one per digit, to fill in by hand."""
    def draw(page):
        shape = page.new_shape()
        for i in range(4):
            shape.draw_rect(fitz.Rect(460 + 8 * i, 392, 466 + 8 * i, 400), radius=radius)
        shape.finish(color=stroke, fill=fill)
        shape.commit()
    return draw


def _comb_frames(page):
    """Rounded boxes whose border is itself a filled shape: outside, then hole."""
    shape = page.new_shape()
    for i in range(4):
        for inset in (0, 0.5):
            shape.draw_rect(fitz.Rect(460 + 8 * i + inset, 392 + inset,
                                      466 + 8 * i - inset, 400 - inset), radius=0.2)
    shape.finish(color=None, fill=(0, 0, 0), even_odd=True)
    shape.commit()


@pytest.mark.parametrize("draw", [
    _comb_boxes(stroke=(0, 0, 0)),
    _comb_boxes(stroke=(0, 0, 0), radius=0.2),
    _comb_boxes(stroke=(0, 0, 0), fill=(1, 1, 1)),
    _comb_boxes(fill=(1, 1, 1)),
    _comb_boxes(fill=(1, 0.95, 0.4)),       # yellow
    _comb_boxes(fill=(0.4, 0.8, 1)),        # light blue
    _comb_boxes(fill=(0.9, 0.9, 0.9)),
    _comb_boxes(fill=(0.9, 0.9, 0.9), radius=0.2),
    _comb_boxes(stroke=(0, 0, 0), fill=(1, 1, 1), radius=0.2),
    _comb_boxes(fill=(0.9, 0.9, 0.9), radius=0.5),
    _comb_frames,
], ids=["stroked", "stroked rounded", "white with border", "white", "yellow", "light blue", "grey",
        "grey rounded", "white rounded with border", "grey pill", "rounded frame"])
def test_blank_comb_boxes_are_silent(tmp_path, draw):
    assert _flags(_invoice(tmp_path, draw=draw)) == []


def _same_digit(corners):
    """The same digit four times; `corners` are fractions of its width and height."""
    def draw(page):
        shape = page.new_shape()
        for i in range(4):
            points = [fitz.Point(460 + 6 * i + 4 * x, 392.5 + 7.5 * y) for x, y in corners]
            shape.draw_polyline(points + points[:1])
        shape.finish(fill=(0, 0, 0), color=None)
        shape.commit()
    return draw


@pytest.mark.parametrize("draw", [
    _draw_number("0000"),
    _same_digit([(0.5, 0), (1, 0), (1, 1), (0.6, 1), (0.6, 0.3), (0, 0.3), (0, 0.2)]),
    _same_digit([(0, 0), (1, 0), (1, 0.15), (0.5, 1), (0.25, 1), (0.7, 0.15), (0, 0.15)]),
], ids=["zeros", "ones", "sevens"])
def test_same_sized_digits_are_not_blank_boxes(tmp_path, draw):
    """A drawn "0,00" or "777" is a row of equal shapes too, but not of boxes."""
    assert len(_flags(_invoice(tmp_path, draw=draw))) == 1


def test_black_blocks_are_not_blank_boxes(tmp_path):
    """Nobody can write in them: they stand for the digits."""
    def draw(page):
        shape = page.new_shape()
        for i in range(8):
            shape.draw_rect(fitz.Rect(460 + 7.5 * i, 391, 465 + 7.5 * i, 401))
        shape.finish(fill=(0, 0, 0), color=None)
        shape.commit()
    assert len(_flags(_invoice(tmp_path, draw=draw))) == 1


@pytest.mark.parametrize("rotation", [90, 180, 270])
@pytest.mark.parametrize("written", [False, True], ids=["drawn", "written"])
def test_rotated_page_that_reads_upright(tmp_path, rotation, written):
    """The content is turned inside the page and /Rotate turns it back."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.set_rotation(rotation)
    back = page.derotation_matrix  # displayed point -> page content point
    page.insert_text(fitz.Point(150, 400) * back, "TOTAL TTC :", fontsize=10, rotate=rotation)
    if written:
        page.insert_text(fitz.Point(260, 400) * back, "1 200,00", fontsize=10, rotate=rotation)
    else:
        shape = page.new_shape()
        for i in range(4):  # two widths, so not a row of identical boxes
            x = 260 + 6 * i
            shape.draw_quad(fitz.Rect(x, 392.5, x + 1.2 + i % 2, 400).quad * back)
        shape.finish(fill=(0, 0, 0), color=None)
        shape.commit()
    path = tmp_path / "rotated.pdf"
    doc.save(path)

    flags = _flags(str(path))
    if written:
        assert flags == []
        return
    assert len(flags) == 1
    with fitz.open(path) as saved:  # the box is in unrotated page coordinates
        shown = fitz.Rect(flags[0].details["bbox"]) * saved[0].rotation_matrix
    assert 255 < shown.x0 < 265 and 275 < shown.x1 < 285 and 390 < shown.y0 < shown.y1 < 402
