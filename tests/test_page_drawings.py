"""
What a second program draws on the lines of a page (src/modules/structure/page_drawings.py, issue #218).

The files are the ones of test_page_writers.py: an invoice, then a change made with PyMuPDF.
"""

import time

import fitz
import pytest

from src.modules.structure.page_writers import _pieces, check_page_writers
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR
from tests.test_page_writers import IBAN, LINES, _issued

# Drawn at (60, 450) and at (60, 180).
TOTAL, NUMBER = "Total TTC : 1 200,00 EUR", "Facture N° FA-2026-1042"
WHITE, BLACK = (1, 1, 1), (0, 0, 0)


def _picture(width, height, text="") -> fitz.Pixmap:
    with fitz.open() as doc:
        page = doc.new_page(width=width, height=height)
        page.draw_rect(page.rect, fill=(0.9, 0.9, 0.9))
        page.insert_text((1, height * 0.8), text or "logo", fontsize=height * 0.7)
        return page.get_pixmap(dpi=100)


def _drawn(tmp_path, *changes, issued=None):
    with fitz.open("pdf", issued or _issued()) as doc:
        for change in changes:
            change(doc[0])
        path = tmp_path / "drawn.pdf"
        doc.save(path, deflate=True)
    return str(path)


def _box(x0, y0, x1, y1, fill=WHITE, **options):
    return lambda page: page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=None, fill=fill, **options)


def _image(x0, y0, x1, y1, text=""):
    return lambda page: page.insert_image(
        fitz.Rect(x0, y0, x1, y1), pixmap=_picture(x1 - x0, y1 - y0, text), keep_proportion=False)


def _strokes(*lines, **options):
    return lambda page: [page.draw_line(start, end, **{"width": 0.8, **options}) for start, end in lines]


@pytest.mark.parametrize("change, line", [
    (_box(128, 442, 140, 452), TOTAL),
    (_strokes(((60, 446), (200, 446)), width=11, color=WHITE), TOTAL),
    (_strokes(((132, 443), (134, 446)), ((134, 446), (132, 450))), TOTAL),
    (_box(130, 442, 134, 450, fill=BLACK), TOTAL),
    (_image(128, 441, 190, 453, "9 200,00"), TOTAL),
    (_box(184, 172, 188, 180, fill=BLACK), NUMBER),
    (_image(205, 171, 260, 183, "/ 88"), NUMBER),
], ids=["white patch", "white eraser", "stroke on a digit", "shape on a digit", "picture on a value",
        "digit drawn after a number", "picture after a number"])
def test_drawing_on_a_line(tmp_path, change, line):
    [flag] = check_page_writers(_drawn(tmp_path, change))
    assert (flag.code, flag.severity) == ("STRUCT_PAGE_TWO_WRITERS", "critical")
    assert flag.details["text"] == line and flag.details["drawn"]
    [instance] = flag.details["instances"]
    assert instance["page"] == 0 and -14 < instance["bbox"][1] - (450 if line == TOTAL else 180) < 0


def test_patch_in_the_colour_of_the_row(tmp_path):
    """A patch that does not show, on a tinted row. The same one on white paper shows."""
    blue, patch = (0.6, 0.8, 1), (120, 442, 160, 452)
    with fitz.open("pdf", _issued()) as doc:
        page = doc[0]
        row = b"0.6 0.8 1 rg 50 386 495 20 re f 0 g "
        doc.update_stream(page.get_contents()[0], row + page.read_contents())
        issued = doc.tobytes(deflate=True)
    [flag] = check_page_writers(_drawn(tmp_path, _box(*patch, fill=blue), issued=issued))
    assert flag.details["text"] == TOTAL
    assert check_page_writers(_drawn(tmp_path, _box(*patch, fill=blue))) == []


def test_a_sign_typed_on_a_patch(tmp_path):
    """What is typed does not count as a text: the patch still does."""
    path = _drawn(tmp_path, _box(128, 442, 140, 452), lambda page: page.insert_text((130, 450), "x", fontsize=11))
    [flag] = check_page_writers(path)
    assert flag.details["drawn"] and flag.details["text"] == TOTAL


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_turned_page(tmp_path, rotate):
    [flag] = check_page_writers(_drawn(tmp_path, _box(128, 442, 140, 452), issued=_issued(rotate=rotate)))
    assert flag.details["text"] == TOTAL


def test_page_drawn_in_one_go(tmp_path):
    """A program can draw all its lines in one text object: each line still has its place."""
    text = b"BT /helv 11 Tf 60 750 Td (Atelier Novalis) Tj 0 -90 Td (Facture 1042) Tj 0 -90 Td (Total : 1 200,00) Tj " \
           b"0 -300 Td (Merci) Tj ET"
    with fitz.open("pdf", _issued()) as doc:
        doc.update_stream(doc[0].get_contents()[0], text)
        issued = doc.tobytes(deflate=True)
    [flag] = check_page_writers(_drawn(tmp_path, _box(100, 263, 115, 273), issued=issued))
    assert flag.details["text"] == "Total : 1 200,00"


def test_typed_text_comes_first(tmp_path):
    """A patch and a value typed over it: one flag, that quotes the value."""
    path = _drawn(tmp_path, _box(120, 442, 200, 452), lambda page: page.insert_text((122, 450), "9 200,00", fontsize=11))
    [flag] = check_page_writers(path)
    assert flag.details["text"] == "9 200,00" and not flag.details["drawn"]


@pytest.mark.parametrize("changes", [
    [_image(150, 430, 210, 470)],
    [_image(400, 300, 412, 312)],
    [_image(60, 20, 90, 32)],
    [_strokes(*(((62 + 9 * i, 465), (70 + 9 * i, 440)) for i in range(9)), *(((70 + 9 * i, 440), (71 + 9 * i, 465)) for i in range(9)))],
    [_strokes(((60, 453), (190, 453)))],
    [_strokes(((40, 446), (555, 446)))],
    [_box(120, 439, 190, 453, fill=BLACK)],
    [_box(60, 439, 190, 453, fill=(1, 0.95, 0.3), fill_opacity=0.4)],
    [_strokes(((40, 443), (44, 448)), ((44, 448), (52, 440)))],
    [_box(58 + i % 20 * 7, 430 + i // 20 * 4, 62 + i % 20 * 7, 433 + i // 20 * 4, fill=(0.4, 0.4, 0.4)) for i in range(160)],
    [_box(296, 440, 410, 454, fill=(0.9, 0.9, 0.9)), lambda page: page.insert_text((300, 450), "PAYE LE 12/12/2026", fontsize=10)],
    [_image(44, 440, 56, 452)],
    [_box(48, 444, 52, 448, fill=BLACK)],
    [lambda page: page.draw_rect(fitz.Rect(54, 437, 196, 456), width=0.8)],
    [_strokes(((54, 437), (196, 437)), ((196, 437), (196, 456)), ((196, 456), (54, 456)), ((54, 456), (54, 437)))],
    [_box(120, 439, 190, 453, fill=(0.6, 0.6, 0.6))],
    [_box(200, 439, 300, 453, fill=(0.9, 0.95, 1))],
    [lambda page: page.insert_text((46, 450), "4", fontsize=10, fontname="zadb")],
], ids=["logo over a text", "icon in a free space", "icon in the margin", "signature", "underline", "rule", "black box",
        "highlight", "tick", "logo in small shapes", "frame of a stamp", "icon before a line", "bullet", "frame", "table cell",
        "grey box", "empty field", "tick of a form"])
def test_silent_drawings(tmp_path, changes):
    assert check_page_writers(_drawn(tmp_path, *changes)) == []


def test_signature_on_its_line(tmp_path):
    issued = _issued(lines=[*LINES[:5], "Signature :"])
    assert check_page_writers(_drawn(tmp_path, _image(114, 527, 189, 543), issued=issued)) == []
    [flag] = check_page_writers(_drawn(tmp_path, _box(80, 532, 95, 542), issued=issued))        # it hides the word
    assert flag.details["text"] == "Signature :"


def test_many_shapes_do_not_block(tmp_path):
    boxes = b"".join(b"%d %d 3 3 re f " % (20 + n % 130 * 4, 60 + n // 130 * 5) for n in range(20_000))
    with fitz.open("pdf", _issued(pages=30)) as doc:
        doc[0].draw_rect(fitz.Rect(10, 10, 12, 12), fill=BLACK)
        shared = doc[0].get_contents()[-1]
        doc.update_stream(shared, boxes)
        for page in doc.pages(1):
            doc.xref_set_key(page.xref, "Contents", f"[{page.get_contents()[0]} 0 R {shared} 0 R]")
        path = tmp_path / "many.pdf"
        doc.save(path, deflate=True)
    with fitz.open(path) as doc:
        assert all(len(_pieces(doc, page)) == 2 for page in doc)
    start = time.perf_counter()
    check_page_writers(str(path))
    assert time.perf_counter() - start < 5


def test_dense_page_does_not_block(tmp_path):
    """Many shapes under many lines, and as many drawings as the check accepts."""
    under = b"".join(b"%d %d 2 2 re f " % (20 + n % 130 * 4, 60 + n // 130 * 7) for n in range(9_000))
    lines = b"".join(b"BT /helv 6 Tf 60 %d Td (Total : 1 200,00) Tj ET " % (60 + 7 * n) for n in range(100))
    with fitz.open("pdf", _issued()) as doc:
        doc.update_stream(doc[0].get_contents()[0], under + lines)
        issued = doc.tobytes(deflate=True)
    boxes = [_box(300 + n % 14 * 18, 100 + n // 14 * 40, 308 + n % 14 * 18, 106 + n // 14 * 40, fill=BLACK)
             for n in range(190)]
    path = _drawn(tmp_path, *boxes, _box(80, 300, 95, 306), issued=issued)
    start = time.perf_counter()
    assert check_page_writers(path)
    assert time.perf_counter() - start < 10


def test_sentences(tmp_path):
    [flag] = check_page_writers(_drawn(tmp_path, _box(128, 442, 140, 452)))
    english, french = (templates[flag.code](flag) for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR))
    assert "drawing" in english and "dessin" in french and TOTAL in english and TOTAL in french
    assert IBAN not in english
