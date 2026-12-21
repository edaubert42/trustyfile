"""Values replaced through the fonts themselves (issue #128)."""
import re
import struct
import time

import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.digit_shapes import PageImage, reads_as_another
from src.modules.font_swaps import (
    MAIN_FONT_MIN_OPERATIONS, MAX_AMOUNT_CODES, MAX_CMAP_BYTES, MAX_DRAWN_BYTES, _string_bytes,
    _text_operations, find_font_swaps, parse_to_unicode,
)
from src.modules.fonts import analyze_fonts
from src.scoring import create_analysis_result

COLLISION = "FONTS_TOUNICODE_DIGIT_COLLISION"
SUBSET = "FONTS_DUPLICATE_MICRO_SUBSET"
CROSSLINE = "FONTS_CROSSLINE_RARE_VALUE_FAMILY"


def _codes(path) -> list[str]:
    return [flag.code for flag in find_font_swaps(str(path))]


def _band(path) -> str:
    """Verdict of the document with the font module alone."""
    result = analyze_fonts(extract_pdf_data(str(path)))
    return create_analysis_result(str(path), [result]).risk_level


# =============================================================================
# A digit declared as another one
# =============================================================================

BODY = ["Facture 2026-1042 du 15/10/2026", "Conseil : 1 000,00 EUR", "Total TTC : 9 200,00 EUR"]


def _embedded_pdf(tmp_path, lines=BODY, rotate=0, fontname="F0", render_mode=0):
    """One embedded font whose codes are glyph numbers.

    Returns the path, the open document and the font's object number."""
    doc = fitz.open()
    page = doc.new_page()
    font = fitz.Font("helv")
    page.insert_font(fontname=fontname, fontbuffer=font.buffer)
    for i, line in enumerate(lines):
        page.insert_text((60, 100 + 30 * i), line, fontname=fontname, fontsize=11,
                         render_mode=render_mode)
    page.set_rotation(rotate)
    path = tmp_path / "doc.pdf"
    doc.save(path)
    doc = fitz.open(path)
    xref = doc[0].get_fonts()[0][0]
    return path, doc, xref, font


def _declare(doc, xref, entries: str) -> None:
    """Replace the font's /ToUnicode table."""
    cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
            "/CMapName /X def /CMapType 2 def "
            "1 begincodespacerange <0000> <FFFF> endcodespacerange "
            f"{entries} endcmap end end").encode()
    kind, value = doc.xref_get_key(xref, "ToUnicode")
    if kind != "xref":
        stream = doc.get_new_xref()
        doc.update_object(stream, "<<>>")
        doc.xref_set_key(xref, "ToUnicode", f"{stream} 0 R")
    else:
        stream = int(value.split()[0])
    doc.update_stream(stream, cmap)


def _table(font, swaps=()) -> dict[int, str]:
    """{glyph number: character}, with the characters of `swaps` declared wrong."""
    swaps = dict(swaps)
    return {font.has_glyph(ord(c)): swaps.get(c, c) for c in sorted(set("".join(BODY)))}


def _bfchar(table) -> str:
    rows = " ".join(f"<{glyph:04X}> <{ord(char):04X}>" for glyph, char in table.items())
    return f"{len(table)} beginbfchar {rows} endbfchar"


def _bfrange(table) -> str:
    """One range per character: sequential for some, the array form for others."""
    rows = " ".join(
        f"<{glyph:04X}> <{glyph:04X}> " + (f"<{ord(char):04X}>" if i % 2 else f"[<{ord(char):04X}>]")
        for i, (glyph, char) in enumerate(table.items()))
    return f"{len(table)} beginbfrange {rows} endbfrange"


@pytest.mark.parametrize("write", [_bfchar, _bfrange])
@pytest.mark.parametrize("rotate", [0, 180])
def test_nine_declared_as_one(tmp_path, write, rotate):
    """The page shows 9 200,00, software reads 1 200,00."""
    _, doc, xref, font = _embedded_pdf(tmp_path)
    if rotate:      # a scan-like page: content upside down, turned back by /Rotate
        page = doc[0]
        page.clean_contents()
        stream = doc.xref_stream(page.get_contents()[0])
        w, h = page.rect.width, page.rect.height
        doc.update_stream(page.get_contents()[0], b"q -1 0 0 -1 %f %f cm " % (w, h) + stream + b" Q")
        page.set_rotation(180)
    _declare(doc, xref, write(_table(font, {"9": "1"})))
    path = tmp_path / "swapped.pdf"
    doc.save(path)

    assert "1 200,00 EUR" in fitz.open(path)[0].get_text()
    flag, = find_font_swaps(str(path))
    assert (flag.code, flag.severity) == (COLLISION, "critical")
    assert flag.details["hits"][0]["read"] == "1"
    assert flag.details["hits"][0]["shown"] == "9"
    assert len(flag.details["instances"]) == 1      # the only 9 of the page
    assert _band(path) != "LOW"


def test_true_table_is_silent(tmp_path):
    _, doc, xref, font = _embedded_pdf(tmp_path)
    _declare(doc, xref, _bfchar(_table(font)))
    doc.save(tmp_path / "honest.pdf")
    assert _codes(tmp_path / "honest.pdf") == []


def test_unused_code_is_silent(tmp_path):
    """The table declares two glyphs as "1", the page only draws one of them."""
    _, doc, xref, font = _embedded_pdf(tmp_path, [line.replace("9", "2") for line in BODY])
    _declare(doc, xref, _bfchar(_table(font, {"9": "1"})))
    doc.save(tmp_path / "unused.pdf")
    assert _codes(tmp_path / "unused.pdf") == []


def test_hidden_ocr_text_is_silent(tmp_path):
    """A scan's text layer draws nothing: its declared digits cannot contradict."""
    _, doc, xref, font = _embedded_pdf(tmp_path, render_mode=3)
    _declare(doc, xref, _bfchar(_table(font, {"9": "1"})))
    doc.save(tmp_path / "ocr.pdf")
    assert _codes(tmp_path / "ocr.pdf") == []


def test_glyphless_font_is_silent(tmp_path):
    """Tesseract's empty font, drawn visibly by some tools."""
    _, doc, xref, font = _embedded_pdf(tmp_path)
    _declare(doc, xref, _bfchar(_table(font, {"9": "1"})))
    descendant = int(doc.xref_get_key(xref, "DescendantFonts")[1].strip("[]").split()[0])
    descriptor = int(doc.xref_get_key(descendant, "FontDescriptor")[1].split()[0])
    for obj, key in ((xref, "BaseFont"), (descendant, "BaseFont"), (descriptor, "FontName")):
        doc.xref_set_key(obj, key, "/GlyphLessFont")
    doc.save(tmp_path / "glyphless.pdf")
    assert _codes(tmp_path / "glyphless.pdf") == []


def test_two_copies_of_one_font_are_silent(tmp_path):
    """Two fonts drawing the same digit under other numbers: no other digit shown."""
    doc = fitz.open()
    page = doc.new_page()
    for i, name in enumerate(("helv", "tiro", "cour")):
        page.insert_text((60, 100 + 30 * i), "0123456789", fontname=name)
    doc.save(tmp_path / "three.pdf")
    assert _codes(tmp_path / "three.pdf") == []


def _font_whose_one_draws_a_nine() -> bytes:
    """A TrueType font: the drawing of "1" now only says "see the drawing of 9"."""
    font = fitz.Font("cjk")
    one, nine, data = font.has_glyph(ord("1")), font.has_glyph(ord("9")), bytearray(font.buffer)
    records = [data[12 + 16 * i:28 + 16 * i] for i in range(struct.unpack(">H", data[4:6])[0])]
    tables = {bytes(r[:4]): struct.unpack(">I", r[8:12])[0] for r in records}
    start, = struct.unpack_from(">I", data, tables[b"loca"] + 4 * one)
    struct.pack_into(">hhhhhHHbb", data, tables[b"glyf"] + start, -1, 0, 0, 1000, 1500, 2, nine, 0, 0)
    return bytes(data)


@pytest.mark.parametrize("quarter", [90, 180, 270])
def test_false_digit_on_a_page_turned_afterwards(tmp_path, quarter):
    """/Rotate alone, the content unchanged: the page is displayed sideways."""
    _, doc, xref, font = _embedded_pdf(tmp_path, rotate=quarter)
    _declare(doc, xref, _bfchar(_table(font, {"9": "1"})))
    doc.save(tmp_path / "sideways.pdf")
    flag, = find_font_swaps(str(tmp_path / "sideways.pdf"))
    assert [(hit["read"], hit["shown"]) for hit in flag.details["hits"]] == [("1", "9")]


def _as_a_form(doc):
    """The honest line and the forged one, each drawn by a form, last one first."""
    out = fitz.open()
    page = out.new_page()
    for y in (400, 0):                              # the page draws its forms in this order
        page.show_pdf_page(fitz.Rect(0, y, 595, y + 842), doc, 0)
    page.insert_text((60, 700), "Merci", fontsize=11)
    return out


def _with_a_field(doc):
    widget = fitz.Widget()
    widget.field_name, widget.field_type = "ref", fitz.PDF_WIDGET_TYPE_TEXT
    widget.rect, widget.field_value = fitz.Rect(60, 300, 200, 320), "1042"
    doc[0].add_widget(widget)
    return doc


@pytest.mark.parametrize("forged", [True, False])
@pytest.mark.parametrize("wrap", [lambda doc: doc, _as_a_form, _with_a_field], ids=["page", "forms", "field"])
def test_same_drawing_number_in_two_copies_of_a_font(tmp_path, wrap, forged):
    honest = fitz.Font("cjk").buffer
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="F0", fontbuffer=honest)
    page.insert_font(fontname="F1", fontbuffer=_font_whose_one_draws_a_nine() if forged else honest)
    page.insert_text((60, 100), "Facture 2026-1042", fontname="F0")
    page.insert_text((60, 130), "Total : 1 200,00 EUR", fontname="F1")
    wrap(doc).save(tmp_path / "copies.pdf")
    trace = [s for s in fitz.open(tmp_path / "copies.pdf")[0].get_texttrace() if "Droid" in s["font"]]
    assert len({(s["font"], c[1]) for s in trace for c in s["chars"] if c[0] == ord("1")}) == 1
    hits = [hit for flag in find_font_swaps(str(tmp_path / "copies.pdf")) for hit in flag.details["hits"]]
    assert [(hit["read"], hit["shown"]) for hit in hits] == ([("1", "9")] if forged else [])


def _with_forms(forms: dict[int, tuple[str, bytes]], first: str) -> tuple:
    """A page that draws /N. forms: number -> (its own form list, its content)."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "x")
    xrefs = {number: doc.get_new_xref() for number in forms}
    for number, (listed, content) in forms.items():
        listed = re.sub(r"@(\d+)", lambda m: f"{xrefs[int(m[1])]} 0 R", listed)
        doc.update_object(xrefs[number], f"<</Type/XObject/Subtype/Form/BBox[0 0 9 9]/Resources<<{listed}>>>>")
        doc.update_stream(xrefs[number], content)
    resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
    doc.xref_set_key(resources, "XObject", f"<</N {xrefs[0]} 0 R>>")
    contents = page.get_contents()[0]
    doc.update_stream(contents, doc.xref_stream(contents) + first.encode())
    return doc, page


@pytest.mark.parametrize("draw", [" /N Do", " /#4e Do"])
def test_form_whose_name_is_unusual_is_read(draw):
    doc, page = _with_forms({0: ("", b"BT /helv 9 Tf (9 200,00) Tj ET")}, draw)
    assert [operation.text for operation in _text_operations(doc, page)] == [b"x", b"9 200,00"]


@pytest.mark.parametrize("name", ["N", "Other"])
def test_nested_form_that_pymupdf_does_not_list_is_read(name):
    """get_xobjects stops at a form it already met. /N is also a name of the page."""
    amount = b"BT /helv 9 Tf (9 200,00) Tj ET"
    doc, page = _with_forms({0: ("/XObject<</Met @0/Mid @1>>", b"/Mid Do"),
                             1: (f"/XObject<</{name} @2>>", f"/{name} Do".encode()), 2: ("", amount)}, " /N Do")
    assert name not in [listed for _x, listed, owner, _b in page.get_xobjects() if owner]
    assert [operation.text for operation in _text_operations(doc, page)] == [b"x", b"9 200,00"]


def test_text_of_a_form_drawn_again_and_again_is_bounded():
    text = b"BT /helv 9 Tf (" + b"1" * 100_000 + b") Tj ET"
    doc, page = _with_forms({0: ("/XObject<</N @0>>", (text + b" /N Do ") * 3)}, " /N Do" * 50)
    assert sum(len(operation.text) for operation in _text_operations(doc, page)) < MAX_DRAWN_BYTES + 200_000


def test_forms_that_multiply_are_bounded():
    """Ten forms, each drawing the next one ten times: 10^10 texts."""
    forms = {n: (f"/XObject<</N @{n + 1}>>", b"/N Do " * 10) for n in range(9)}
    doc, page = _with_forms({**forms, 9: ("", b"q Q")}, " /N Do")
    start = time.monotonic()
    assert len(_text_operations(doc, page)) == 1
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("name", ["helv", "hebo", "tiro", "tibo", "cour", "cjk"])
def test_reads_the_digit_that_is_drawn(name):
    doc = fitz.open()
    page = doc.new_page()
    font = fitz.Font(name)
    writer = fitz.TextWriter(page.rect)
    for i, digit in enumerate("0123456789"):
        writer.append((50 + 40 * i, 100), digit, font=font, fontsize=11)
    writer.write_text(page, color=(1, 1, 1) if name == "hebo" else (0, 0, 0))
    if name == "hebo":      # white on a dark band, like many total cells
        page.draw_rect((40, 80, 480, 110), fill=(0, 0, 0.4), overlay=False)
    image = PageImage(page)
    for i, digit in enumerate("0123456789"):
        drawing = image.digit((48 + 40 * i, 88, 62 + 40 * i, 103))
        assert reads_as_another(drawing, digit) is None
        if digit not in "17":       # the two closest drawings
            assert reads_as_another(drawing, "1") == digit


@pytest.mark.parametrize("cover", [(1, 1, 1), (0.8, 0.9, 0.7)])
def test_false_digit_first_covered_then_visible(tmp_path, cover):
    """A 9 declared as "1", whose first seven places are covered."""
    path, doc, xref, font = _embedded_pdf(tmp_path, ["9"] * 8 + ["1"])
    _declare(doc, xref, _bfchar({font.has_glyph(57): "1", font.has_glyph(49): "1"}))
    page = doc[0]
    page.draw_polyline([(55, 85), (64, 85), (60, 185), (64, 285), (55, 285)], color=cover, fill=cover)
    page.draw_rect((60, 85, 80, 285), color=cover, fill=cover)
    doc.save(tmp_path / "covered.pdf")
    flag, = find_font_swaps(str(tmp_path / "covered.pdf"))
    assert flag.details["hits"][0]["shown"] == "9"


def test_false_nine_next_to_a_one_drawn_as_a_bar(tmp_path):
    """Some fonts draw 1 as a plain bar, which looks like no digit: here "|"."""
    path, doc, xref, font = _embedded_pdf(tmp_path, ["9", "|"])
    _declare(doc, xref, _bfchar({font.has_glyph(57): "1", font.has_glyph(ord("|")): "1"}))
    doc.save(tmp_path / "bar.pdf")
    flag, = find_font_swaps(str(tmp_path / "bar.pdf"))
    assert [hit["shown"] for hit in flag.details["hits"]] == ["9"]


def test_digits_that_cannot_be_looked_at():
    page = fitz.open().new_page()
    page.draw_rect((400, 700, 410, 715), fill=(0, 0, 0))
    image = PageImage(page)
    assert image.digit((-30, -30, -20, -15)) is None        # above the page
    assert image.digit((100, 100, 110, 115)) is None        # nothing there


def test_logo_is_not_a_digit():
    """Some logos are letters of a private font: a banner declared as "1"."""
    page = fitz.open().new_page()
    page.draw_polyline([(50, 50), (64, 50), (64, 60), (50, 60), (53, 55), (50, 50)],
                       color=None, fill=(0.4, 0.7, 0.1))
    drawing = PageImage(page).digit((48, 48, 66, 62))
    assert drawing is not None and reads_as_another(drawing, "1") is None


@pytest.mark.parametrize("digit", "0123456789")
def test_digit_that_sticks_out_of_its_box(digit):
    """A font can lie about its height: the lower half of an 8 looks like a 0."""
    page = fitz.open().new_page()
    page.insert_text((50, 100), digit, fontsize=20)
    drawing = PageImage(page).digit((49, 93, 62, 110))      # the top of the digit is above
    assert drawing is not None and reads_as_another(drawing, digit) is None


def test_pale_grey_digit_is_read():
    page = fitz.open().new_page()
    page.insert_text((50, 100), "9", fontsize=20, color=(0.8, 0.8, 0.8))
    assert reads_as_another(PageImage(page).digit((45, 80, 70, 106)), "1") == "9"


def test_work_on_one_page_is_bounded():
    page = fitz.open().new_page()
    page.insert_text((50, 100), "7", fontsize=20)
    image, big = PageImage(page), (0, 0, 200, 200)
    assert image.digit(page.rect) is None
    assert 5 < sum(image.digit(big) is not None for _ in range(200)) < 100
    assert image.digit((45, 80, 70, 106)) is None           # nothing more is read


def test_one_render_however_many_false_digits(tmp_path, monkeypatch):
    """The work on a crafted page does not grow with the number of drawings."""
    _, doc, xref, font = _embedded_pdf(tmp_path, ["0123456789"])
    _declare(doc, xref, f"1 beginbfrange <{font.has_glyph(48):04X}> <{font.has_glyph(57):04X}> "
                        f"[{'<0031> ' * 10}] endbfrange")
    doc.save(tmp_path / "ones.pdf")
    renders = []
    real = fitz.Page.get_pixmap
    monkeypatch.setattr(fitz.Page, "get_pixmap",
                        lambda self, *a, **k: renders.append(self.parent.name) or real(self, *a, **k))
    flag, = find_font_swaps(str(tmp_path / "ones.pdf"))
    assert {hit["shown"] for hit in flag.details["hits"]} <= set("023456789")
    assert len(flag.details["instances"]) == 9      # past the fourth drawing too
    assert len([name for name in renders if name]) == 1


# =============================================================================
# A second copy of the font, for one amount
# =============================================================================

def _two_copies_pdf(tmp_path, patch="9 450,00 EUR", main_lines=8, other_font=None,
                    same_program=False):
    """`main_lines` lines in a subset font, then `patch` in a second subset of it."""
    font = fitz.Font("helv")

    def one(lines, y):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_font(fontname="F0", fontbuffer=font.buffer)
        for i, line in enumerate(lines):
            page.insert_text((60, y + 20 * i), line, fontname="F0", fontsize=11)
        if not same_program:
            doc.subset_fonts(fallback=False)
        return fitz.open("pdf", doc.tobytes(garbage=3))

    doc = one([f"Ligne {i} de la facture : 120,00 EUR" for i in range(main_lines)], 100)
    doc[0].show_pdf_page(doc[0].rect, one([patch], 400), 0)
    path = tmp_path / "copies.pdf"
    doc.save(path)
    return path


def test_amount_in_a_second_copy_of_the_font(tmp_path):
    path = _two_copies_pdf(tmp_path)
    fonts = fitz.open(path)[0].get_fonts(full=True)
    assert len(fonts) == 2, fonts
    flag, = [f for f in find_font_swaps(str(path)) if f.code == SUBSET]
    assert flag.severity == "critical"
    assert flag.details["hits"][0]["text"] == "9 450,00 EUR"
    assert flag.details["instances"][0]["page"] == 0
    assert _band(path) != "LOW"


def test_earlier_small_copies_do_not_hide_the_amount(tmp_path):
    """60 more copies of the font, two letters each, drawn before the amount."""
    doc = fitz.open(_two_copies_pdf(tmp_path))
    page = doc[0]
    main = page.get_fonts()[0][0]
    owner, path = page.xref, ""         # where the page's list of fonts is written
    for key in ("Resources", "Font"):
        kind, value = doc.xref_get_key(owner, path + key)
        owner, path = (int(value.split()[0]), "") if kind == "xref" else (owner, f"{path}{key}/")
    drawn = b""
    for i in range(60):
        copy = doc.get_new_xref()
        doc.update_object(copy, doc.xref_object(main))
        doc.xref_set_key(copy, "ToUnicode", "null")
        _declare(doc, copy, "1 beginbfrange <0000> <FFFF> <0000> endbfrange")
        doc.xref_set_key(owner, f"{path}D{i}", f"{copy} 0 R")
        drawn += b"BT /D%d 9 Tf 1 0 0 1 60 %d Tm <00410042> Tj ET " % (i, 20 + 5 * i)
    first = page.get_contents()[0]
    doc.update_stream(first, drawn + doc.xref_stream(first))
    path = tmp_path / "decoys.pdf"
    doc.save(path)

    assert len(fitz.open(path)[0].get_fonts()) == 62
    flag, = [f for f in find_font_swaps(str(path)) if f.code == SUBSET]
    assert [hit["text"] for hit in flag.details["hits"]] == ["9 450,00 EUR"]


@pytest.mark.parametrize("change", [
    {"patch": "Merci de votre confiance"},                      # not an amount
    {"main_lines": MAIN_FONT_MIN_OPERATIONS - 1},               # no main font
    {"same_program": True},                                     # one font file, listed twice
], ids=["words", "no main font", "same font file"])
def test_honest_second_copy_is_silent(tmp_path, change):
    assert SUBSET not in _codes(_two_copies_pdf(tmp_path, **change))


# =============================================================================
# A value in another font than its label
# =============================================================================

def _form_pdf(tmp_path, value_font="tiro", value="7 500,00 EUR", gap=20, dy=0.0, size=10,
              repeat=1, label="Montant certifie :"):
    """A page in Helvetica whose last label is followed by a value apart."""
    doc = fitz.open()
    page = doc.new_page()
    for i in range(6):
        page.insert_text((60, 100 + 20 * i), f"Reference {i} : {i}00,00 EUR", fontsize=10)
    x = 60 + fitz.get_text_length(label, fontsize=10) + gap
    for i in range(repeat):
        y = 300 + 40 * i
        page.insert_text((60, y), label, fontsize=10)
        page.insert_text((x, y + dy), value, fontname=value_font, fontsize=size)
    path = tmp_path / "form.pdf"
    doc.save(path)
    return path


@pytest.mark.parametrize("value", ["7 500,00 EUR", "15/10/2026", "4512"])
def test_value_retyped_after_its_label(tmp_path, value):
    path = _form_pdf(tmp_path, value=value)
    flag, = [f for f in find_font_swaps(str(path)) if f.code == CROSSLINE]
    assert flag.severity == "critical"
    assert flag.details["hits"][0]["text"] == value
    assert _band(path) != "LOW"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_value_retyped_on_a_turned_page(tmp_path, rotation):
    """Drawn sideways, shown upright by /Rotate, as scanners and printers do."""
    source, doc = fitz.open(_form_pdf(tmp_path)), fitz.open()
    width, height = source[0].rect.br
    page = doc.new_page(width=height if rotation % 180 else width, height=width if rotation % 180 else height)
    page.show_pdf_page(page.rect, source, 0, rotate=rotation)
    page.set_rotation(rotation)
    doc.save(tmp_path / "turned.pdf")
    assert _codes(tmp_path / "turned.pdf") == [CROSSLINE]


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_turning_the_page_does_not_hide_a_retyped_value(tmp_path, rotation):
    doc = fitz.open(_form_pdf(tmp_path))
    doc[0].set_rotation(rotation)
    doc.save(tmp_path / "sideways.pdf")
    assert _codes(tmp_path / "sideways.pdf") == [CROSSLINE]


@pytest.mark.parametrize("change", [
    {"value_font": "helv"},                 # same font
    {"value_font": "hebo"},                 # same family, bold
    {"value_font": "cour", "repeat": 3},    # a form filled in with its own font
    {"gap": 200},                           # another column
    {"dy": 6},                              # another line
    {"size": 14},                           # a display size, not a retype
    {"value": "voir annexe"},               # not a value
    {"label": "Montant certifie"},          # not a label
], ids=["same font", "bold", "filled form", "far column", "other line", "big", "words", "no colon"])
def test_two_column_forms_are_silent(tmp_path, change):
    assert CROSSLINE not in _codes(_form_pdf(tmp_path, **change))


def test_values_close_to_their_label_are_counted(tmp_path):
    """MuPDF puts a space of its own before such a value: one font for all values."""
    path = _form_pdf(tmp_path, repeat=6, gap=3)
    doc = fitz.open(path)
    doc[0].insert_text((60, 700), "Net :", fontsize=10)
    doc[0].insert_text((110, 700), "7 500,00 EUR", fontname="tiro", fontsize=10)
    doc.save(tmp_path / "close.pdf")
    assert _codes(tmp_path / "close.pdf") == []


def test_hidden_text_of_a_scan_is_silent(tmp_path):
    """A searchable scan: the OCR text has fonts of its own, nobody sees them."""
    doc = fitz.open()
    page = doc.new_page()
    for i in range(6):
        page.insert_text((60, 100 + 20 * i), f"Reference {i} :", render_mode=3)
    page.insert_text((135, 100), "7 500,00", fontname="tiro", render_mode=3)
    doc.save(tmp_path / "scan.pdf")
    assert _codes(tmp_path / "scan.pdf") == []


def test_filled_form_field_is_silent(tmp_path):
    """One field typed in the form's own font, next to its printed label."""
    path = _form_pdf(tmp_path, repeat=0)
    doc = fitz.open(path)
    page = doc[0]
    page.insert_text((60, 300), "Montant certifie :", fontsize=10)
    field = fitz.Widget()
    field.field_type, field.field_name = fitz.PDF_WIDGET_TYPE_TEXT, "montant"
    field.rect, field.field_value = fitz.Rect(150, 290, 260, 304), "7 500,00"
    field.text_font, field.text_fontsize = "TiRo", 10
    page.add_widget(field)
    doc.save(tmp_path / "filled.pdf")
    spans = [span for block in fitz.open(tmp_path / "filled.pdf")[0].get_text("dict")["blocks"]
             for line in block["lines"] for span in line["spans"]]
    assert ("7 500,00", "Times-Roman") in {(s["text"], s["font"]) for s in spans}
    assert _codes(tmp_path / "filled.pdf") == []


# =============================================================================
# Reading helpers
# =============================================================================

def test_string_bytes():
    assert _string_bytes(rb"(a\)\051\\)") == b"a))\\"
    assert _string_bytes(b"(a\\\nb)") == b"ab"
    assert _string_bytes(b"<00 41 4>") == b"\x00\x41\x40"


def test_parse_to_unicode_skips_ligatures_and_bounds_ranges():
    table = parse_to_unicode(b"beginbfchar <01> <00660069> <02> <0031> endbfchar "
                             b"beginbfrange <0000> <FFFFFFFF> <0041> endbfrange",
                             {2, 3, 0xFFFF})
    assert table[2] == "C"          # the last declaration wins, as in readers
    assert table == {2: "C", 3: "D"}        # FFFF would be past the last character
    assert parse_to_unicode(b"beginbfchar <01> <00660069> endbfchar", {1}) == {}


def test_parse_to_unicode_reads_past_large_ranges():
    """Ranges that cover every code do not hide the declarations after them."""
    cmap = (b"beginbfrange " + b"<0000> <FFFF> <0041> " * 50 + b"endbfrange "
            b"beginbfrange <0003> <0004> [<0031> <0032>] endbfrange")
    assert parse_to_unicode(cmap, {3, 4}) == {3: "1", 4: "2"}


@pytest.mark.parametrize("cmap", [
    b"beginbfrange " + b"<0000> <FFFF> <0041> " * 90_000 + b"endbfrange",
    b"beginbfchar " * 160_000,                                     # never closed
    b"beginbfrange " + b"<01> <02> [" * 180_000 + b"endbfrange",   # arrays never closed
    b"beginbfrange <" + b"F" * 900_000 + b"> <" + b"F" * 900_000 + b"> <41> endbfrange",
], ids=["huge ranges", "open sections", "open arrays", "giant numbers"])
def test_parse_to_unicode_work_is_bounded(cmap):
    """A crafted table of at most MAX_CMAP_BYTES cannot hang the analysis."""
    assert len(cmap) <= MAX_CMAP_BYTES
    start = time.process_time()
    parse_to_unicode(cmap, range(MAX_AMOUNT_CODES))
    assert time.process_time() - start < 5


def test_font_is_restored_by_the_q_operator(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "x", fontname="helv")
    page.insert_text((60, 90), "y", fontname="tiro")
    doc.update_stream(page.get_contents()[0],
                      b"BT /helv 9 Tf (a) Tj q /tiro 9 Tf (b) Tj Q (c) Tj 3 Tr (hidden) Tj ET")
    page.set_contents(page.get_contents()[0])
    names = {xref: name for xref, _e, _t, _b, name, *_ in page.get_fonts()}
    assert [(names[o.font], o.text) for o in _text_operations(doc, page)] == [
        ("helv", b"a"), ("tiro", b"b"), ("helv", b"c")]


def test_unreadable_file_is_silent(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf")
    assert find_font_swaps(str(path)) == []
