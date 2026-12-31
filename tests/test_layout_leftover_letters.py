"""Layout, kind "letters": characters left in a font by a text that is gone, on small files made here."""

import time
from types import SimpleNamespace

import fitz
import pytest

from src.models import Flag, ModuleResult
from src.modules.fonts.font_swaps import MAX_DECLARED, declared_characters
from src.modules.layout import analyze_layout, leftover_letters
from src.modules.layout.leftover_letters import check_leftover_letters
from src.scoring import create_analysis_result
from src.summary import get_flag_sentence

WORD = "Microsoft® Word 2019"
FONT = fitz.Font("tiro")
LINES = ["Karim Exemple", "8 avenue Mistral", "64000 Pau", "Banc en hêtre 317,40"]


def _table(letters: str) -> bytes:
    """The /ToUnicode table of a font that holds these letters."""
    lines = "".join(f"<{FONT.has_glyph(ord(c)):04x}> <{ord(c):04x}>\n" for c in sorted(set(letters)))
    return f"{len(set(letters))} beginbfchar\n{lines}endbfchar".encode()


def _file(lines=LINES, held="", producer=WORD, change=None, **options) -> fitz.Document:
    """A page in a font of the file, which holds the letters of LINES and of `held`, whatever the page says."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="held", fontbuffer=FONT.buffer)
    for i, line in enumerate(lines):
        page.insert_text((60, 80 + 20 * i), line, fontname="held", **options)
    doc.set_metadata({"producer": producer})
    font = page.get_fonts()[0][0]
    doc.update_stream(int(doc.xref_get_key(font, "ToUnicode")[1].split()[0]), _table("".join(LINES) + held))
    if change:
        change(doc)
    return fitz.open("pdf", doc.tobytes())


def _found(*args, **options) -> str | None:
    flag = check_leftover_letters(_file(*args, **options))
    return flag and flag.details["found"]


@pytest.mark.parametrize("line, new, left", [
    (0, "Marie Exemple", "K"),
    (1, "8 rue Mistral", "v"),
    (3, "Banc en hêtre 341,70", None),              # the letters of the old text are used elsewhere: known limit
    (2, "44000 Pau", "6"),
    (3, "Banc en frêne 317,40", "h"),
])
def test_text_changed_with_the_letters_of_the_file(line, new, left):
    lines = [new if i == line else old for i, old in enumerate(LINES)]
    # "f" was not in the file: the editor added it
    assert _found(lines, held="f" if "f" in new else "") == left


def test_untouched_file():
    assert _found() is None
    # Word writes some spaces as moves: the one of its table is then in no text
    assert _found([line.replace(" ", "") for line in LINES]) is None


@pytest.mark.parametrize("producer, speaks", [
    (WORD, True), ("Skia/PDF m120", True), ("macOS Version 14.4 (Build 23E214) Quartz PDFContext", True),
    ("LibreOffice 7.4", True), ("Qt 5.15.2", True), ("GPL Ghostscript 10.0", True),
    ("Adobe PDF Library 15.0", False), ("iText 7.1", False), ("", False), ("Exporter for Microsoft Word", False),
])
def test_only_the_programs_that_keep_the_letters_used(producer, speaks):
    assert (_found(held="Z", producer=producer) == "Z") == speaks


def test_several_letters_are_quoted_in_order_and_not_all():
    assert _found(held="Zb") == "Z, b"
    many = "The quick brown fox jumps over the lazy dog, 0123456789 (ABCDEFGH)"
    assert _found([*LINES, many], held=many + "IJLNOQRSUVWX") == "I, J, L, N, O, Q, R, S, U, V"
    assert _found(LINES[:1], held="") is None       # half of the font is unused: it was not cut


@pytest.mark.parametrize("held, speaks", [("ZYX", True), ("ZYXW", True), ("ZYXWVUTSRQONLJIHGFDCA", False)])
def test_a_font_that_holds_much_more_than_the_page_says(held, speaks):
    assert bool(_found(held=held)) == speaks


def test_a_hidden_text_uses_its_letters():
    def hide(doc):
        doc[0].insert_text((60, 400), "Z", fontname="held", render_mode=3)
    assert _found(held="Z") == "Z"
    assert _found(held="Z", change=hide) is None


def test_a_text_on_another_page_uses_its_letters():
    def second_page(doc):
        page = doc.new_page()
        doc.xref_set_key(page.xref, "Resources", doc.xref_get_key(doc[0].xref, "Resources")[1])
        stream = f"BT /held 11 Tf 62 701 Td <{FONT.has_glyph(ord('Z')):04x}> Tj ET".encode()
        doc.update_stream(_new_contents(doc, page), stream)
    assert _found(held="Z", change=second_page) is None


def _new_contents(doc, page) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
    return xref


@pytest.mark.parametrize("change", [
    lambda doc: doc[0].add_freetext_annot((60, 400, 200, 430), "Vu"),
    lambda doc: doc[0].add_highlight_annot((60, 70, 120, 90)),
    lambda doc: doc[0].add_widget(_field()),
])
def test_a_page_with_an_annotation_or_a_field_is_not_read(change):
    assert _found(held="Z", change=change) is None


def _field() -> fitz.Widget:
    field = fitz.Widget()
    field.field_name, field.field_type, field.rect = "nom", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(60, 400, 200, 430)
    return field


def test_a_link_does_not_hide_the_letters():
    def link(doc):
        doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(60, 70, 120, 90), "uri": "https://example.org"})
    assert _found(held="Z", change=link) == "Z"


Z = f"<{FONT.has_glyph(ord('Z')):04x}>"
HELD = "/Resources<</Font<</held {font} 0 R>>>>"


def _object(doc, definition: str, stream: str | None = None) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, definition.replace("{font}", str(doc[0].get_fonts()[0][0])))
    if stream is not None:
        doc.update_stream(xref, stream.encode(), new=1)
    return xref


def _draw(doc, *streams: str, **resources: str) -> None:
    """Add streams to the page, and what they name to its resources."""
    page = doc[0]
    added = [_object(doc, "<<>>", stream) for stream in streams]
    doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{x} 0 R" for x in [*page.get_contents(), *added]) + "]")
    fonts = f"/Font<</held {page.get_fonts()[0][0]} 0 R>>"
    others = "".join(f"/{key}<<{value}>>" for key, value in resources.items())
    doc.xref_set_key(page.xref, "Resources", f"<<{fonts}{others}>>")


def _split(doc):
    _draw(doc, f"BT /held 11 Tf 62 403 Td [{Z}", "] TJ ET")         # one operator over two streams of the page


def _pattern(doc):
    tile = _object(doc, "<</Type/Pattern/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 99 40]/XStep 99/YStep 40" + HELD + ">>",
                   f"BT /held 14 Tf 5 10 Td {Z} Tj ET")
    _draw(doc, "/Pattern cs /P1 scn 51 103 407 301 re f", Pattern=f"/P1 {tile} 0 R")


def _font_in_a_state(doc):
    state = _object(doc, "<</Type/ExtGState/Font[{font} 0 R 11]>>")
    _draw(doc, f"q /G1 gs BT 62 403 Td {Z} Tj ET Q", ExtGState=f"/G1 {state} 0 R")


def _nested_forms(doc):
    form = _object(doc, "<</Type/XObject/Subtype/Form/BBox[0 0 611 797]" + HELD + ">>", f"BT /held 11 Tf 62 403 Td {Z} Tj ET")
    for _ in range(12):                             # Chrome: one per block that is partly transparent
        form = _object(doc, f"<</Type/XObject/Subtype/Form/BBox[0 0 611 797]/Resources<</XObject<</Fm {form} 0 R>>>>>>", "/Fm Do")
    _draw(doc, "/Fm Do", XObject=f"/Fm {form} 0 R")


@pytest.mark.parametrize("change", [_split, _pattern, _font_in_a_state, _nested_forms])
def test_a_text_drawn_in_another_way_uses_its_letters(change):
    assert _found(held="Z", change=change) is None


def test_an_operator_over_two_streams_is_read():
    assert _found(held="ZW", change=_split) == "W"


def test_a_font_that_only_writes_spaces():
    def space(doc):
        page = doc[0]
        page.insert_font(fontname="other", fontbuffer=fitz.Font("tibo").buffer)
        page.insert_text((60, 300), " ", fontname="other")
    assert _found(held="Z", change=space) == "Z"        # the other font is whole: it says nothing


def test_an_encoding_that_is_not_read_says_nothing():
    def encoding(doc):
        doc.xref_set_key(doc[0].get_fonts()[0][0], "Encoding", "/UniGB-UCS2-H")
    assert _found(held="Z", change=encoding) is None


def test_a_letter_written_with_another_code_is_used():
    # two drawings of a "7", the page writes one of them
    def twice(doc):
        font = doc[0].get_fonts()[0][0]
        table = int(doc.xref_get_key(font, "ToUnicode")[1].split()[0])
        doc.update_stream(table, doc.xref_stream(table) + b"\n1 beginbfchar\n<0fff> <0037>\nendbfchar")
    assert _found(change=twice) is None


def _simple_font(widths_of: str, encoding="/WinAnsiEncoding", apart=False):
    """A font of Word without a table: a width for the letters used, 0 for the others."""
    def change(doc):
        widths = "[" + " ".join("500" if chr(code) in widths_of else "0" for code in range(32, 256)) + "]"
        if apart:
            xref = doc.get_new_xref()
            doc.update_object(xref, widths)
            widths = f"{xref} 0 R"
        doc.update_object(doc[0].get_fonts()[0][0],
                          f"<</Type/Font/Subtype/TrueType/BaseFont/Arial/FirstChar 32/LastChar 255/Widths {widths}/Encoding {encoding}>>")
    return change


def _simple(change) -> str | None:
    doc = fitz.open()
    doc.new_page().insert_text((60, 80), ["Marie Exemple", "8 avenue Mistral"], fontname="helv")
    doc.set_metadata({"producer": WORD})
    change(doc)
    flag = check_leftover_letters(fitz.open("pdf", doc.tobytes()))
    return flag and flag.details["found"]


@pytest.mark.parametrize("apart", [False, True])
def test_a_font_without_a_table_has_its_widths(apart):
    used = "Marie Exemple 8 avenue Mistral"
    assert _simple(_simple_font(used, apart=apart)) is None
    assert _simple(_simple_font(used + "K", apart=apart)) == "K"
    assert _simple(_simple_font(used + "é", apart=apart)) is None         # not the same letter in every encoding
    assert _simple(_simple_font(used + "K", "<</Differences[75/one]>>", apart)) is None

    def type1(doc):                                 # its widths are often those of the whole font
        _simple_font(used + "K", apart=apart)(doc)
        doc.xref_set_key(doc[0].get_fonts()[0][0], "Subtype", "/Type1")
    assert _simple(type1) is None


def test_two_fonts_that_share_a_table():
    def second(doc):
        page = doc[0]
        page.insert_font(fontname="other", fontbuffer=fitz.Font("tibo").buffer)
        first, other = (font[0] for font in sorted(page.get_fonts(), key=lambda font: font[4] != "held"))
        doc.xref_set_key(other, "ToUnicode", doc.xref_get_key(first, "ToUnicode")[1])
        stream = f"BT /other 11 Tf 60 300 Td <{FONT.has_glyph(ord('Z')):04x}> Tj ET".encode()
        doc.update_stream(page.get_contents()[-1], doc.xref_stream(page.get_contents()[-1]) + b"\n" + stream)
    assert _found(held="Z", change=second) is None
    assert _found(held="ZW", change=second) == "W"

    def second_not_read(doc):
        second(doc)
        other, = (font[0] for font in doc[0].get_fonts() if font[4] == "other")
        doc.xref_set_key(other, "Encoding", "/UniGB-UCS2-H")
    assert _found(held="ZW", change=second_not_read) is None        # it may write the W


def test_a_small_font():
    def one_word(doc):
        doc.update_stream(int(doc.xref_get_key(doc[0].get_fonts()[0][0], "ToUnicode")[1].split()[0]), _table("Pau" + "LMN"))
    assert _found(["Pau"], change=one_word) == "L, M, N"            # three letters are few, even of six


def test_spaces_and_signs_that_are_not_drawn_do_not_count():
    def more(doc):
        table = int(doc.xref_get_key(doc[0].get_fonts()[0][0], "ToUnicode")[1].split()[0])
        # no-break space, soft hyphen, a bullet of a private range
        doc.update_stream(table, doc.xref_stream(table) + b"\n3 beginbfchar\n<0ffd> <00a0>\n<0ffe> <00ad>\n<0fff> <f0b7>\nendbfchar")
    assert _found(change=more) is None


@pytest.mark.parametrize("limit", ["MAX_FONTS", "MAX_TEXTS"])
def test_beyond_a_limit_nothing_is_read(monkeypatch, limit):
    monkeypatch.setattr(leftover_letters, limit, 0)
    assert _found(held="Z") is None


def test_declared_characters():
    table = (b"beginbfchar <05> <0041> <06> <00660069> endbfchar "
             b"beginbfrange <10> <11> <0030> <20> <21> [<0061> <0062>] endbfrange")
    assert declared_characters(table) == {5: "A", 0x10: "0", 0x11: "1", 0x20: "a", 0x21: "b"}
    assert declared_characters(b"beginbfrange <0000> <ffff> <0000> endbfrange") == {}
    assert declared_characters(b"") == {}


def test_hostile_tables_are_read_once_and_not_all(monkeypatch):
    def many_fonts(doc):
        page = doc[0]
        first = page.get_fonts()[0][0]
        names = " ".join(f"/F{i} {_object(doc, doc.xref_object(first, compressed=True))} 0 R" for i in range(50))
        doc.xref_set_key(page.xref, "Resources", f"<</Font<</held {first} 0 R {names}>>>>")
    doc = _file(held="Z", change=many_fonts)
    read = []
    monkeypatch.setattr(leftover_letters, "declared_characters", lambda cmap: read.append(1) or declared_characters(cmap))
    assert check_leftover_letters(doc).details["found"] == "Z"
    assert len(read) == 1
    monkeypatch.setattr(leftover_letters, "MAX_CMAP_BYTES", 100)
    assert check_leftover_letters(doc) is None and len(read) == 1


def test_hostile_widths_are_not_read(monkeypatch):
    used = "Marie Exemple 8 avenue Mistral"
    assert _simple(_simple_font(used + "K")) == "K"
    monkeypatch.setattr(leftover_letters, "MAX_CMAP_BYTES", 100)
    assert _simple(_simple_font(used + "K")) is None


def test_a_hostile_table_is_read_fast():
    line = b"<0000> <0fff> <0020> "
    start = time.perf_counter()
    assert declared_characters(b"beginbfrange " + line * 90_000 + b"endbfrange") == {}
    assert len(declared_characters(b"beginbfrange " + line * (MAX_DECLARED // 0x1000) + b"endbfrange")) == 0x1000
    assert time.perf_counter() - start < 2


def test_long_document_is_not_read(monkeypatch):
    monkeypatch.setattr(leftover_letters, "MAX_PAGES", 0)
    assert _found(held="Z") is None


def _result(*flags: tuple[str, str, dict]):
    modules = [ModuleResult("layout", [Flag(severity, code, "", details) for code, severity, details in flags], 70, 1.0)]
    return create_analysis_result("0" * 64, modules, document_type="invoice")


def _band(*flags: tuple[str, str, dict]) -> str:
    return _result(*flags).band


def test_it_asks_for_a_check(tmp_path):
    path = tmp_path / "page.pdf"
    _file(["Marie Exemple", *LINES[1:]]).save(path)
    flag, = analyze_layout(SimpleNamespace(file_path=str(path))).flags
    letters = (flag.code, flag.severity, flag.details)
    saved = ("META_DOCUMENT_MODIFIED", "high", {})
    assert _band(letters) == "REVIEW"
    assert not _result(letters).evidence_ledger     # shown, and it weighs nothing
    # One page kept out of three: saved again, and the letters of the others left behind
    assert _band(letters, saved) == _band(saved) == "REVIEW"
    # The other findings of this family still accuse beside a later save
    assert _band(("LAYOUT_VALUE_APART", "high", {"kind": "added", "found": "x"}), saved) == "SUSPICIOUS"
    assert "(K)" in get_flag_sentence(flag, "fr") and "(K)" in get_flag_sentence(flag, "en")
