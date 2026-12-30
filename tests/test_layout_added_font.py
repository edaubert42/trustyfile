"""Layout, kind "added": a text retyped in a font the editor adds to the file, on small pages made here."""

import time
from types import SimpleNamespace

import fitz
import pytest

from src.modules.layout import analyze_layout, typeface
from src.summary import get_flag_sentence

FONT = fitz.Font("tiro").buffer
ADDRESS = [((320, 120 + 13 * i), text) for i, text in enumerate(
    ["Camille Renaudin", "27 rue des Tilleuls", "Bâtiment C", "29200 Brest"])]
TABLE = [((left, 300 + 18 * i), text) for i, row in enumerate(
    [("Banc en hêtre", "1", "317,40"), ("Tabouret haut", "4", "86,20"), ("Miroir rond", "2", "43,60")])
    for left, text in zip((60, 330, 450), row)]
HEAD, FOOT = ((60, 50), "Atelier Exemple"), ((60, 780), "Merci de votre confiance.")
AFTER_HEAD, AFTER_FOOT = (64 + fitz.Font("tiro").text_length(text, 11) for _place, text in (HEAD, FOOT))
PAGE = [HEAD, *ADDRESS, *TABLE, ((60, 500), "Le montant est payable sous trente jours."), FOOT]


def _file(texts, again=(), size=11.0, change=None) -> bytes:
    """A page in one font, opened again to write the texts `again` in another copy of it."""
    data = b""
    for name, written, height in (("first", texts, 11), ("second", again, size)):
        doc = fitz.open("pdf", data) if data else fitz.open()
        page = doc[0] if data else doc.new_page()
        if written:
            page.insert_font(fontname=name, fontbuffer=FONT)
        for place, text, *other in written:
            page.insert_text(place, text, fontname=other[0] if other else name, fontsize=height)
        if change and data:
            change(page)
        data = doc.tobytes()
    return data


def _page(*texts, **options) -> list[str]:
    """What the check quotes on this page."""
    flag = typeface.check_added_font(fitz.open("pdf", _file(*texts, **options)))
    return [flag.details["found"]] if flag else []


def _without(old: str) -> list:
    return [item for item in PAGE if item[1] != old]


@pytest.mark.parametrize("old, new", [
    ("Camille Renaudin", "Nadia Benali"),
    ("27 rue des Tilleuls", "8 avenue Mistral"),
    ("Tabouret haut", "Fauteuil en velours"),
    ("86,20", "886,20"),
])
def test_retyped_text(old, new):
    place = next(place for place, text in PAGE if text == old)
    assert _page(_without(old), [(place, new)]) == [new]
    assert _page([*_without(old), (place, new)]) == []          # in the font object of the page


@pytest.mark.parametrize("font", ["helv", "cour"])
def test_retyped_in_another_font(font):
    """An editor that has not the font takes a similar one. A typewriter font does not look the same."""
    def retype(page):
        page.insert_text((60, 318), "Fauteuil en velours", fontname=font)
    assert _page([*_without("Tabouret haut")], change=retype) == ["Fauteuil en velours"] * (font == "helv")


def test_font_the_file_only_names():
    """Seen by both checks, said once."""
    doc = fitz.open("pdf", _file(_without("Camille Renaudin")))
    doc[0].insert_text(ADDRESS[0][0], "Nadia Benali", fontname="helv")
    doc = fitz.open("pdf", doc.tobytes())
    assert typeface.check_font_not_in_file(doc) and typeface.check_added_font(doc)
    assert [check(doc).details["kind"] for check in typeface.CHECKS] == ["font"]


def test_same_page_through_the_module(tmp_path):
    """The other checks of the module leave it alone, and the sentence says what is seen."""
    (tmp_path / "page.pdf").write_bytes(_file([HEAD, *ADDRESS[1:]], [(ADDRESS[0][0], "Nadia Benali")]))
    result = analyze_layout(SimpleNamespace(file_path=str(tmp_path / "page.pdf")))
    [flag] = result.flags
    assert (result.confidence, flag.severity, flag.details["kind"]) == (1.0, "medium", "added")
    assert "« Nadia Benali »" in get_flag_sentence(flag, "fr") and "a pu être retapé" in get_flag_sentence(flag, "fr")
    assert "may have been retyped" in get_flag_sentence(flag, "en")


@pytest.mark.parametrize("again", [
    [((60, 600), "Client :"), ((105, 600), "Nadia Benali")],                # a line of its own
    [((60, 513), "Reçu le 3 mars 2026")],                                   # printed by those who file it
    [((60, 513), "Bon pour accord")],
    [((60, 513), "Comptabilisé")],
    [((60, 318), "42")],                                                    # too short to be a name
    [((60, 336), "Livraison :")],                                           # a label
    [((60, 513), "Le délai de rétractation est de quatorze jours après la livraison.")],     # a note
    [((60, 37), "Facture n° 12")],                                          # a title or a number added
    [((60, 793), "Document n° 12")],
    [((AFTER_FOOT, 780), ", à Brest")],                                     # on the last line of the page
    [((AFTER_HEAD, 50), ", à Brest")],                                      # on the first
    [((330, 300 + 18 * i), f"{i} pièces") for i in range(typeface.MAX_USES + 1)],       # the program chose it
], ids=["own line", "received", "agreed", "in the books", "two signs", "label", "note", "head", "foot", "last line", "first line", "many"])
def test_honest_font_added_last(again):
    assert _page(_without("Tabouret haut"), again) == []


def test_the_last_line_of_the_page_can_be_the_total():
    """A line with a number is a row, not a footer."""
    page = [HEAD, *ADDRESS, *TABLE]
    assert _page([*page, ((60, 354), "Total à payer")], [((450, 354), "4 447,20")]) == ["4 447,20"]
    assert _page([*page, ((450, 354), "447,20")], [((60, 354), "Total à régler")]) == ["Total à régler"]


def _row(*texts, y=354, lefts=(60, 330, 450)) -> list:
    return [((left, y), text) for left, text in zip(lefts, texts)]


@pytest.mark.parametrize("again, quoted", [
    (_row("Fauteuil en velours", "3", "412,60", y=336.1), "Fauteuil en velours"),
    (_row("Fauteuil en velours", "3", "412,60", y=700), "Fauteuil en velours"),
    (_row("Fauteuil en velours", "3", "412,60") + _row("Lampe en verre", "1", "32,90", y=372), "Fauteuil en velours"),
    ([((60, 354), "Livraison"), ((450, 354), "12,00")], "Livraison"),
    ([((60, 354), "Avoir"), ((450, 354), "(412,60)")], "Avoir"),
    ([((60, 354), "Virement reçu"), ((450, 354), "412,60")], "Virement reçu"),
    ([((330, 354), "3"), ((450, 354), "412,60")], "412,60"),
    ([((60, 354), "4"), ((90, 354), "Fauteuil en velours"), ((450, 354), "412,60")], "Fauteuil en velours"),
])
def test_row_added_under_the_last_text_of_the_page(again, quoted):
    assert _page([HEAD, *ADDRESS, *TABLE], again) == _page([HEAD, *ADDRESS, *TABLE[:6]], again) == [quoted]


DATES = [((330, 300 + 18 * i), f"0{i + 1}.03.26") for i in range(3)]


@pytest.mark.parametrize("texts, again", [
    (TABLE, _row("Page", "3", "sur 4")),
    (TABLE, _row("Le 12/03/2026", "", "3 / 4")),
    ([*TABLE[::3], *DATES], [((330, 700), "12.03.26"), ((60, 700), "Page 3")]),
    (TABLE, _row("Livraison", "", "0012 4587 9963")),
    (TABLE, _row("Livraison", "3", "412,60", lefts=(90, 200, 450))),            # an amount alone in its column
    (TABLE, _row("Livraison", "3", "412,60", lefts=(60, 330, 400))),
    (TABLE, [((60, 354), "Livraison"), ((450, 372), "412,60")]),                # not on one line
    ([*TABLE[::3], ((330, 282), "Pièces"), ((450, 282), "Prix")], _row("Fauteuil", "3", "412,60")),         # a server fills in the table
    ([*TABLE[::3], ((450, 282), "Prix"), *_row("Total", "0", "0,00", y=336)], _row("Fauteuil", "3", "412,60")),
    (TABLE, [((60, 354), "Total", "tibo"), ((450, 354), "447,20", "tibo")]),    # bold: not a row like the others
    (TABLE, _row("Fauteuil en velours", "3", "412,60", y=200)),                 # above the table
    (TABLE, [((60, 354), "Payé par carte"), ((450, 354), "447,20")]),
    (TABLE, [((60, 354), "Reçu"), ((450, 354), "447,20")]),
    (TABLE, [((60, 354), "Comptabilisé"), ((450, 354), "447,20")]),
], ids=["page", "date and page", "short date", "reference", "no other column", "no amount column", "two lines", "titles", "one amount", "bold",
        "above the table", "paid", "received", "in the books"])
def test_honest_text_under_the_last_one(texts, again):
    assert _page([HEAD, *ADDRESS, *texts], [item for item in again if item[1]]) == []


def test_row_in_another_size_is_not_one_of_the_table():
    assert _page([HEAD, *ADDRESS, *TABLE], _row("Fauteuil en velours", "3", "412,60"), size=8) == []


def test_name_after_the_label_of_a_template():
    """A server writes the names on a page made elsewhere, with its own copy of the font."""
    assert _page([*PAGE, ((60, 600), "Client :")], [((105, 600), "Nadia Benali")]) == []


def test_another_size():
    assert _page(_without("Camille Renaudin"), [(ADDRESS[0][0], "Nadia Benali")], size=12.0) == []


def test_two_copies_used_in_turn():
    """The page goes on in the first copy: one program with two copies."""
    def go_on(page):
        page.insert_text((60, 700), "Merci de votre confiance.", fontname="first")
    assert _page(_without("Camille Renaudin"), [(ADDRESS[0][0], "Nadia Benali")], change=go_on) == []


def test_foot_of_the_page_in_a_font_of_its_own():
    """Written before or after the new text, it changes nothing."""
    def foot(page):
        page.insert_text((60, 800), "Page 1 sur 1", fontname="helv")
    assert _page(_without("Camille Renaudin"), [(ADDRESS[0][0], "Nadia Benali")], change=foot) == ["Nadia Benali"]


def test_form_field():
    """Its value is drawn after the page: it was typed in the form, and the text of the page is still read."""
    def field(page):
        page.draw_rect(fitz.Rect(300, 700, 460, 716))
        widget = fitz.Widget()
        widget.field_type, widget.field_name, widget.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "nom", "Nadia Benali"
        widget.rect = fitz.Rect(300, 700, 460, 716)
        page.add_widget(widget)
    assert _page(PAGE, change=field) == []
    assert _page(_without("86,20"), [((450, 318), "886,20")], change=field) == ["886,20"]


@pytest.mark.parametrize("texts, values", [
    (_without("86,20"), [((450, 318), "86,20")]),
    ([HEAD, *ADDRESS, *TABLE], [((330, 354), "3"), ((450, 354), "412,60")]),
], ids=["one value", "row under the table"])
def test_form_field_flattened(texts, values):
    """Its value becomes a text of the page, next to the others and in a font of its own."""
    doc = fitz.open("pdf", _file(texts))
    for (x, y), value in values:
        widget = fitz.Widget()
        widget.field_type, widget.field_name, widget.field_value = fitz.PDF_WIDGET_TYPE_TEXT, f"value {x}", value
        widget.rect, widget.text_fontsize = fitz.Rect(x, y - 12, x + 70, y + 4), 11
        doc[0].add_widget(widget)
    doc = fitz.open("pdf", doc.tobytes())
    doc.bake()
    doc = fitz.open("pdf", doc.tobytes())
    assert values[-1][1] in doc[0].get_text() and not list(doc[0].widgets())
    assert [check(doc) for check in typeface.CHECKS] == [None]


def test_comment_typed_in_a_reader():
    """Drawn after the page too, and in a font of the same name: the page itself has one copy."""
    doc = fitz.open()
    page = doc.new_page()
    for place, text in _without("86,20"):
        page.insert_text(place, text, fontname="helv")
    page.insert_text((60, 800), "Page 1 sur 1", fontname="tiro")
    comment = page.add_freetext_annot(fitz.Rect(450, 306, 520, 324), "886,20", fontsize=11, fontname="helv")
    comment.update()
    assert typeface.check_added_font(fitz.open("pdf", doc.tobytes())) is None


def test_hidden_text_is_left_out():
    """The text layer of a scan, written last: the new text is still seen, and the layer never is."""
    def hide(page):
        page.insert_text((60, 700), "Banc en hêtre", fontname="first", render_mode=3)
    assert _page(_without("86,20"), [((450, 318), "886,20")], change=hide) == ["886,20"]
    assert _page(PAGE, change=hide) == []


def test_many_notes_in_a_font_of_their_own():
    """The program ends the page with its conditions: they do not hide the text typed after them."""
    doc = fitz.open("pdf", _file(_without("86,20")))
    for i in range(typeface.MAX_USES + 1):
        doc[0].insert_text((60, 600 + 13 * i), f"Condition {i}", fontname="helv")
    doc = fitz.open("pdf", doc.tobytes())
    assert typeface.check_added_font(doc) is None
    doc[0].insert_font(fontname="second", fontbuffer=FONT)
    doc[0].insert_text((450, 318), "886,20", fontname="second")
    assert typeface.check_added_font(fitz.open("pdf", doc.tobytes())).details["found"] == "886,20"


def test_date_retyped_at_the_end_of_a_sentence():
    """Written right after the last words of the page, it is still a text of its own."""
    place = 60 + fitz.Font("tiro").text_length("Fait à Brest, le ", 11), 600
    assert _page([*PAGE, ((60, 600), "Fait à Brest, le")], [(place, "3 mars 2026")]) == ["3 mars 2026"]


def test_word_cut_in_two_copies():
    """Word writes some letters with another copy of its font: the piece goes on where the word stopped."""
    end = 60 + fitz.Font("tiro").text_length("Banc de l'insti", 11), 354
    assert _page([*PAGE, ((60, 354), "Banc de l'insti")], [(end, "tut")]) == []


@pytest.mark.parametrize("beside", ["comma", "another line"])
def test_what_touches_a_retyped_text_is_no_cut_word(beside):
    """A comma right after the name, or a text of another line that stops where the name starts."""
    width = fitz.Font("tiro").text_length
    other = {"comma": ((60 + width("Nadia Benali", 11), 600), ", née à Brest"),
             "another line": ((60, 700), "Document")}[beside]
    name = {"comma": (60, 600), "another line": (60 + width("Document", 11), 318)}[beside]
    texts = [*PAGE, other] + [((name[0], 300), "Camille Renaudin")] * (beside == "another line")
    assert _page(texts, [(name, "Nadia Benali")]) == ["Nadia Benali"]


def test_text_typed_in_a_page_of_many_copies():
    """Quartz can start a new copy at each paragraph: what is typed afterwards is still the last."""
    data = _file(_without("86,20"))
    for i in range(typeface.MAX_USES + 1):
        doc = fitz.open("pdf", data)
        doc[0].insert_font(fontname=f"copy{i}", fontbuffer=FONT)
        doc[0].insert_text((60, 520 + 14 * i), f"Article {i}", fontname=f"copy{i}")
        data = doc.tobytes()
    doc = fitz.open("pdf", data)
    doc[0].insert_font(fontname="last", fontbuffer=FONT)
    doc[0].insert_text((450, 318), "886,20", fontname="last")
    assert typeface.check_added_font(fitz.open("pdf", doc.tobytes())).details["found"] == "886,20"


@pytest.mark.parametrize("mode", [0, 2], ids=["ligature", "false bold"])
def test_letters_mupdf_counts_otherwise(mode):
    """A ligature is one drawing for two letters, false bold is each letter drawn twice."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="first", fontbuffer=FONT)
    page.insert_text((60, 80), "Certi\ufb01cat" if mode == 0 else "Certificat", fontname="first", render_mode=mode)
    for place, text in _without("86,20"):
        page.insert_text(place, text, fontname="first")
    if mode == 0:
        table = next(xref for xref in range(1, doc.xref_length()) if b"beginbf" in (doc.xref_stream(xref) or b""))
        cmap = doc.xref_stream(table)
        assert b"FB01" in cmap.upper()
        doc.update_stream(table, cmap.replace(b"<fb01>", b"<00660069>").replace(b"<FB01>", b"<00660069>"))
    doc = fitz.open("pdf", doc.tobytes())
    letters = [char[1] for span in doc[0].get_texttrace() for char in span["chars"]]
    assert min(letters) < 0 if mode == 0 else len(letters) > len("".join(text for _place, text in _without("86,20"))) + 10
    doc[0].insert_font(fontname="second", fontbuffer=FONT)
    doc[0].insert_text((450, 318), "886,20", fontname="second")
    flag = typeface.check_added_font(fitz.open("pdf", doc.tobytes()))
    assert flag and flag.details["found"] == "886,20"


def test_page_that_starts_with_signs():
    """Nothing but stars in the first copy: no neighbour, and no crash."""
    assert _page([((60, 50), "* * *")], [((60, 300), "Nadia Benali")]) == []


def test_program_that_makes_two_copies_itself():
    """InDesign numbers its fonts together: here the second comes before the file of the first."""
    doc = fitz.open("pdf", _file(_without("86,20"), [((450, 318), "886,20")]))
    assert typeface.check_added_font(doc)
    first = min(font[0] for font in doc[0].get_fonts())
    moved = doc.get_new_xref()
    doc.update_object(moved, "<</Type/FontDescriptor>>")
    doc.xref_set_key(first, "FontDescriptor", f"{moved} 0 R")
    assert typeface.check_added_font(doc) is None


def test_last_object_of_fonts_that_point_to_each_other():
    doc = fitz.open()
    fonts = [doc.get_new_xref() for _ in range(3)]
    for font, other in zip(fonts, (*fonts[1:], fonts[0])):
        doc.update_object(font, f"<</Type/Font/Next {other} 0 R/Missing 9999999999 0 R>>")
    assert typeface._last_object(typeface._references(doc), {fonts[0]}) == fonts[2]


def test_parts_of_a_page():
    assert typeface._parts([]) == []
    assert typeface._parts([5, 5, 6, 5]) == [0, 0, 0, 0]
    assert typeface._parts([5, 6, 5, 8, 8, 9]) == [0, 0, 0, 1, 1, 2]


def test_hostile_page_is_read_fast():
    """Hundreds of copies of one font, each with its texts."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "a")
    fonts = []
    for _ in range(200):
        fonts.append(doc.get_new_xref())
        doc.update_object(fonts[-1], "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    names = "".join(f"/C{i} {xref} 0 R" for i, xref in enumerate(fonts))
    doc.xref_set_key(page.xref, "Resources", f"<</Font<<{names}>>>>")
    texts = "".join(f"/C{i // 10} 5 Tf 1 0 0 1 {60 + i % 7} {800 - i / 3:.2f} Tm (Banc 12) Tj\n" for i in range(10 * len(fonts)))
    doc.update_stream(page.get_contents()[0], f"BT {texts} ET".encode())
    start = time.perf_counter()
    typeface.check_added_font(doc)
    assert time.perf_counter() - start < 5


def test_thousands_of_amounts_are_read_fast():
    text = typeface._Text("317,40", 450, 480, 0, 11, "Tiro", (False, False, False), 5)
    before = [typeface.replace(text, left=left, right=left + 30, base=float(base)) for base in range(6_000) for left in (60, 450)]
    last = [typeface.replace(text, base=base) for base in range(7_000, 7_012)]
    start = time.perf_counter()
    assert typeface._added_row(last, before) is None
    assert time.perf_counter() - start < 5


def test_long_object_is_read_once():
    """An object that names 200 000 others, on a page of many parts."""
    doc = fitz.open()
    numbers = [doc.get_new_xref() for _ in range(2)]
    doc.update_object(numbers[0], f"<</Type/Font/Next {numbers[1]} 0 R>>")
    doc.update_object(numbers[1], "[" + f"{numbers[0]} 0 R " * 200_000 + "]")
    references = typeface._references(doc)
    assert typeface._last_object(references, {numbers[0]}) == numbers[1]
    start = time.perf_counter()
    for _ in range(100):
        typeface._last_object(references, {numbers[0]})
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize("long", ["1" * 40_000 + "x", " " * 20_000 + "a" + " " * 20_000 + "1"], ids=["digits", "blanks"])
def test_text_without_end_is_read_fast(long):
    """The text beside is read once, whatever its length."""
    text = typeface._Text("Nadia", 60, 90, 100, 11, "Times", (False, False, False))
    beside = typeface._Text(long, 0, 58, 100, 11, "Times", (False, False, False))
    start = time.perf_counter()
    assert not typeface._same_role(text, beside)
    assert time.perf_counter() - start < 1
