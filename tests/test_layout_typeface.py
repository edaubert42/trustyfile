"""Layout, kind "font": a text retyped in a font the file only names, on small pages made here."""

import time
from types import SimpleNamespace

import fitz
import pytest

from src.models import Flag, ModuleResult
from src.modules.layout import analyze_layout, typeface
from src.scoring import create_analysis_result
from src.summary import get_flag_sentence

ADDRESS = [((320, 120 + 13 * i), text) for i, text in enumerate(
    ["Camille Renaudin", "27 rue des Tilleuls", "Bâtiment C", "29200 Brest"])]
TABLE = [((left, 300 + 18 * i), text) for i, row in enumerate(
    [("Banc en hêtre", "1", "317,40"), ("Tabouret haut", "4", "86,20"), ("Miroir rond", "2", "43,60")])
    for left, text in zip((60, 330, 450), row)]
LETTER = [((60, 500 + 16 * i), text) for i, text in enumerate(
    ["Nous vous remercions de votre confiance.", "Le montant est payable sous trente jours."])]
PAGE = [*ADDRESS, *TABLE, *LETTER]


def _page(tmp_path, texts, retyped=(), font="helv", size=11.0, held="tiro", change=None) -> list[str]:
    """What the check quotes on a page in a font of the file, with `retyped` texts in one it only names."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="held", fontbuffer=fitz.Font(held).buffer)
    for place, text in texts:
        page.insert_text(place, text, fontname="held", fontsize=11)
    for place, text in retyped:
        page.insert_text(place, text, fontname=font, fontsize=size)
    if change:
        change(doc)
    path = tmp_path / "page.pdf"
    doc.save(path)
    result = analyze_layout(SimpleNamespace(file_path=str(path)))
    assert result.confidence == 1.0
    return [flag.details["found"] for flag in result.flags if flag.details["kind"] == "font"]


def _replaced(old: str, new: str) -> dict:
    """The page without a text, and the new one in its place."""
    place = next(place for place, text in PAGE if text == old)
    return {"texts": [item for item in PAGE if item[1] != old], "retyped": [(place, new)]}


@pytest.mark.parametrize("old, new", [
    ("Camille Renaudin", "Nadia Benali"),              # the first line of an address
    ("27 rue des Tilleuls", "8 avenue Mistral"),
    ("29200 Brest", "64000 Pau"),
    ("Tabouret haut", "Fauteuil en velours"),             # a row of a table
    ("86,20", "886,20"),
])
def test_retyped_text(tmp_path, old, new):
    assert _page(tmp_path, **_replaced(old, new)) == [new]
    assert _page(tmp_path, PAGE) == []


def test_retyped_amount_of_a_right_aligned_column(tmp_path):
    """The label is far away and in bold: only the right edges agree."""
    def at(text, font):
        return 540 - fitz.get_text_length(text, font, 11)
    texts = [*PAGE, *(((at(text, "tiro"), y), text) for y, text in ((620, "1 317,40"), (652, "317,80")))]
    assert _page(tmp_path, texts, [((at("9 000,00", "helv"), 636), "9 000,00")]) == ["9 000,00"]


def test_name_and_street_retyped_together(tmp_path):
    """Each is the neighbour of the other: the next line that was not retyped is enough."""
    names = [(ADDRESS[0][0], "Nadia Benali"), (ADDRESS[1][0], "8 avenue Mistral")]
    assert _page(tmp_path, [item for item in PAGE if item not in ADDRESS[:2]], names) == ["Nadia Benali"]


@pytest.mark.parametrize("before, after", [("Nous certifions que", "a suivi la formation."),
                                           ("Nous certifions que", "Fait à Brest"), ("Mme.", ", née à Brest")])
def test_name_retyped_in_a_sentence(tmp_path, before, after):
    left = 60 + fitz.get_text_length(before + " ", "tiro", 11)
    right = left + fitz.get_text_length("Nadia Benali ", "helv", 11)
    texts = [*PAGE, ((60, 600), before), ((right, 600), after)]
    assert _page(tmp_path, texts, [((left, 600), "Nadia Benali")]) == ["Nadia Benali"]


def test_name_retyped_where_the_page_draws_it(tmp_path):
    """In reading order, between the two halves of its sentence, and a table drawn from right to left."""
    def write(doc):
        for left, text, font in ((60, "Nous certifions que", "held"), (160, "Nadia Benali", "helv"), (226, "a suivi la formation.", "held")):
            doc[0].insert_text((left, 600), text, fontname=font)
        for place, text in reversed(TABLE):
            doc[0].insert_text((place[0], place[1] + 350), text, fontname="held")
    assert _page(tmp_path, ADDRESS, change=write) == ["Nadia Benali"]


def test_words_drawn_one_by_one(tmp_path):
    texts = [item for item in PAGE if item != ADDRESS[0]]
    words = [((320, 120), "Nadia"), ((320 + fitz.get_text_length("Nadia ", "helv", 11), 120), "Benali")]
    assert _page(tmp_path, texts, words) == ["Nadia Benali"]


@pytest.mark.parametrize("pieces, texts", [
    ([(60, 100, "Nadia", 11), (90.5, 100, "Benali", 11)], ["Nadia Benali"]),
    ([(60, 100, "Nadia", 11), (90.5, 130, "Benali", 11)], ["Nadia", "Benali"]),
    ([(60, 100, "Nadia", 11), (90.5, 100, "Benali", 8)], ["Nadia", "Benali"]),
    ([(300, 100, "Nadia", 11), (60, 100, "Benali", 11)], ["Nadia", "Benali"]),
], ids=["one text", "another line", "another size", "back on the line"])
def test_pieces_of_one_text(pieces, texts):
    page = fitz.open().new_page()
    for left, base, text, size in pieces:
        page.insert_text((left, base), text, fontsize=size)
    assert [text.text for text in typeface._texts(page, page.get_texttrace())] == texts


@pytest.mark.parametrize("key, value, named", [
    ("Subtype", "/Type1", {"Helvetica"}),
    ("Subtype", "/Type0", set()),               # described further down in the file
    ("BaseFont", "/Calibri", set()),            # no editor falls back to it
])
def test_font_that_is_only_named(key, value, named):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "Nadia Benali")
    doc.xref_set_key(page.get_fonts()[0][0], key, value)
    assert typeface._named_only(page) == named


def test_lines_drawn_in_one_go(tmp_path):
    """MuPDF gives them as one text, at the height of the first."""
    lines = [((320, 120), "Bâtiment C\n27 rue des Tilleuls\n29200 Brest\nFrance")]
    assert _page(tmp_path, [*TABLE, *LETTER, *lines], [((320, 175), "Nadia Benali")]) == ["Nadia Benali"]


def _label(place: tuple[int, int], label: str) -> list:
    return [*PAGE, (place, label)]


@pytest.mark.parametrize("page", [
    # The names of a template filled in by a server come in one font, the labels in another
    {"texts": _label((60, 600), "Client :"), "retyped": [((105, 600), "Nadia Benali")]},
    {"texts": _label((60, 600), "Client"), "retyped": [((180, 600), "Nadia Benali")]},
    {"texts": _label((60, 600), "Madame"), "retyped": [((102, 600), "Nadia Benali")]},
    # Only the text just before or just after belongs to the same sentence
    {"texts": _label((300, 600), "Signature du client"), "retyped": [((60, 600), "Nadia Benali")]},
    {"texts": _label((60, 600), "a suivi la formation."), "retyped": [((300, 600), "Nadia Benali")]},
    {"texts": _label((300, 600), "N° 12"), "retyped": [((60, 600), "Nadia Benali")]},
    {"texts": _label((60, 600), "Nous certifions que"), "retyped": [((400, 600), "Nadia Benali")]},
    {"texts": _label((300, 600), "a suivi la formation."), "retyped": [((60, 600), "Nadia Benali")]},
    {"texts": _label((130, 600), "Responsable"), "retyped": [((60, 600), "Nadia Benali")]},
    # Printed by those who file the document, under its last line
    {"texts": PAGE, "retyped": [((60, 532), "Reçu le 3 mars 2026")]},
    {"texts": PAGE, "retyped": [((60, 532), "Duplicata")]},
    # Chosen, it shows
    {**_replaced("Camille Renaudin", "Nadia Benali"), "font": "hebo"},
    {**_replaced("Camille Renaudin", "Nadia Benali"), "font": "heit"},
    {**_replaced("Camille Renaudin", "Nadia Benali"), "size": 12.0},
    {**_replaced("29200 Brest", "contact@exemple.fr"), "font": "cour"},
    # Nothing around it
    {"texts": PAGE, "retyped": [((60, 800), "Document original")]},
    {"texts": PAGE, "retyped": [((60, 370), "Document original")]},
    {"texts": PAGE, "retyped": [((200, 300), "€ 1")]},
    {"texts": PAGE, "retyped": [((200, 309), "Document original")]},
    {"texts": [*PAGE, ((60, 600), "................")], "retyped": [((60, 614), "Nadia Benali")]},
], ids=["label", "label without a colon", "title", "far on the right", "far on the left", "number", "long after a sentence", "long before a sentence", "title after", "received", "duplicate", "bold", "italic", "larger", "address in Courier", "foot of the page",
        "next paragraph", "two signs", "between two rows", "dotted line"])
def test_honest_text_in_another_font(tmp_path, page):
    assert _page(tmp_path, **page) == []


def test_font_of_the_document(tmp_path):
    """More than a few texts in Helvetica: the program chose it."""
    rows = [((330, 300 + 18 * i), f"{i} pièces") for i in range(typeface.MAX_USES + 1)]
    texts = [((60, 300 + 18 * i), f"{i} 317,40") for i in range(len(rows))]
    assert _page(tmp_path, texts, rows) == []
    assert _page(tmp_path, texts, rows[1:]) == ["1 pièces"]


@pytest.mark.parametrize("notes, found", [(typeface.MAX_USES, []), (typeface.MAX_USES - 1, ["Fauteuil"])])
def test_bold_counts_with_its_family(tmp_path, notes, found):
    """A row in Helvetica Bold, on a page that also writes its notes in Helvetica."""
    rows = [((60, 318), "Fauteuil")]
    def write(doc):
        for i in range(notes):
            doc[0].insert_text((60, 600 + 15 * i), "Ligne de prestation", fontname="helv")
    page = _replaced("Tabouret haut", "")["texts"]
    assert _page(tmp_path, page, rows, font="hebo", held="tibo", change=write) == found


def test_fixed_pitch_font_that_does_not_say_so():
    assert typeface._look("LetterGothic,Bold", 0) == (True, False, True)
    assert typeface._look("CenturyGothic", 0) == typeface._look("MonotypeCorsiva", 0) == (False, False, False)


def test_no_font_in_the_file(tmp_path):
    """Times and Helvetica, both only named."""
    def forget(doc):
        for xref, *_ in doc[0].get_fonts():
            if doc.xref_get_key(xref, "Subtype")[1] == "/Type0":
                doc.update_object(xref, "<</Type/Font/Subtype/Type1/BaseFont/Times-Roman/Encoding/WinAnsiEncoding>>")
    assert _page(tmp_path, **_replaced("Camille Renaudin", "Nadia Benali"), change=forget) == []


def test_font_described_and_not_held(tmp_path):
    """Word leaves Arial out of the file, and writes its widths and its description."""
    def describe(doc):
        for xref, *_ in doc[0].get_fonts():
            if doc.xref_get_key(xref, "BaseFont")[1] == "/Helvetica":
                doc.xref_set_key(xref, "FontDescriptor", "<</Type/FontDescriptor/FontName/Helvetica/Flags 32>>")
    assert _page(tmp_path, **_replaced("Camille Renaudin", "Nadia Benali"), change=describe) == []


@pytest.mark.parametrize("drawn", [{"render_mode": 3}, {"rotate": 90}], ids=["hidden", "turned"])
def test_text_that_is_not_read_with_the_others(tmp_path, drawn):
    page = _replaced("Camille Renaudin", "")["texts"]
    assert _page(tmp_path, page, change=lambda doc: doc[0].insert_text((320, 120), "Nadia Benali", **drawn)) == []


def test_turned_text_is_not_counted(tmp_path):
    """Drawn letter above letter, it would read as many short texts."""
    def turn(doc):
        doc[0].insert_text((30, 700), "Document original", rotate=90)
    assert _page(tmp_path, **_replaced("Camille Renaudin", "Nadia Benali"), change=turn) == ["Nadia Benali"]


@pytest.mark.parametrize("kind", ["font", "added"])
def test_never_accuses_with_another_trace(kind):
    """The same added text is seen by two rules: it counts once."""
    font = Flag("medium", "LAYOUT_VALUE_APART", "", {"kind": kind, "found": "Nadia Benali", "page": 0})
    others = [ModuleResult("structure", [Flag("high", "STRUCT_PAGE_TWO_WRITERS", "")], 70, 1.0),
              ModuleResult("metadata", [Flag("high", "META_DOCUMENT_MODIFIED", "")], 70, 1.0)]
    without, with_it, alone = (create_analysis_result("h", results) for results in (
        others, [ModuleResult("layout", [font], 70, 1.0), *others], [ModuleResult("layout", [font], 70, 1.0)]))
    assert (with_it.band, with_it.trust_score) == (without.band, without.trust_score) == ("REVIEW", without.trust_score)
    assert alone.band == "REVIEW"


def test_hostile_page_is_read_fast(tmp_path):
    """Hundreds of fields and thousands of texts, then one text without end."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
    page.insert_text((60, 40), [str(i) for i in range(3000)], fontname="held", fontsize=5, lineheight=0.05)
    page.insert_text((60, 820), "Nadia Benali")
    for i in range(100):
        field = fitz.Widget()
        field.field_type, field.field_name, field.rect = fitz.PDF_WIDGET_TYPE_TEXT, f"f{i}", fitz.Rect(0, i, 9, i + 1)
        page.add_widget(field)
    second = doc.new_page()
    second.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
    second.insert_text((60, 100), "a", fontname="held")
    second.insert_text((60, 120), "b" * 300_000)
    start = time.perf_counter()
    typeface.check_font_not_in_file(doc)
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("flattened", [False, True])
def test_form_field(tmp_path, flattened):
    """The value of a field is in Helvetica, also once the form is flattened."""
    def fill(doc):
        field = fitz.Widget()
        field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "nom", "Nadia Benali"
        field.rect, field.text_font, field.text_fontsize = fitz.Rect(320, 108, 460, 124), "Helv", 11
        doc[0].add_widget(field)
        if flattened:
            doc.bake()
    page = _replaced("Camille Renaudin", "")["texts"]
    assert _page(tmp_path, page, [((60, 800), "Page 1 sur 1")], change=fill) == []


def test_sentence_asks_for_a_check(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
    page.insert_text((60, 100), "27 rue des Tilleuls", fontname="held")
    page.insert_text((60, 87), "Nadia Benali")
    flag = typeface.check_font_not_in_file(doc)
    assert flag.severity == "medium"
    assert "Nadia Benali" in get_flag_sentence(flag, "fr") and "a pu être retapé" in get_flag_sentence(flag, "fr")
    assert "may have been retyped" in get_flag_sentence(flag, "en")
