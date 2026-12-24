"""Readings module: the page shows a value its text does not hold, or the file keeps another one."""

import re
from types import SimpleNamespace

import fitz
import pytest

from src.modules.readings import analyze_readings

IBAN = "FR76 3000 6000 0112 3456 7890 189"
OTHER_IBAN = "FR14 2004 1010 0505 0001 3M02 606"
INVOICE = ("Menuiserie Exemple", "12 rue du Test, 75000 Paris", "Facture F-7 du 3 octobre 2026",
           "Pose de deux fenêtres et d'une porte, fournitures comprises",
           "Merci de régler la somme à réception de cette facture",
           "Total HT 6 166,67", "TVA 1 233,33")
TOTAL_AT = 60 + 20 * len(INVOICE)       # where the next line goes


def _doc(*lines: str) -> fitz.Document:
    doc = fitz.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((50, 60 + 20 * i), line, fontsize=10)
    return doc


def _found(doc: fitz.Document, tmp_path) -> list[tuple[str, str]]:
    path = tmp_path / "file.pdf"
    path.write_bytes(doc.tobytes())
    result = analyze_readings(SimpleNamespace(file_path=str(path)))
    assert result.confidence == 1
    return [(flag.details["kind"], flag.details["found"]) for flag in result.flags]


def _picture_of(text: str) -> bytes:
    with fitz.open() as doc:
        page = doc.new_page(width=70, height=16)
        page.insert_text((2, 12), text, fontsize=10)
        return page.get_pixmap(dpi=300).tobytes("png")


def _picture_of_a_1() -> bytes:
    with fitz.open() as doc:
        page = doc.new_page(width=6, height=10)
        page.insert_text((0.2, 9), "1", fontsize=10)
        return page.get_pixmap(dpi=600).tobytes("png")


# --- seen on the page, not in its text ----------------------------------------

@pytest.fixture
def tesseract():
    pytest.importorskip("pytesseract").get_tesseract_version()


def test_a_total_pasted_as_a_picture(tmp_path, tesseract):
    doc = _doc(*INVOICE, "Total TTC")
    assert _found(doc, tmp_path) == []
    doc[0].insert_image(fitz.Rect(100, TOTAL_AT - 12, 170, TOTAL_AT + 4), stream=_picture_of("7 400,00"))
    assert _found(doc, tmp_path) == [("seen", "7 400,00")]


def test_the_same_page_with_its_text(tmp_path, tesseract):
    """The value is in the text of the page, or typed in a form field."""
    assert _found(_doc(*INVOICE, "Total TTC 7 400,00", f"IBAN {IBAN}"), tmp_path) == []
    doc = _doc(*INVOICE, "Total TTC")
    field = fitz.Widget()
    field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "total", "7 400,00"
    field.rect, field.text_fontsize = fitz.Rect(100, TOTAL_AT - 12, 170, TOTAL_AT + 4), 10
    doc[0].add_widget(field)
    assert _found(doc, tmp_path) == []


def test_a_count_next_to_an_amount_is_not_a_bigger_amount(tmp_path, tesseract):
    """"7" pieces, then "141,00" in the next column, written column by column: read as 7 141,00."""
    doc = _doc(*INVOICE, "Total pièces")
    doc[0].insert_text((130, TOTAL_AT), "7", fontsize=10)
    doc[0].insert_text((300, 400), "Merci de votre confiance", fontsize=10)
    doc[0].insert_text((141, TOTAL_AT), "141,00", fontsize=10)
    assert _found(doc, tmp_path) == []


def test_the_border_of_a_table_is_not_a_1(tmp_path, tesseract):
    """A vertical line against the amount: "|85 025,02" read as 185 025,02. A real 1 drawn there is seen."""
    def page_with(mark):
        doc = _doc(*INVOICE, "Total TTC")
        doc[0].insert_text((300, TOTAL_AT), "85 025,02", fontsize=10)
        mark(doc[0])
        return doc
    border = page_with(lambda page: page.draw_line((298.4, TOTAL_AT - 14), (298.4, TOTAL_AT + 6), width=0.8))
    assert _found(border, tmp_path) == []
    drawn = page_with(lambda page: page.insert_image(fitz.Rect(294, TOTAL_AT - 9, 300, TOTAL_AT + 1),
                                                     stream=_picture_of_a_1()))
    assert _found(drawn, tmp_path) == [("seen", "185 025,02")]


def test_a_font_that_numbers_its_letters_its_own_way(tmp_path, tesseract):
    """The digits of the total have no usable text: honest programs do that, nothing to compare."""
    doc = _doc(*INVOICE, "Total TTC")
    doc[0].insert_text((300, TOTAL_AT), "7 400,00", fontname="cour", fontsize=10)
    font = next(xref for xref, *_, name, _ in doc[0].get_fonts() if name == "cour")
    table = doc.get_new_xref()
    doc.update_object(table, "<<>>")
    doc.update_stream(table, b"/CIDInit /ProcSet findresource begin begincmap 1 begincodespacerange <00> <FF> "
                             b"endcodespacerange 1 beginbfrange <30> <39> <E030> endbfrange endcmap end")
    doc.xref_set_key(font, "ToUnicode", f"{table} 0 R")
    assert "\ue037" in doc.reload_page(doc[0]).get_text()
    assert _found(doc, tmp_path) == []


@pytest.mark.parametrize("under, footer", [
    (False, ""),                                    # invisible text over the picture
    (True, ""),                                     # text drawn as usual, then covered by the picture
    (False, "Copie transmise par courriel"),        # a visible line added to the scan
])
@pytest.mark.parametrize("seen, written, found", [
    ("Total TTC 7 400,00", "Total TTC 7 §00,00", []),               # the scanner did not know the 4
    (f"Total TTC IBAN {IBAN}", f"Total TTC IBAN {OTHER_IBAN}", [("seen", IBAN)]),   # both valid: no mistake of a scanner
])
def test_a_scan_with_the_text_of_its_scanner(tmp_path, tesseract, seen, written, found, under, footer):
    paper = _doc(*INVOICE, seen)
    with fitz.open() as doc:
        page = doc.new_page(width=paper[0].rect.width, height=paper[0].rect.height)
        picture = paper[0].get_pixmap(dpi=200).tobytes("png")
        if not under:
            page.insert_image(page.rect, stream=picture)
        for i, line in enumerate((*INVOICE, written)):
            page.insert_text((50, 60 + 20 * i), line, fontsize=10, render_mode=0 if under else 3)
        if under:
            page.insert_image(page.rect, stream=picture)
        if footer:
            page.insert_text((50, 800), footer, fontsize=8)
        assert _found(doc, tmp_path) == found


def test_without_tesseract_the_other_check_still_runs(tmp_path, monkeypatch):
    import pytesseract
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("timeout")))
    doc = _doc(*INVOICE, "Total TTC 900,00")
    doc[0].insert_text((50, 400), "Total TTC 700,00", oc=doc.add_ocg("Ancien", on=False))
    path = tmp_path / "file.pdf"
    path.write_bytes(doc.tobytes())
    result = analyze_readings(SimpleNamespace(file_path=str(path)))
    assert [flag.details["kind"] for flag in result.flags] == ["kept"] and result.confidence < 1


# --- kept in the file, not shown ----------------------------------------------

@pytest.mark.parametrize("hidden, found", [
    ("Total TTC 700,00", [("kept", "700,00")]),     # the page says 900,00
    ("700,00", [("kept", "700,00")]),
    (f"IBAN {OTHER_IBAN}", [("kept", OTHER_IBAN)]),
    ("Total TTC 900,00", []),                       # the same, in another language's layer
    ("Merci de votre confiance", []),
    # 6500 has the check digits of an IBAN, by chance
    ("Tarif revendeur de la chaise pliante en bois pour le jardin et la terrasse 65,00", []),
])
def test_a_value_in_a_layer_switched_off(tmp_path, hidden, found):
    doc = _doc("Facture F-7", "Total TTC 900,00", f"IBAN {IBAN}")
    doc[0].insert_text((50, 300), hidden, oc=doc.add_ocg("Ancien", on=False))
    assert _found(doc, tmp_path) == found


def test_another_price_list_in_a_hidden_layer(tmp_path):
    """The prices for resellers, all of them: another edition, not an amount somebody replaced."""
    doc = _doc()
    page, layer = doc[0], doc.add_ocg("Revendeurs", on=False)
    for i in range(6):
        page.insert_text((50, 100 + 20 * i), f"Chaise modèle {'ABCDEF'[i]} {90 + i},00")
        page.insert_text((300, 100 + 20 * i), f"Chaise modèle {'ABCDEF'[i]} {70 + i},00", oc=layer)
    assert _found(doc, tmp_path) == []


def test_a_block_left_by_an_extracted_page(tmp_path):
    """The next page of a longer file, taken out: its drawing stays in the file, honestly."""
    doc = _doc("Facture F-7", "Total TTC 900,00")
    doc[0].show_pdf_page(doc[0].rect, _doc("Total TTC 700,00"))
    for xref in doc[0].get_contents():
        doc.update_stream(xref, re.sub(rb"/fzFrm\d+ Do", b"", doc.xref_stream(xref)))
    assert _found(doc, tmp_path) == []
