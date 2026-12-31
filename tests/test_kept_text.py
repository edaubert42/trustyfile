"""A text the file keeps out of sight, that the page contradicts (src/modules/structure/kept_text.py)."""

import time
from itertools import product

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.kept_text import check_kept_text
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

LINES = ["ATELIER NOVALIS SAS - SIRET 732 829 320 00074 - TVA FR44732829320", "Facture N° FA-2026-1042", "Client : Horizon Conseil SARL", "69003 Lyon",
         "Acompte 1 200,00 EUR", "Total HT : 2 000,00 EUR", "TVA (20 %) : 400,00 EUR", "Total TTC : 2 400,00 EUR"]
XMP = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>{}</rdf:RDF></x:xmpmeta>'


def _file(tmp_path, change=None, lines=LINES) -> str:
    doc = fitz.open()
    page = doc.new_page()
    for row, line in enumerate(lines):
        page.insert_text((60, 80 + 20 * row), line)
    doc.set_metadata({"producer": "PyMuPDF", "title": "Facture", "creationDate": "D:20261015103000Z"})
    if change:
        change(doc, page)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _found(path) -> list[tuple[str, str]]:
    return [(f.details["place"], f.details["text"]) for f in check_kept_text(path)]


def _object(doc, source, stream=None) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, source)
    if stream is not None:
        doc.update_stream(xref, stream)
    return xref


def _drawn(extra: bytes):
    def change(doc, page):
        page.clean_contents()
        xref = page.get_contents()[0]
        doc.update_stream(xref, doc.xref_stream(xref) + b"\n" + extra)
    return change


def _spoken(text, more=""):
    def change(doc, page):
        root = _object(doc, "<</Type/StructTreeRoot>>")
        item = _object(doc, f"<</S/P/P {root} 0 R/ActualText{fitz.get_pdf_str(text)}{more}>>")
        doc.xref_set_key(root, "K", f"{item} 0 R")
        doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", f"{root} 0 R")
    return change


def _property(name, value):
    def change(doc, page):
        info = int(doc.xref_get_key(-1, "Info")[1].split()[0])
        doc.xref_set_key(info, name, fitz.get_pdf_str(value))
    return change


def _apart(name, value):
    def change(doc, page):
        info = int(doc.xref_get_key(-1, "Info")[1].split()[0])
        doc.xref_set_key(info, name, f"{_object(doc, fitz.get_pdf_str(value))} 0 R")
    return change


def _xmp(xml):
    return lambda doc, page: doc.set_xml_metadata(XMP.format(xml))


def _xfa(fields, part="datasets", listed=True, encoding="utf-8"):
    def change(doc, page):
        data = _object(doc, "<<>>", f"<xfa:{part}><xfa:data>{fields}</xfa:data></xfa:{part}>".encode(encoding))
        parts = f"[({part}) {data} 0 R]" if listed else f"{data} 0 R"
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[]/XFA {parts}>>")
    return change


def _earlier(title, current="Facture"):
    def change(doc, page):
        _object(doc, "<</Type/Metadata/Subtype/XML>>",
                XMP.format(f"<dc:title><rdf:Alt><rdf:li>{title}</rdf:li></rdf:Alt></dc:title>").encode())
        doc.set_metadata({"producer": "PyMuPDF", "title": current})
    return change


@pytest.mark.parametrize("change, place, text", [
    (_drawn(b"% BT /helv 10 Tf (Dupont Renovation SARL) Tj ET"), "drawing", "Dupont Renovation SARL"),
    (_drawn(b"q % (Total 800,00) Tj\nQ"), "drawing", "Total 800,00"),
    (_drawn(b"%BT\r%[(Dup) -20 (ont)] TJ\r%ET"), "drawing", "Dupont"),
    (_drawn(b"% BT <00120034> Tj ET"), "drawing", ""),
    (_drawn(b"% BT (400,00) Tj (00,00 EUR) Tj (69 003) Tj (42 400,00) Tj ET"), "drawing", "42 400,00"),
    (_drawn(b"% BT (\\(12 000,00) Tj ET"), "drawing", "(12 000,00"),
    (_spoken("Client : Dupont, 21000 Dijon"), "screen reader text", "Client : Dupont, 21000 Dijon"),
    (_spoken("Total TTC : 1 400,00 EUR"), "screen reader text", "Total TTC : 1 400,00 EUR"),
    (_property("MontantTTC", "1200.00"), "property", "Montant TTC 1200.00"),
    (_property("Net_a_payer", "1 300,00 EUR"), "property", "Net a payer 1 300,00 EUR"),
    (_apart("MontantTTC", "1200.00"), "property", "Montant TTC 1200.00"),
    (_xmp("<pdfx:MontantTTC>1200</pdfx:MontantTTC>"), "property", "Montant TTC 1200"),
    (_xmp('<rdf:Description pdfx:MontantTTC="1200"/>'), "property", "Montant TTC 1200"),
    (_xfa("<TotalTTC><![CDATA[1200.00]]></TotalTTC>"), "form data", "Total TTC 1200.00"),
    (_xfa("<TotalTTC>1200.00</TotalTTC>", encoding="utf-16"), "form data", "Total TTC 1200.00"),
    (_xfa("<facture><total>780.00000000</total></facture>"), "form data", "total 780.00000000"),
    (_xfa("<NetAPayer>780.00</NetAPayer>", listed=False), "form data", "Net A Payer 780.00"),
    (_xfa("<NetAPayer>780.00</NetAPayer><NetAPayer>780.00</NetAPayer>"), "form data", "Net A Payer 780.00"),
    (_earlier("Facture FA-2026-0987 - Dupont"), "earlier title", "Facture FA-2026-0987 - Dupont"),
], ids=["comment", "comment after an instruction", "comment on several lines", "comment in glyph numbers",
        "comment, digit removed", "comment, digit added",
        "screen reader, address", "screen reader, total", "property", "property with underscores",
        "property in its own object", "XMP property", "XMP attribute", "CDATA", "UTF-16", "form data", "form data in one stream", "repeated field, unprinted total", "earlier title"])
def test_other_text_is_found(tmp_path, change, place, text):
    assert _found(_file(tmp_path, change)) == [(place, text)]


@pytest.mark.parametrize("change", [
    None,
    _drawn(b"% made by hand, see Tj in the PDF reference"),
    _drawn(b"% BT (Horizon Conseil) Tj ET"),
    _drawn(b"% BT (Prix : 2 400,00 \x80) Tj ET\nBT /helv 9 Tf (Prix : 2 400,00 \x80) Tj ET"),
    _drawn(b"BT /helv 1 Tf (Remise 10 % \\(promo\\) Tj) Tj ET"),
    _drawn(b"q BI /W 2 /H 2 /BPC 8 /CS /G ID % (Total 800,00) Tj EI Q"),
    _spoken("Client : Horizon Conseil SARL, 69003 Lyon"),
    _spoken("Total TTC : 2400.00"),
    _spoken("NOVALIS depuis 1987", "/K 0"),
    _property("MontantTTC", "2400.00"),
    _property("NetAPayer", "1200.00"),
    _property("MontantTTC", "0.00"),
    _property("MontantTTC", "a calculer"),
    _property("MontantHT", "1999.00"),
    _property("Total", "2000.00"),
    _property("Version", "1200.00"),
    _xfa("<total>2400.00000000</total><ligne>77.00</ligne>"),
    _xfa("<total>780.00</total>", part="template"),
    _xfa("<ligne><total>780.00</total></ligne><ligne><total>420.00</total></ligne>"),
    _property("Total", "37"),
    _earlier("Facture FA-2026-1042"),
    _earlier("Microsoft Word - modele 2024.docx"),
    _earlier("Facture FA-2026-0987", current="Facture FA-2026-0987 bis"),
], ids=["nothing kept", "remark", "comment that repeats the page", "comment with a euro sign", "percent in a text", "percent in an image",
        "same address", "same total", "outlined logo", "property, same total", "property, what is left to pay", "property, zero",
        "property, no number", "property, net", "property, bare total that is the net", "property, no total",
        "form data, same total", "form template", "form data, line totals", "property, number of articles", "title, same number", "title, no number",
        "title still in use"])
def test_silent(tmp_path, change):
    assert _found(_file(tmp_path, change)) == []


DEPOSIT = LINES[:4] + ["Acompte verse : 1 200,00 EUR", "Net a payer : 1 200,00 EUR"]


@pytest.mark.parametrize("lines, value", [
    (DEPOSIT + ["Total HT", "TVA", "TTC", "2 000,00", "400,00", "2 400,00"], "2400.00"),
    (DEPOSIT + ["TTC : 2 400,00 EUR"], "2400.00"),
    (DEPOSIT + ["Total TTC : 2 400 EUR"], "2400.00"),
    (LINES[:4] + ["Total TTC : 1'200.50 CHF"], "1200.50"),
    (LINES[:4] + ["Total TTC : -1 200,50 EUR"], "1200.5"),
    (LINES[:4] + ["Total TTC : 1.200,50 EUR"], "1,200.50"),
], ids=["deposit, table", "deposit, TTC alone", "deposit, no cents", "Swiss amount", "credit note", "German amount"])
def test_total_printed_another_way(tmp_path, lines, value):
    assert _found(_file(tmp_path, _property("MontantTTC", value), lines)) == []


@pytest.mark.parametrize("amounts", [("1 800,00", "600,00"), ("1 200,00", "1 200,00")],
                         ids=["different lines", "equal lines"])
def test_line_fields_named_like_the_total(tmp_path, amounts):
    lines = LINES[:4] + [f"Prestation {amount} EUR" for amount in amounts] + LINES[5:]
    fields = "".join(f"<ligne><MontantTTC>{amount}</MontantTTC></ligne>" for amount in amounts)
    assert _found(_file(tmp_path, _xfa(fields), lines)) == []


@pytest.mark.parametrize("change", [
    _property("MontantTTCAcompte", "1200.00"),
    _property("AcompteMontantTTC", "720.00"),
    _property("TotalTTC_TVA", "400.00"),
    _property("Total_1", "780.00"),
    _xfa("<MontantTTC_1>1 800,00</MontantTTC_1><MontantTTC_2>600,00</MontantTTC_2>"),
    _xfa("<TotalTTC1>1 800,00</TotalTTC1><TotalTTC2>600,00</TotalTTC2>"),
], ids=["deposit", "deposit first, unprinted", "VAT", "numbered total", "numbered lines", "numbered lines, no separator"])
def test_field_that_names_more_than_the_total(tmp_path, change):
    assert _found(_file(tmp_path, change)) == []


@pytest.mark.parametrize("name, text", [
    ("InvoiceTotalAmountDue", "Invoice Total Amount Due 1300.00"),
    ("MontantTotalTTC_EUR", "Montant Total TTC EUR 1300.00"),
    ("TotalInclVAT", "Total Incl VAT 1300.00"),
    ("Gesamtbetrag", "Gesamtbetrag 1300.00"),
])
def test_other_names_of_the_total(tmp_path, name, text):
    assert _found(_file(tmp_path, _property(name, "1300.00"))) == [("property", text)]


def test_left_to_pay_with_tax_is_not_the_total(tmp_path):
    lines = LINES + ["Net a payer : 1 200,00 EUR"]
    assert _found(_file(tmp_path, _property("NetAPayerTTC", "1200.00"), lines)) == []


@pytest.mark.parametrize("title", [
    "Microsoft Word - FA-2026-0987.docx", "Facture_FA-2026-0987.pdf", "FA-2026-0987_v2.pdf", "facture (FA-2026-0987)",
])
def test_earlier_title_is_a_file_name(tmp_path, title):
    assert _found(_file(tmp_path, _earlier(title))) == [("earlier title", title)]


@pytest.mark.parametrize("title, found", [
    ("Modele facture 2024", False), ("Facture_2019.docx", False), ("Facture 1041", True), ("Lot 21041", False),
    ("Facture 1041-3", False), ("Le 15-10-1041", False),
])
def test_short_invoice_number(tmp_path, title, found):
    """A year has the shape of a four-digit invoice number."""
    lines = ["Facture N° 1042"] + LINES[2:]
    assert bool(_found(_file(tmp_path, _earlier(title), lines))) == found


def test_scan_date_is_not_an_invoice_number(tmp_path):
    lines = ["Facture N° 20261042"] + LINES[2:]
    assert _found(_file(tmp_path, _earlier("Scan 20261015"), lines)) == []
    assert _found(_file(tmp_path, _earlier("Facture 20260987"), lines)) == [("earlier title", "Facture 20260987")]


def test_page_without_a_total_says_nothing(tmp_path):
    """One page taken out of a longer invoice keeps its properties, not its total."""
    assert _found(_file(tmp_path, _property("MontantTTC", "1200.00"), LINES[:5])) == []


def test_scan_says_nothing(tmp_path):
    assert _found(_file(tmp_path, _spoken("Total 1 400,00"), lines=[])) == []


@pytest.mark.parametrize("change", [
    _drawn(b"%" * 2_000_000 + b"T"),
    _drawn(b"% (" * 300_000 + b"Tj"),
    _drawn(b"%T" + b"\n" * 2_000_000),
    _drawn(b"%" + b"(a)" * 300_000 + b"T"),
    _xfa("<total>2400.00</total>" * 200_000),
    _xfa("".join(f"<TotalTTC{n}>2400.00</TotalTTC{n}>" for n in range(100_000))),
    # Thousands of names that all say "Total TTC".
    _xfa("".join(f"<TotalTTC{end}>2400.00</TotalTTC{end}>" for end in map("".join, product("_-.", repeat=9)))),
    _xfa("<a" * 500_000),
    _xfa("<total>1" * 200_000),
    _earlier("<dc:title>" * 100_000),
], ids=["percents", "open texts", "empty lines", "texts never drawn", "same total", "many totals", "many names of the total", "open tags", "open totals", "open titles"])
def test_hostile_files_do_not_block(tmp_path, change):
    path = _file(tmp_path, change)
    start = time.perf_counter()
    check_kept_text(path)
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("content", [b"", b"%PDF-1.7\nnothing"])
def test_broken_file(tmp_path, content):
    (tmp_path / "file.pdf").write_bytes(content)
    assert check_kept_text(str(tmp_path / "file.pdf")) == []


def test_document_is_to_check(tmp_path):
    """A file written by PyMuPDF is never GENUINE: only the score can show the drop."""
    clean = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path))
    result = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, _property("MontantTTC", "1200.00")))
    assert result.band == "REVIEW"
    assert result.trust_score < clean.trust_score


@pytest.mark.parametrize("change", [_drawn(b"% <0012> Tj"), _spoken("21000 Dijon"), _xfa("<total>780.00</total>"),
                                    _property("MontantTTC", "1200.00"), _earlier("Facture FA-2026-0987")],
                         ids=["drawing", "screen reader", "form", "property", "title"])
def test_sentences(tmp_path, change):
    flag, = check_kept_text(_file(tmp_path, change))
    for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
        sentence = templates[flag.code](flag)
        assert flag.details["text"] in sentence and "None" not in sentence
