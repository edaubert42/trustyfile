"""The sums printed on an invoice without e-invoice XML (issue #129)."""
import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.arithmetic import analyze_arithmetic
from src.modules.invoice_sums import check_rows, read_row
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

TOTALS, RATE, LINES = (f"ARITH_VISIBLE_{name}_MISMATCH" for name in ("TOTALS", "VAT_RATE", "LINES"))

HEAD = ["ATELIER NOVALIS SAS   TVA intracommunautaire : FR03552081317", "Facture FA-2026-1042 du 15/10/2026",
        "Désignation   Qté   P.U. HT   Montant HT"]
ITEMS = ["Conseil octobre 2026   3   200,00 EUR   600,00 EUR", "Support   2   200,00 EUR   400,00 EUR"]
NET, VAT, GROSS = "Total HT :   1 000,00 EUR", "TVA (20 %) :   200,00 EUR", "Total TTC :   1 200,00 EUR"
FOOT = ["En cas de retard, indemnité forfaitaire pour frais de recouvrement de 40,00 €"]


def _code(*before, items=ITEMS, net=NET, vat=VAT, gross=GROSS, between=(), after=()):
    flag = check_rows([*HEAD, *before, *items, net, *between, vat, gross, *after, *FOOT])
    return flag and flag.code


def test_invoice_that_adds_up():
    assert _code() is None


@pytest.mark.parametrize("change, code", [
    ({"gross": "Total TTC :   4 200,00 EUR"}, TOTALS),
    ({"net": "Total HT :   3 000,00 EUR"}, TOTALS),                     # breaks all three sums: one flag
    ({"vat": "TVA (20 %) :   450,00 EUR", "gross": "Total TTC :   1 450,00 EUR"}, RATE),
    ({"vat": "TVA (20 %) :   150,00 EUR", "gross": "Total TTC :   1 150,00 EUR"}, RATE),
    ({"net": "Total HT :   3 000,00 EUR", "gross": "Total TTC :   3 200,00 EUR"}, LINES),
    ({"net": "Total HT :   3 000,00 EUR", "vat": "TVA (20 %) :   600,00 EUR",
      "gross": "Total TTC :   3 600,00 EUR"}, LINES),
])
def test_one_figure_was_changed(change, code):
    assert _code(**change) == code


@pytest.mark.parametrize("net, vat, gross", [
    ("Montant H.T.   1 000,00 €", "Montant TVA 20,00 %   200,00 €", "Total facture T.T.C.   9 200,00 €"),
    ("Total hors taxes 1.000,00", "TVA à 20% 200,00", "Total 9.200,00"),
    ("Subtotal   €1,000.00", "VAT (20%)   €200.00", "Total   €9,200.00"),
    ("Total excl. VAT   1,000.00 EUR", "VAT 20%   200.00 EUR", "Total incl. VAT   9,200.00 EUR"),
    ("Total HT   CHF 1 000,00", "TVA 20 %   CHF 200,00", "Total TTC   CHF 1 200,10"),
    ("RIB FR76 3000   Total HT   1 000,00", "Banque du Test   TVA 20 %   200,00", "BIC TESTFRPP   Total TTC   9 200,00"),
])
def test_other_layouts_are_read(net, vat, gross):
    assert _code(net=net, vat=vat, gross=gross) == TOTALS


# Honest invoices whose visible sums do not follow the simple rule, or that we cannot read.
@pytest.mark.parametrize("change", [
    {"between": ["Frais de port   15,00 EUR"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Éco-participation   2,00 EUR"], "gross": "Total TTC   1 202,00 EUR"},
    {"between": ["Shipping   15.00"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   15 €"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   12,5 €"], "gross": "Total TTC   1 212,50 EUR"},
    {"between": ["Frais de port   15.- CHF"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   €15"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Éco-participation   2"], "gross": "Total TTC   1 202,00 EUR"},
    {"between": ["Rabais commercial 10 %"], "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"},
    {"after": ["Acompte versé   -300,00", "Net à payer   900,00"]},
    {"between": ["Frais de port   15 €"], "gross": "Total TTC   1 215,00 EUR"},             # no cents
    {"between": ["Frais de port   15"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Remise 10 %"], "gross": "Total TTC   1 080,00 EUR"},                     # no amount
    {"after": ["Net à payer   900,00"]},                    # a deposit that is not printed
    {"gross": "Net à payer TTC   900,00"},
    {"vat": "Acompte versé : 300,00 EUR", "gross": "Net à payer   700,00 EUR"},
    {"net": "Total HT   1 000,00", "between": ["Remise 10 %   100,00", "Total net HT   900,00"],
     "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"},
    {"between": ["TVA 5,5 %   11,00"], "gross": "Total TTC   1 211,00 EUR"},                # two rates
    {"between": ["TVA 10 % sur 50,00 : 5,00"], "gross": "Total TTC   1 205,00 EUR"},
    {"vat": "TVA 20 %   100,00", "gross": "Total TTC   1 100,00", "after": ["Base taxable   500,00"]},
    {"vat": "TVA 20 %   100,00", "gross": "Total TTC   1 100,00", "after": ["Formation exonérée de TVA"]},
    {"vat": "TVA 20 %   0,00", "gross": "Total TTC   1 000,00"},                            # reverse charge
    {"vat": "TVA 20 %   120,00", "gross": "Total TTC   1 120,00"},                          # VAT on one line only
    {"items": ["Conseil et déplacements"], "vat": "TVA 20 %   120,00", "gross": "Total TTC   1 120,00"},
    {"net": "Total HT   CHF 1 000,02", "gross": "Total TTC   CHF 1 200,05"},                # 5 centimes
    {"vat": "TVA 20 %   200,01", "gross": "Total TTC   1 200,01"},                          # rounded line by line
    {"net": "Total HT   1 000,00   1 000,00"},
    {"net": "Total HT : -1 000,00", "vat": "TVA 20 % : -200,00", "gross": "Total TTC : -1 200,00"},
])
def test_totals_with_something_else_are_silent(change):
    assert _code(**change) is None


@pytest.mark.parametrize("place", ["between", "after"])
def test_charge_of_zero_explains_nothing(place):
    row = ["Frais de port   0,00 EUR"]
    assert _code(**{place: row}) is None
    assert _code(**{place: row, "gross": "Total TTC :   4 200,00 EUR"}) == TOTALS


BIG = {"net": "Total HT   3 000,00", "vat": "TVA 20 %   600,00", "gross": "Total TTC   3 600,00"}


@pytest.mark.parametrize("items", [
    [*ITEMS, "Forfait installation   2 000,00"],                        # no quantity
    [*ITEMS, "Forfait installation   2000"],                            # nor cents
    ["Forfait installation   2000", *ITEMS],
    ["Forfait installation   2 000 €", *ITEMS],
    [*ITEMS, "Audit   2   1000   2000"],
    ["Conseil   5   1 000,00   5 000,00", "Remise 40 %"],
    [*ITEMS, "Report   2 000,00"],                                      # carried over to the next page
    [*ITEMS, "Audit   10   250,00   2 000,00"],                         # 20 % off: not quantity x price
    ["Pack   1   3 000,00   3 000,00", "dont conseil   3   200,00   600,00"],
    ["Pack   1   3 000,00   3 000,00", "Option support   2   200,00   400,00"],
    ["Conseil   3   1 200,00   3 600,00"],                              # prices with VAT
    ["Relevé 1   3   333,33   999,99", "Relevé 2   3   333,33   999,99", "Relevé 3   3   333,34   1 000,02"],
])
def test_lines_that_are_not_the_whole_net_are_silent(items):
    assert _code(items=items, **BIG) is None


@pytest.mark.parametrize("row", ["Forfait installation   2000", "Forfait installation   2 000 €"])
def test_item_without_cents_above_the_lines_is_not_left_out(row):
    assert _code(items=[row, *ITEMS], **BIG) is None


@pytest.mark.parametrize("row", [
    "N° client   4521", "Numéro de facture   1042", "Invoice no.   1042", "Référence :   1042", "SIREN   552 081 317",
])
def test_identifier_does_not_hide_a_forged_net(row):
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]).code == LINES
    assert check_rows([row, *ITEMS, *BIG.values()]).code == LINES               # no column titles
    assert check_rows([*ITEMS, row, *BIG.values()]).code == LINES               # repeated on page 2


@pytest.mark.parametrize("row", [
    "Tél. 01 23 45 67 89", "Paris, le 15 octobre 2026", "Date : 15.10.2026", "Client   4521", "SIRET 552 081 317 00025",
])
def test_header_numbers_do_not_hide_a_forged_net(row):
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]).code == LINES


@pytest.mark.parametrize("row", [
    "Port   12,5 €", "Port   15.- CHF", "Port   CHF 15.-", "Remise   −200", "Vis   10   1,250 €   12,500 €",
    "Remise   -200", "Forfait   2000   20 %", "Forfait   2000 HT", "Forfait   2000,-", "Forfait   62,5",
    "Pompe réf. ABC   2000", "Forfait n° 3   2000", "Forfait client   2000", "Prestation octobre   2000", "Remise   2000",
])
def test_number_that_may_be_an_item_is_not_left_out(row):
    assert check_rows([*HEAD, row, *ITEMS, *BIG.values()]) is None
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]) is None              # a first, smaller table


def test_endless_rows_are_not_read():
    start = time.monotonic()
    for row in ("n°" * 20_000 + "x 5", "5 " * 20_000 + "x", "1 234" * 20_000, "1 234" * 90 + " x", "9" * 300, "9" * 400):
        read_row(row)
    assert time.monotonic() - start < 10         # 47 s when they were


@pytest.mark.parametrize("where", ["before", "after"])
def test_percentage_discount_silences_the_lines(where):
    change = {"net": "Total HT   900,00", "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"}
    assert _code(**change) == LINES
    rows = [*HEAD, *ITEMS, *change.values()]
    rows.insert(len(HEAD) if where == "before" else len(rows), "Remise 10 %")
    assert check_rows(rows) is None


def test_whole_amount_of_a_legal_notice_changes_nothing():
    assert _code("SAS au capital de 10 000 €", **BIG) == LINES


def test_invoice_with_xml_is_checked_too(tmp_path):
    path = _pdf(tmp_path, "Total TTC :   4 200,00 EUR")
    with fitz.open(path) as doc:
        doc.embfile_add("factur-x.xml", b"<CrossIndustryInvoice/>")
        doc.saveIncr()
    assert [flag.code for flag in analyze_arithmetic(extract_pdf_data(path)).flags] == [TOTALS]


@pytest.mark.parametrize("item", [
    "Support   2 h   200,00   20 %   400,00", "Support   2   200,00   400,00   20 %", "Support   2,00   200,00 €   400,00 €", "Kwh   1000   0,4000   400,00",
])
def test_lines_of_other_tables_are_read(item):
    assert _code(items=[ITEMS[0], item], **BIG) == LINES
    assert _code(items=[ITEMS[0], item]) is None


@pytest.mark.parametrize("net, vat, gross", [
    ("Total HT   CHF 1'000.00", "TVA 20 %   CHF 200.00", "Total TTC   CHF {}'200.00"),
    ("Subtotal   €1,000", "VAT (20%)   €200", "Total   €{},200"),
    ("Total HT   1.000 €", "TVA 20 %   200 €", "Total TTC   {}.200 €"),
])
def test_thousands_whatever_separates_them(net, vat, gross):
    items = ["Conseil   3   200,00   600,00", "Support   1,000   400,00   400,00"]
    assert _code(items=items, net=net, vat=vat, gross=gross.format(1)) is None
    assert _code(items=items, net=net, vat=vat, gross=gross.format(4)) == TOTALS


def test_whole_amounts_with_a_currency_are_read():
    assert _code(net="Total HT   1 000 €", vat="TVA 20 %   200 €", gross="Total TTC   4 200 €") == TOTALS
    assert _code(items=["Conseil   3   200 €   600 €", "Support   2   200 €   400 €"], **BIG) == LINES


def test_numbers_above_the_table_do_not_matter():
    assert _code("Date   Référence   Désignation   Qté   Prix   Montant", **BIG) == LINES
    assert check_rows(["Commande n° 1042", *HEAD, *ITEMS, *BIG.values()]).code == LINES


@pytest.mark.parametrize("rows", [
    [*ITEMS, NET, "TVA   200,00", GROSS, "30 % à la commande   360,00 €"],
    ["30 % à la commande   360,00 €", *ITEMS, NET, "TVA   200,00", GROSS],
    ["Acompte 30 % sur devis   1   1 000,00   1 000,00", NET, "TVA   200,00", GROSS],
    ["Travaux   1   1 000,00   100 %   1 000,00", NET, "TVA   200,00", GROSS],
    [*ITEMS, NET, "TVA   200,00", GROSS, "TVA acquittée sur les débits - Escompte : 0 %"],
    [*ITEMS, NET, "TVA   200,00", GROSS, "Solde de 70 % TVA incluse   840,00 €"],
    [*(f"{item}   0 %" for item in ITEMS), NET, "TVA   200,00", GROSS],
])
def test_percentage_that_is_no_vat_rate(rows):
    assert check_rows([*HEAD, *rows]) is None


def test_vat_added_to_an_exempt_invoice():
    assert _code(vat="TVA 0 %   200,00") == RATE


def test_rate_printed_on_the_lines_only():
    rows = [f"{item}   20 %" for item in ITEMS] + [NET, "TVA   400,00", "Total TTC   1 400,00"]
    assert check_rows([f"{HEAD[-1]}   TVA", *rows]).code == RATE
    assert check_rows([f"{HEAD[-1]}   Remise", *rows]) is None


@pytest.mark.parametrize("percent", ["0 %", "5 %", "100 %"])
def test_vat_column_of_the_summary_says_nothing_of_the_lines(percent):
    rows = [f"{item}   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    summary = ["Taux TVA   Base HT   Montant TVA", "20,00   1 000,00   200,00"]
    assert check_rows([*HEAD, *rows, *summary]) is None


@pytest.mark.parametrize("percent", ["0 %", "100 %"])
def test_percentage_too_low_or_too_high_for_vat(percent):
    rows = [f"{item}   20,00   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    assert check_rows([f"{HEAD[-1]}   TVA   Remise", *rows]) is None
    rows = [f"{item}   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    assert check_rows([f"{HEAD[-1]}   TVA   Remise", *rows]) is None


def test_second_rate_in_a_summary_under_the_totals():
    items = ["Conseil   3   200,00   600,00", "Livres   2   200,00   400,00"]
    rows = [*HEAD, *items, NET, "TVA   142,00", "Total TTC   1 142,00", "TVA 20 %   600,00   120,00"]
    assert check_rows([*rows, "5,5 %   400,00   22,00"]) is None


@pytest.mark.parametrize("book", ["Livre   1   €1,000   €1,000   5.5 %", "Livre   1   1000   1000   5.5 %", "Livre   1000   5.5 %"])
def test_rate_of_a_line_we_cannot_read_counts(book):
    """Two rates: 1 000 at 20 % and 1 000 at 5.5 %. Then VAT on the first line only."""
    items = ["Conseil   5   200,00   1 000,00   20 %"]
    sums = {"net": "Total HT   2 000,00", "vat": "TVA   255,00", "gross": "Total TTC   2 255,00"}
    assert _code(items=[*items, book], **sums) is None
    sums = {"net": "Total HT   2 000,00", "vat": "TVA 20 %   200,00", "gross": "Total TTC   2 200,00"}
    assert _code(items=[*items, book.removesuffix("   5.5 %")], **sums) is None


def test_support_is_not_shipping():
    """Whole words only: "support" holds "port"."""
    assert _code("Support technique inclus   0,00", gross="Total TTC :   4 200,00 EUR") == TOTALS
    assert _code("Port   10,00", gross="Total TTC :   4 200,00 EUR") is None


def _pdf(tmp_path, gross=GROSS, scan=False):
    doc = fitz.open()
    page = doc.new_page()
    if scan:
        pixmap = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 60, 80))
        pixmap.clear_with(255)
        page.insert_image(page.rect, pixmap=pixmap)
    for i, row in enumerate([*HEAD, *ITEMS, NET, VAT, gross, *FOOT]):
        for x, cell in zip((45, 300, 360, 460), row.split("   ")):
            page.insert_text((x, 80 + 22 * i), cell, fontsize=9)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return str(path)


def test_edited_total_leaves_genuine(tmp_path):
    path = _pdf(tmp_path, "Total TTC :   4 200,00 EUR")
    flag, = analyze_arithmetic(extract_pdf_data(path)).flags
    assert (flag.code, flag.severity) == (TOTALS, "critical")
    assert "4\u202f200,00" in SENTENCE_TEMPLATES_FR[TOTALS](flag) and "4,200.00" in SENTENCE_TEMPLATES[TOTALS](flag)
    assert TrustyFileAnalyzer().analyze(path).band == "REVIEW"


def test_honest_invoice_and_scan_are_silent(tmp_path):
    assert analyze_arithmetic(extract_pdf_data(_pdf(tmp_path))).flags == []
    scan = _pdf(tmp_path, "Total TTC :   1 208,00 EUR", scan=True)              # a 0 misread by an OCR
    assert analyze_arithmetic(extract_pdf_data(scan)).flags == []


def test_sentence_of_the_rate_and_lines():
    rate = check_rows(["Total HT 1 000,00", "TVA 5,5 % 200,00", "Total TTC 1 200,00"])
    assert "5,5 % de 1\u202f000,00 donne 55,00" in SENTENCE_TEMPLATES_FR[RATE](rate)
    lines = check_rows([*ITEMS, *BIG.values()])
    assert "1\u202f000,00" in SENTENCE_TEMPLATES_FR[LINES](lines)
