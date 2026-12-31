"""The sums of an invoice printed side by side, under their titles (issue #403)."""
import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.arithmetic import analyze_arithmetic
from src.modules.invoice.columns import check_columns
from src.modules.shared.page_rows import Cell

TOTALS = "ARITH_VISIBLE_TOTALS_MISMATCH"
WIDTH = 60


def _code(*rows):
    """Each row: its columns separated by "|", every column 100 points wide."""
    page = [[Cell(text.strip(), 100.0 * i, 100.0 * i + WIDTH) for i, text in enumerate(row.split("|")) if text.strip()]
            for row in rows]
    flag = check_columns([page])
    return flag and flag.code


# The titles, the honest row, the same row with one figure changed.
@pytest.mark.parametrize("titles, honest, forged", [
    (["Total HT | TVA | Total TTC"], "1 000,00 € | 200,00 € | 1 200,00 €", "1 000,00 € | 200,00 € | 4 200,00 €"),
    (["Total HT | TVA | Total TTC"], "1 000,00 | 200,00 | 1 200,00", "3 000,00 | 200,00 | 1 200,00"),
    (["Total HT | TVA | Total TTC"], "-1 000,00 | -200,00 | -1 200,00", "-1 000,00 | -200,00 | -4 200,00"),
    (["Subtotal | Tax | Total"], "1,000.00 | 200.00 | 1,200.00", "1,000.00 | 200.00 | 1,700.00"),
    (["Montant | Montant | Montant", "HT | TVA | TTC"], "50,00 | 10,00 | 60,00", "50,00 | 10,00 | 90,00"),
    (["| Montant / Taux", "Total HT | | Total TTC", "| TVA"], "50,00 | 10,00 | 60,00", "50,00 | 10,00 | 90,00"),
    (["Total HT | TVA 20 % | TVA 10 % | Total TTC"], "200,00 | 20,00 | 10,00 | 230,00", "200,00 | 20,00 | 10,00 | 740,00"),
    (["Base HT | Taux TVA | Montant TVA | Total TTC"], "200,00 | 20,00 | 40,00 | 240,00", "200,00 | 20,00 | 40,00 | 740,00"),
    (["Total HT | TVA | TVA | Total TTC"], "200,00 | 20 % | 40,00 | 240,00", "200,00 | 20 % | 40,00 | 740,00"),
    (["Base TVA | Taux | Montant TVA | Total HT | Total TVA | Total TTC"],
     "100,00 | 20,00 | 20,00 | 300,00 | 40,00 | 340,00", "100,00 | 20,00 | 20,00 | 300,00 | 40,00 | 740,00"),
    (["Total HT | TVA | Total TTC"], "100,00 | 20,00 | -120,00", "100,00 | 20,00 | -170,00"),      # a credit note
    (["Total HT | TVA | Total TTC"], "1 000,00 | 200,00 | 1 200,00", "1 000,00 | 200,00 | 1 000,00"),
    (["Total HT | TVA | Total TTC"], "1 000,00 | 20,00 | 1 200,00", "1 000,00 | 20,00 | 1 208,00"),      # 20 %
    (["Total HT | TVA | Total TTC"], "102 € | 20 € | 123 €", "102 € | 20 € | 423 €"),      # no cents: 1 € of rounding
    (["Netto | MwSt. | Brutto"], "300,00 | 57,00 | 357,00", "300,00 | 57,00 | 657,00"),
    (["Base imponible | IVA | Total factura"], "2.960,00 | 621,60 | 3.581,60", "2.960,00 | 621,60 | 7.581,60"),
])
def test_one_figure_was_changed(titles, honest, forged):
    assert _code(*titles, honest) is None
    assert _code(*titles, forged) == TOTALS


# Honest pages whose three figures do not simply add up.
@pytest.mark.parametrize("rows", [
    ["Total HT | Remise | TVA | Total TTC", "100,00 | 10,00 | 18,00 | 108,00"],
    ["Montant HT | Remise | TVA | Total TTC", "100,00 | 10 % | 18,00 | 108,00"],
    ["Total HT | Port HT | TVA | Total TTC", "100,00 | 10,00 | 22,00 | 132,00"],
    ["Total HT | TVA | Total TTC", "100,00 | 20,00 | 90,00", "| Acompte versé | 30,00"],
    ["Montant HT | TVA | Montant TTC", "100,00 | 10,00 | 112,00", "| | | Taxe de séjour 2,00"],
    ["Total HT | TVA | Total TTC", "150,00 | 20,00 | 180,00"],                       # the rate, without its "%"
    ["Qté | HT | TVA | TTC", "3 | 50,00 | 20,00 | 180,00"],
    ["Qté | HT | TVA | Total TTC", "3 h | 50,00 | 10,00 | 180,00"],
    ["Qté | HT | TVA | Total TTC", "x3 | 50,00 | 10,00 | 180,00"],
    ["Qté | HT | TVA | Total TTC", "1 500 | 0,50 | 0,10 | 900,00"],
    ["Qté | HT | TVA | Total TTC", "3 | 50,00 | 10,00 | 180,00"],                    # the net and the VAT of one article
    ["Qté | Montant HT | TVA | Montant TTC", "50 | 100,50 | 20,10 | 120,50"],        # 2,41 with VAT, times 50
    ["Total HT | TVA | Total TTC", "100,00 | 20,00 | 100,00", "Autoliquidation de la TVA"],      # owed by the customer
    ["Sous-total | TVA | Total TTC", "120,00 | 20,00 | 120,00"],                     # the VAT is in both
    ["Total HT | TVA | Total TTC", "100,00 | 20,00 | 170,00", "Solde antérieur | | | 50,00"],      # any name will do
    ["Base HT | TVA | Total TTC", "100,00 | 20,00 | 170,00", "50,00 | Exonéré |"],
    ["Total HT CHF | TVA CHF | Total TTC CHF", "100,00 | 8,12 | 108,10"],
    ["Total HT EUR | TVA EUR | Total TTC USD", "100,00 | 20,00 | 130,00"],
    ["Base HT | TVA | Total TTC", "100,00 | 20,00 | 340,00", "200,00 | 20,00 |"],    # the total of the two rates
    ["Total HT | TVA | Total TTC", "100,00 | 20,00 | 120,00", "40,00 | 40,00 | 40,00"],      # three payments
    ["Total HT | TVA | Total TTC", "Mode | Date | Montant", "100,00 | 20,00 | 40,00"],       # another table
    ["P.U. HT | TVA | Total TTC", "100,00 | 20,00 | 500,00"],                        # an unknown title
    ["Netto | MwSt. | Versand | Brutto", "300,00 | 57,00 | 4,50 | 361,50"],
    ["Menge | Netto | MwSt. | Brutto", "3 | 50,00 | 19,00 | 178,50"],                # the rate, without its "%"
])
def test_honest_pages_are_silent(rows):
    assert _code(*rows) is None


def test_several_rows():
    titles, right, other = "Montant HT | TVA | Montant TTC", "100,00 | 20,00 | 120,00", "50,00 | 10,00 | 60,00"
    assert _code(titles, right, other, "150,00 | 30,00 | 180,00") is None
    assert _code(titles, right, other, "150,00 | 30,00 | 980,00") == TOTALS
    assert _code(titles, "100,00 | 20,00 | 77,00", "50,00 | 10,00 | 12,00") is None          # none right: misread


def test_rows_rounded_to_the_euro():
    titles, rows = "Total HT | TVA | Total TTC", ["102 € | 20 € | 123 €"] * 3
    assert _code(titles, *rows, "306 € | 60 € | 369 €") is None
    assert _code(titles, *rows, "306 € | 60 € | 400 €") == TOTALS


def test_an_endless_number_does_not_hide_the_total():
    assert _code("Total HT | TVA | Total TTC", "100,00 | 20,00 | 170,00 | " + "1" * 20_000) == TOTALS


def _pdf(tmp_path, gross, scan=False):
    doc = fitz.open()
    page = doc.new_page()
    if scan:
        pixmap = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 60, 80))
        pixmap.clear_with(255)
        page.insert_image(page.rect, pixmap=pixmap)
    page.insert_text((45, 80), "ATELIER NOVALIS SAS - Facture FA-2026-1042 du 15/10/2026", fontsize=9)
    for y, row in ((200, ("Total HT", "TVA 20 %", "Total TTC")), (220, ("1 000,00 EUR", "200,00 EUR", gross))):
        for x, text in zip((240, 340, 440), row):
            page.insert_text((x, y), text, fontsize=9)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return str(path)


def test_the_whole_analysis(tmp_path):
    assert analyze_arithmetic(extract_pdf_data(_pdf(tmp_path, "1 200,00 EUR"))).flags == []
    assert analyze_arithmetic(extract_pdf_data(_pdf(tmp_path, "1 208,00 EUR", scan=True))).flags == []      # OCR
    path = _pdf(tmp_path, "4 200,00 EUR")
    flag, = analyze_arithmetic(extract_pdf_data(path)).flags
    assert (flag.code, flag.details["expected"]) == (TOTALS, 1200.0)
    assert TrustyFileAnalyzer().analyze(path).band == "REVIEW"


def test_a_hostile_page_is_read_fast():
    titles = "Total HT | TVA | Total TTC"
    wrong = [f"{i},00 | 20,00 | 9 000,00" for i in range(200, 700)]
    start = time.process_time()
    assert _code(titles, "100,00 | 20,00 | 120,00", *wrong, *[f"Frais {i} | {i},17" for i in range(500)]) is None
    assert _code(*["Total HT | TVA | Total TTC | " + "x | " * 300] * 50) is None
    assert time.process_time() - start < 3
