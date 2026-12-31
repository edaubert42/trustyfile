"""Payslips as payroll programs really print them (issue #345).

Some count with a point ("1 234.56"), some draw a bold word twice, some print the
withholding tax as a table row without "%". Every figure here is invented.
"""
import fitz
import pytest

from src.modules.shared.page_rows import visual_lines
from src.modules.payslip import analyze_payslip
from src.modules.payslip.reading import read_pas_line, with_decimal_comma
from tests.test_payslip import _FilePDF, _PDF

PAS = "Impôt sur le revenu prélevé à la source - PAS"


def _rows(before="1 870.00", base="2 000.00", rate="- 5.0000", tax="100.00", net="1 770.00"):
    """A table with a point for the cents: 2 000.00 x 5 % = 100.00, 1 870.00 - 100.00 = 1 770.00."""
    return [
        ("BULLETIN DE SALAIRE", "", "", ""),
        ("Salaire de base", "151.67", "16.4832", "2 500.00"),
        ("Salaire brut", "", "", "2 500.00"),
        ("CSG déduct. de l'impôt sur le revenu", "2 456.25", "2.9000", "71.23"),
        ("Total des cotisations et contributions", "", "", "600.00"),
        ("Net à payer avant impôt sur le revenu", "", "", before),
        (PAS, base, rate, tax),
        ("Net payé", "", "", net),
    ]


def _pdf(tmp_path, rows, bold_twice=False):
    """Each cell drawn apart, at x = 40, 300, 380 and 480."""
    doc = fitz.open()
    page = doc.new_page()
    for i, row in enumerate(rows):
        for x, cell in zip((40, 300, 380, 480), row):
            for _ in range(2 if bold_twice else 1):
                page.insert_text((x, 80 + i * 20), cell, fontsize=9)
    path = tmp_path / "payslip.pdf"
    doc.save(path)
    doc.close()
    return _FilePDF(str(path))


def _codes(pdf):
    return [flag.code for flag in analyze_payslip(pdf).flags]


@pytest.mark.parametrize("bold_twice", [False, True])
@pytest.mark.parametrize("changed, codes", [
    ({}, []),
    ({"net": "2 300.00"}, ["PAYSLIP_NET_MISMATCH"]),
    ({"before": "2 400.00"}, ["PAYSLIP_NET_MISMATCH"]),
    ({"tax": "50.00"}, ["PAYSLIP_PAS_RATE_MISMATCH"]),
    ({"base": "2 600.00"}, ["PAYSLIP_PAS_RATE_MISMATCH"]),
])
def test_payslip_that_counts_with_a_point(tmp_path, bold_twice, changed, codes):
    assert _codes(_pdf(tmp_path, _rows(**changed), bold_twice)) == codes


def test_bold_drawn_twice_is_read_once(tmp_path):
    rows = visual_lines(_pdf(tmp_path, [("Net payé", "", "", "1 770,00")], bold_twice=True).file_path)
    assert rows == ["Net payé   1 770,00"]


def test_same_word_elsewhere_on_the_row_and_other_word_at_the_same_place_are_kept(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    for x, text in ((40, "1 770,00"), (300, "1 770,00"), (300, "2 300,00")):
        page.insert_text((x, 80), text, fontsize=9)
    doc.save(tmp_path / "words.pdf")
    row = " ".join(visual_lines(str(tmp_path / "words.pdf")))
    assert row.count("770,00") == 2 and row.count("300,00") == 1


@pytest.mark.parametrize("cells, amount", [
    ("2 000,00   5,00   100,00", 100.0),        # the product says which one is the rate
    ("2 000,00   5,00   170,00", None),         # it may be "base | tax | year so far"
    ("100,00   200,00   300,00", None),
    ("2 000,00   - 5,0000   100,00", 100.0),
    ("5,0000   100,00   1 200,00", None),       # rate | tax | year so far
    ("100,00   5,0000   1 200,00", None),       # tax | rate | year so far
    ("100,00   5,0000   100,00", None),         # the same in January
    ("2 000,00   5,0000", None),                # the tax is on another row
    ("5,0000   100,00", 100.0),                 # the base is not printed
    ("2 000,00   0,0000   0,00", 0.0),
    ("2 000,00   0,0000   300,00", None),       # no tax this month, 300.00 is the year so far
    ("0,0000   300,00", None),
    ("-50,00   5,0000   30,00", None),          # tax given back | rate | year so far
    ("1 000,00   5,0000   +50,00", None),       # tax given back
])
def test_tax_row_without_a_percent_sign(cells, amount):
    pas = read_pas_line([f"{PAS}   {cells}"])
    assert (pas and pas["amount"]) == amount


def test_year_so_far_beside_the_tax_accuses_nobody():
    rows = ["BULLETIN DE PAIE", "Net à payer avant impôt sur le revenu   1 870.00",
            f"{PAS}   5.0000   100.00   1 200.00", "Net payé   1 770.00"]
    assert _codes(_PDF(rows)) == []


def test_a_payslip_that_counts_with_a_comma_keeps_its_dates():
    rows = ["Net payé le 28.03", "Salaire brut   2 500,00", "Net imposable   2 000,00"]
    assert with_decimal_comma(rows) == rows


def test_rates_and_hours_with_a_point_do_not_make_a_payslip_that_counts_with_a_point():
    rows = ["Salaire de base   151.67   16.4832   2 500,00", "CSG   2.9000   71,23",
            "Heures   7.00   35.00", "Salaire brut   2 500,00"]
    assert with_decimal_comma(rows) == rows


@pytest.mark.parametrize("last_rows", [
    [("Net payé", "", "", "1 770.00"), ("Virement le 28.03",)],
    [("Net payé", "", "", "1 770.00"), ("Payé par virement bancaire le 28.03 sur votre compte",)],
    [("Net payé", "", "", "1 770.00"), ("Virement : 28.03",)],
    [("Net payé le 28.03",), ("", "", "", "1 770.00")],
    [("Net à payer au 31.03",), ("", "", "", "1 770.00")],
])
def test_a_day_and_a_month_are_not_an_amount(tmp_path, last_rows):
    assert _codes(_pdf(tmp_path, _rows()[:-1] + last_rows)) == []


@pytest.mark.parametrize("net, codes", [
    ("1 890.00", []),                           # the expenses
    ("1 933.20", []),                           # the expenses and the transport
    ("2 300.00", ["PAYSLIP_NET_MISMATCH"]),
])
def test_money_paid_back_after_the_tax_explains_a_higher_net(tmp_path, net, codes):
    rows = _rows()[:-1] + [("Remboursement de frais", "", "", "120.00"), ("Indemnité transport", "", "", "43.20"),
                           ("Net payé", "", "", net)]
    assert _codes(_pdf(tmp_path, rows)) == codes


def test_a_bonus_above_the_net_before_tax_does_not_explain_a_higher_net(tmp_path):
    rows = _rows(net="2 080.00")
    rows.insert(2, ("Prime exceptionnelle", "", "", "310.00"))
    assert _codes(_pdf(tmp_path, rows)) == ["PAYSLIP_NET_MISMATCH"]


@pytest.mark.parametrize("net, codes", [("1 770.00", []), ("2 300.00", ["PAYSLIP_NET_MISMATCH"])])
def test_the_column_of_the_year_so_far_is_left_out(tmp_path, net, codes):
    rows = [("BULLETIN DE SALAIRE",), ("Rubrique", "", "Mois", "Cumul annuel"),
            ("Net à payer avant impôt sur le revenu", "", "1 870.00", "5 610.00"),
            (PAS, "5.0000", "100.00", "300.00"), ("Net payé", "", net, "5 310.00")]
    assert _codes(_pdf(tmp_path, rows)) == codes


@pytest.mark.parametrize("row", ["Payé le 28.03.2031", "Tél. 01.99.00.56.78", "Taux 5.00.01", "Net pay   1,234.56"])
def test_what_is_not_a_number_with_a_point_is_left_alone(row):
    assert with_decimal_comma([row, "Salaire brut   2 500.00"])[0] == row
