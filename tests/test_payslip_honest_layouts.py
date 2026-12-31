"""Honest payslips that the net and tax checks accused (issue #347), each with its forged twin.

Every figure here is invented.
"""
import time

import pytest

from src.modules.shared.page_rows import line_amounts
from src.modules.payslip import analyze_payslip
from src.modules.payslip.reading import with_decimal_comma
from tests.test_payslip import _PDF

NET, PAS, PAID = "Net à payer avant impôt sur le revenu", "Impôt sur le revenu prélevé à la source", "Net payé"


def _codes(*rows):
    return [flag.code for flag in analyze_payslip(_PDF(["BULLETIN DE PAIE", *rows])).flags]


@pytest.mark.parametrize("base, tax_row", [
    ("-240,00", f"{PAS}   -240,00   5,00 %   -12,00"), ("240,00", f"{PAS}   -12,00"), ("240,00", f"{PAS}   +12,00"),
    ("240,00", f"{PAS}   −12,00"), ("-240,00", f"{PAS}   12,00")])
@pytest.mark.parametrize("paid, codes", [("762,00", []), ("738,00", []), ("790,00", ["PAYSLIP_NET_MISMATCH"])])
def test_tax_given_back(base, tax_row, paid, codes):
    assert _codes(f"Net imposable   {base}", f"{NET}   750,00", tax_row, f"{PAID}   {paid}") == codes


def test_a_tax_added_on_a_page_without_any_sign():
    assert _codes(f"{NET}   750,00", f"{PAS}   12,00", f"{PAID}   762,00") == ["PAYSLIP_NET_MISMATCH"]


# 1 920,00 - 748,00 = 1 172,00, x 3,50 % = 41,02
@pytest.mark.parametrize("contract, tax, paid, codes", [
    ("Contrat à durée déterminée", "41,02", "1 800,28", []),
    *((contract, "41,02", "1 800,28", []) for contract in (
        "Mission du 01/03/2026 au 28/03/2026", "Contrat de travail temporaire", "CTT", "Contrat saisonnier", "Vacataire",
        "Agence d'intérim", "Contrat court", "C.D.D.", "CDDU", "Contrat d'usage", "Contrat à durée déterm.", "Indemnité de fin de mission",
        "TESA", "Contrat de remplacement")),
    ("CDD", "41,02", "2 300,28", ["PAYSLIP_NET_MISMATCH"]),
    ("CDD", "10,00", "1 831,30", ["PAYSLIP_PAS_RATE_MISMATCH"]),
    ("CDD", "90,00", "1 751,30", ["PAYSLIP_PAS_RATE_MISMATCH"]),
    ("Contrat à durée indéterminée", "41,02", "1 800,28", ["PAYSLIP_PAS_RATE_MISMATCH"]),
    *((other, "41,02", "1 800,28", ["PAYSLIP_PAS_RATE_MISMATCH"]) for other in (
        "Commission", "Emploi : chargé de mission", "Chargée de mission", "Chargé(e) de mission", "Frais de mission",
        "Abattement forfaitaire")),
])
@pytest.mark.parametrize("rate", ["3,50 %", "3,5000"])
def test_tax_of_a_short_contract(contract, tax, paid, codes, rate):
    rows = (contract, "Net imposable   1 920,00", f"{NET}   1 841,30", f"{PAS}   1 920,00   {rate}   {tax}", f"{PAID}   {paid}")
    assert _codes(*rows) == codes


def test_a_short_contract_does_not_turn_the_year_so_far_into_a_tax():
    """base | tax | year so far: 100,00 is not a rate, although (1 960,00 - 750,00) x 100 % = 1 210,00."""
    assert _codes("CDD", f"{NET}   1 905,00", f"{PAS}   1 960,00   100,00   1 210,00", f"{PAID}   1 805,00") == []


@pytest.mark.parametrize("mark", ["'", "’"])
@pytest.mark.parametrize("cents", [",", "."])
@pytest.mark.parametrize("paid, codes", [("2'217{}14", []), ("2'817{}14", ["PAYSLIP_NET_MISMATCH"])])
def test_apostrophe_for_the_thousands(mark, cents, paid, codes):
    rows = ["Salaire brut   3'100{}00", "Net imposable   2'612{}35", NET + "   2'400{}00",
            PAS + "   2'612{}35   7,00 %   182{}86", PAID + "   " + paid]
    assert _codes(*(row.format(*[cents] * 2).replace("'", mark) for row in rows)) == codes


def test_an_apostrophe_before_a_number_is_not_one_of_the_thousands():
    assert line_amounts("un acompte d'150,00") == [150.0]
    assert with_decimal_comma(["Total 12'345.67"]) == ["Total 12'345,67"]


@pytest.mark.parametrize("net", ["-85,40", "- 85,40", "85,40-", "−85,40"])
def test_a_net_below_zero(net):
    assert _codes("Salaire brut   60,00", "Total des cotisations salariales   145,40", f"{NET}   {net}",
                  f"{PAS}   0,00", f"{PAID}   0,00") == []


def test_a_net_below_zero_whose_sign_has_its_own_column():
    assert _codes("Salaire brut   60,00", "Total des cotisations salariales   145,40", f"{NET}   -   85,40") == []


@pytest.mark.parametrize("dash", ["-   ", "- en euros   ", "–   "])
def test_a_dash_after_the_label_is_not_a_sign(dash):
    assert _codes(f"{NET} {dash}1 870,00", f"{PAS}   100,00", f"{PAID}   2 270,00") == ["PAYSLIP_NET_MISMATCH"]


@pytest.mark.parametrize("net, paid, codes", [
    ("1 128,20", "1 128,20", []),
    ("1 728,20", "1 728,20", ["PAYSLIP_NET_EXCEEDS_GROSS"]),
])
def test_allowances_of_a_childminder(net, paid, codes):
    """1 020,00 - 89,00 + 92,00 + 74,00 + 31,20 = 1 128,20."""
    assert _codes("Salaire brut   1 020,00", "Total des cotisations salariales   89,00", "Entretien   92,00",
                  "Goûters et repas   74,00", "Kilomètres   31,20", f"{NET}   {net}", f"{PAS}   0,00", f"{PAID}   {paid}") == codes


def test_allowances_of_a_childminder_with_a_quantity_and_a_price():
    """620,00 - 89,00 + 92,00 + 74,00 = 697,00."""
    assert _codes("Salaire brut   620,00", "Entretien   20,00   4,60   92,00", "Repas   20,00   3,70   74,00",
                  "Total des cotisations salariales   89,00", f"{NET}   697,00", f"{PAS}   0,00", f"{PAID}   697,00") == []


@pytest.mark.parametrize("net, code", [("3 164,00", "PAYSLIP_NET_EXCEEDS_GROSS"), ("1 828,00", "PAYSLIP_GROSS_CONTRIB_MISMATCH")])
def test_a_part_of_the_gross_pay_does_not_explain_a_higher_net(net, code):
    """2 000,00 - 436,00 = 1 564,00. The overtime and the seniority are in the gross pay already."""
    rows = ("Salaire de base   1 736,00", "Heures supplémentaires   200,00", "Ancienneté   64,00", "Salaire brut   2 000,00",
            "Total des cotisations salariales   436,00", f"{NET}   {net}", f"{PAS}   0,00", f"{PAID}   {net}")
    assert _codes(*rows) == [code]


@pytest.mark.parametrize("net", ["3 560,00", "2 436,00"])
@pytest.mark.parametrize("extra", [[], ["Entretien   92,00"]])
def test_an_amount_of_the_page_does_not_explain_a_net_above_the_gross(net, extra):
    """2 000,00 - 440,00 = 1 560,00. The gross pay, or the contributions twice, is what was added."""
    assert _codes("Salaire brut   2 000,00", "Total des cotisations salariales   440,00", *extra, f"{NET}   {net}",
                  f"{PAS}   0,00", f"{PAID}   {net}") == ["PAYSLIP_NET_EXCEEDS_GROSS"]


def test_a_long_row_of_thousands_is_read_fast():
    start = time.process_time()
    line_amounts(" 000" * 10000)
    with_decimal_comma([" 000" * 10000])
    assert time.process_time() - start < 2


def test_a_gross_pay_printed_only_in_a_box_under_the_table():
    """2 000,00 - 436,00 + 31,10 + 45,25 = 1 640,35."""
    assert _codes("Salaire de base   2 000,00", "Complément A   31,10", "Complément B   45,25", "Total des cotisations salariales   436,00",
                  f"{NET}   1 640,35", f"{PAS}   0,00", f"{PAID}   1 640,35", "Salaire brut   2 000,00") == []


def test_a_net_far_above_the_gross_is_reported_even_with_too_many_rows_to_add_up():
    rows = [f"Découché {i}   {30 + i},10" for i in range(16)]
    assert _codes("Salaire brut   2 000,00", "Total des cotisations salariales   440,00", *rows, f"{NET}   3 900,00",
                  f"{PAS}   0,00", f"{PAID}   3 900,00") == ["PAYSLIP_NET_EXCEEDS_GROSS"]


@pytest.mark.parametrize("rate_box", [
    "Taux de prélèvement à la source   5,00", "Taux prélèvement à la source   5,00",
    "Taux personnalisé de l'impôt sur le revenu prélevé à la source   5,00", "Taux du prélèvement à la source : 5,00   Montant net social   1 960,00",
    "Prélèvement à la source - taux 5,00", "Taux de prélèvement à la source   5,0000",
    "Taux de prélèvement à la source (non personnalisé)   5,00"])
@pytest.mark.parametrize("tax_row, paid, codes", [
    ("PAS   100,00", "1 770,00", []),                       # the tax is not read: nothing is said
    (f"{PAS}   100,00", "1 770,00", []),
    (f"{PAS}   100,00", "2 270,00", ["PAYSLIP_NET_MISMATCH"]),
])
def test_rate_in_its_own_box_without_a_percent_sign(rate_box, tax_row, paid, codes):
    assert _codes(rate_box, f"{NET}   1 870,00", tax_row, f"{PAID}   {paid}") == codes


@pytest.mark.parametrize("paid, codes", [("1 770,00", []), ("2 270,00", ["PAYSLIP_NET_MISMATCH"])])
def test_a_rate_that_only_the_calculation_tells_from_a_tax(paid, codes):
    """2 000,00 x 5 % = 100,00 = 1 870,00 - 1 770,00."""
    assert _codes("Net imposable   2 000,00", f"{NET}   1 870,00", "Prélèvement à la source - taux personnalisé   5,00",
                  "PAS   100,00", f"{PAID}   {paid}") == codes


@pytest.mark.parametrize("row", [
    "Prélèvement à la source, taux personnalisé   43,00", "Taux neutre - prélèvement à la source   43,00",
    "Taux PAS : prélèvement à la source   43,00", "Taux de prélèvement à la source   5,0000   43,00",
    "Net imposable   860,00\nTaux de prélèvement à la source   5,00 %   43,00"])
def test_the_kind_of_rate_named_beside_the_tax(row):
    assert _codes(f"{NET}   1 870,00", *row.split("\n"), f"{PAID}   2 270,00") == ["PAYSLIP_NET_MISMATCH"]


@pytest.mark.parametrize("text", ["taux de prelevement a la source ", "taux de ", "a la source ", "taux", " ", "missions contrat de ", "5,00 ", "- ", "'000", " 000"])
def test_a_hostile_row_is_read_fast(text):
    start = time.monotonic()
    _codes(*[f"Taux de prélèvement à la source {text * 200} 5,00", f"{NET} {text * 200}"] * 20)
    assert time.monotonic() - start < 5
