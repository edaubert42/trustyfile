"""The top of the payslip: gross pay, contributions, year so far (issue #130).

Raising "net before tax" and "net paid" by the same sum keeps the withholding
tax right. Only the gross pay and the yearly total still tell the truth.
"""
import time

import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.payslip import analyze_payslip
from src.modules.payslip.checks import check_gross
from tests.test_payslip import _PDF, _lines, _pdf_file

NET, PAID = "Net à payer avant impôt sur le revenu   {}", "Net payé en euros   {}"


def _flags(*more, gross="Salaire brut   3 100,00", contributions="Total des cotisations salariales   700,00",
           taxable="Net imposable   2 612,35", net="2 400,00", paid="2 217,14"):
    lines = _lines(before_tax=NET.format(net), net_paid=PAID.format(paid))
    replaced = {"Salaire brut ": gross, "Total des cot": contributions, "Net imposable": taxable}
    lines = [row for line in lines
             for row in next((new for start, new in replaced.items() if line.startswith(start)), line).split("\n")]
    return [flag.code for flag in analyze_payslip(_PDF([*lines, *more])).flags]


def test_untouched_payslip():
    assert _flags("Cumul annuel net imposable   7 837,05") == []


def test_both_nets_raised():
    assert _flags(net="3 000,00", paid="2 817,14") == ["PAYSLIP_GROSS_CONTRIB_MISMATCH"]


def test_both_nets_raised_above_the_gross():
    """One finding, not two: both compare the same figures."""
    assert _flags(net="3 400,00", paid="3 217,14") == ["PAYSLIP_NET_EXCEEDS_GROSS"]


@pytest.mark.parametrize("net", ["3 000,00", "3 400,00"])
def test_one_wrong_net_before_tax_counts_once(net):
    assert _flags(net=net) == ["PAYSLIP_NET_MISMATCH"]


@pytest.mark.parametrize("line", [
    "Titres restaurant   60,00",
    "Tickets-restaurant   60,00",
    "Chèques déjeuner   60,00",
])
def test_meal_vouchers_taken_from_the_net_are_honest(line):
    assert _flags(line, paid="2 157,14") == []


@pytest.mark.parametrize("line", [
    "Forfait mobilités durables   50,00",
    "Forfait vélo   50,00",
    "Allocation forfaitaire   50,00",
    "Contribution au transport domicile-travail   50,00",
    "Versement transport domicile-travail   50,00",
    "Versement mobilités durables   50,00",
])
def test_allowances_on_top_of_the_gross_are_honest(line):
    assert _flags(line, net="2 450,00", paid="2 267,14") == []


@pytest.mark.parametrize("line", ["Versement mobilité   60,00", "Versement transport   60,00"])
def test_employer_transport_tax_hides_nothing(line):
    assert _flags(line, net="3 400,00", paid="3 217,14") == ["PAYSLIP_NET_EXCEEDS_GROSS"]


def test_month_above_the_year_so_far():
    assert _flags("Cumul annuel net imposable   2 012,35") == ["PAYSLIP_TAXABLE_EXCEEDS_CUMUL"]


def test_january_the_month_is_the_year():
    assert _flags("Cumul annuel net imposable   2 612,35") == []


@pytest.mark.parametrize("line", [
    "Remboursement de frais professionnels   1 000,00",
    "Indemnité de transport   1 000,00",
    "Avantages en nature   1 000,00",
    "Prime exceptionnelle non soumise   1 000,00",
    "Régularisation mois précédent   1 000,00",
])
def test_money_on_top_of_the_gross_is_honest(line):
    assert _flags(line, net="3 400,00", paid="3 217,14") == []


@pytest.mark.parametrize("line, net, paid", [
    ("CSG/CRDS non déductible   75,00", "2 325,00", "2 142,14"),
    ("Mutuelle part salariale   42,00", "2 358,00", "2 175,14"),
    ("Acompte versé le 15   100,00", "2 300,00", "2 117,14"),
])
def test_deductions_counted_apart_are_honest(line, net, paid):
    assert _flags(line, net=net, paid=paid) == []


BOTH_TOTALS = "Total des cotisations et contributions   700,00   1 302,00"
CSG = "CSG déductible de l'impôt sur le revenu   3 045,75   6,80   207,11"


@pytest.mark.parametrize("contributions", [
    BOTH_TOTALS, "Total des cotisations et contributions   1 302,00   700,00", "Total des cotisations salariales   700,00"])
@pytest.mark.parametrize("changed, codes", [
    ({}, []),
    ({"net": "2 900,00", "paid": "2 717,14"}, ["PAYSLIP_GROSS_CONTRIB_MISMATCH"]),
    ({"gross": "Salaire brut   3 600,00"}, ["PAYSLIP_GROSS_CONTRIB_MISMATCH"]),
])
def test_csg_on_the_page_hides_nothing(contributions, changed, codes):
    assert _flags(CSG, "Exonération heures supplémentaires   12,40", contributions=contributions, **changed) == codes


@pytest.mark.parametrize("below, net, paid", [
    (["Indemnité de fin de contrat   1 450,30"], "3 850,30", "3 667,44"),
    (["Remboursement transport   43,20", "Titres-restaurant   20,00   4,40   88,00", "Montant net social   2 480,00"],
     "2 355,20", "2 172,34"),
    (["Ligne A   10,10", "Ligne B   200,00", "Ligne C   31,70", "Ligne D   4,25"], "2 182,65", "1 999,79"),
    (["Titres-restaurant   20,00   88,00   132,00", "Remboursement transport   43,20", "Cotisation CSE   -6,50"],
     "2 348,70", "2 165,84"),                                                       # 132,00 is the employer's
    ([f"Frais {i}   {amount}" for i, amount in enumerate(["214,62", "96,40", "189,00", "37,80", "24,50", "18,35"])],
     "2 980,67", "2 797,81"),
    (["Prime de panier   150 €"], "2 550,00", "2 367,14"),
])
@pytest.mark.parametrize("contributions", [BOTH_TOTALS, "Total des cotisations salariales   700,00"])
def test_rows_below_the_total_explain_the_net(contributions, below, net, paid):
    """2 400,00 + 1 450,30; + 43,20 - 88,00; + 10,10 - 200,00 - 31,70 + 4,25; + 43,20 - 88,00 - 6,50..."""
    contributions = "\n".join([contributions, *below])
    assert _flags(contributions=contributions, net=net, paid=paid) == []
    summary_box = NET.format(net) + "\nSalaire brut   3 100,00"
    assert _flags(contributions=contributions, gross=summary_box, net=net, paid=paid) == []
    assert _flags("Total des cotisations salariales   700,00", contributions=contributions, net=net, paid=paid) == []


@pytest.mark.parametrize("above, net, paid", [
    (["Cotisation CSE   3 100,00   0,50   15,50"], "2 384,50", "2 201,64"),                  # one row, whatever its name
    (["CSG non déductible   3 045,75   2,40   73,10", "CRDS   3 045,75   0,50   15,23"], "2 311,67", "2 128,81"),
    (["Navigo 50%   43,20", "Indem. km vélo   18,00", "Tickets resto   -57,60", "Carte cadeau CSE   -25,00"],
     "2 378,60", "2 195,74"),                                                                # four, by their single amount
    (["Total des cotisations salariales   700,00", NET.format("2 355,20")], "2 355,20", "2 172,34"),  # a summary box
])
def test_rows_above_the_total_explain_the_net(above, net, paid):
    below = "\nPass Navigo   43,20\nTickets resto   88,00" if "cotisations" in above[0] else ""
    assert _flags(gross="\n".join(["Salaire brut   3 100,00", *above]),
                  contributions="Total des cotisations salariales   700,00" + below, net=net, paid=paid) == []


def test_two_cents_of_rounding_are_honest():
    assert _flags(net="2 400,02", paid="2 217,16") == []


@pytest.mark.parametrize("rows", [
    [f"Prime {i}   {i}0,01" for i in range(1, 17)],                                         # MAX_PARTS
    ["Total des cotisations salariales   700,00", *(f"Ligne {i}   {i}0,01" for i in range(1, 11))],   # MAX_SUMS
])
def test_so_many_rows_that_nothing_is_sure(rows):
    assert _flags(contributions="\n".join(rows if "cotisations" in rows[0] else
                                          [*rows, "Total des cotisations salariales   700,00"]),
                  net="3 187,77", paid="3 004,91") == []


def test_a_net_below_zero_is_not_read_without_its_sign():
    """96,83 - 116,52 = -19,69: a month of sick leave."""
    rows = ["Salaire brut   96,83", "Total des cotisations salariales   116,52", NET.format("-19,69")]
    assert check_gross(rows, "\n".join(rows)) is None


@pytest.mark.parametrize("label", ["BRUT SOUMIS", "TOTAL DES GAINS"])
def test_the_gross_pay_of_the_contract_is_not_the_one_of_the_month(label):
    assert _flags(f"{label}   3 410,00", net="2 710,00", paid="2 527,14") == []


def test_a_total_of_the_year_is_not_the_total_of_the_month():
    assert _flags(contributions="Cumul total des cotisations et contributions   700,00   1 302,00",
                  net="2 900,00", paid="2 717,14") == []


def test_hostile_payslip_is_read_fast():
    rows = [f"Prime {i} brut   " + "   ".join(f"{i * j},{j % 90 + 10}" for j in range(1, 200)) for i in range(1, 15)]
    single = "\n".join(["Salaire brut   3 100,00", *(f"Ligne {i}   {i},{i + 10}" for i in range(40))])
    start = time.perf_counter()
    _flags(*rows, gross=single, net="2 900,00", paid="2 717,14")
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("change", [
    {"gross": "Salaire brut de base   2 000,00"},                           # overtime not in it
    {"gross": "Salaire brut horaire   20,44"},
    {"gross": "Salaire brut   3 100,00   9 300,00"},                        # which is the month?
    {"contributions": "Total des cotisations salariales   700,00   1 302,00"},  # employer's column
    {"contributions": "Total des cotisations et contributions   2 002,00"},     # whose total?
    {"contributions": "Cotisations"},
])
def test_unclear_figures_are_skipped(change):
    assert _flags(**{"net": "2 900,00", "paid": "2 717,14", **change}) == []


@pytest.mark.parametrize("line", [
    "Cumul annuel net imposable   7 837,05   2 012,35",
    "Cumul net imposable précédent   2 012,35",
    "Cumul net imposable   2 012,35\nRappel de salaire janvier   400,00",
])
def test_unclear_year_so_far_is_skipped(line):
    assert _flags(*line.split("\n")) == []


def test_document_leaves_genuine(tmp_path):
    lines = _lines(before_tax=NET.format("3 000,00"), net_paid=PAID.format("2 817,14"))
    result = TrustyFileAnalyzer().analyze(_pdf_file(tmp_path, lines))
    assert result.document_type == "payslip"
    assert result.band == "REVIEW"


@pytest.mark.parametrize("total", ["Total charges salariales   {}", "Total des charges salariales   {}"])
def test_other_names_of_the_total(total):
    contributions = total.format("700,00")
    assert _flags(contributions=contributions) == []
    assert _flags(contributions=contributions, net="3 000,00", paid="2 817,14") == ["PAYSLIP_GROSS_CONTRIB_MISMATCH"]


def test_total_retenues_alone_is_not_the_contributions():
    """It may total what is taken from the net (vouchers, health cover)."""
    rows = "Cotisations Urssaf   700,00   1 302,00\nTotal retenues   42,00   63,00"
    assert _flags(contributions=rows) == []
