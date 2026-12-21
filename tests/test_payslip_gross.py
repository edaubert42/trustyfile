"""The top of the payslip: gross pay, contributions, year so far (issue #130).

Raising "net before tax" and "net paid" by the same sum keeps the withholding
tax right. Only the gross pay and the yearly total still tell the truth.
"""
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.payslip import analyze_payslip
from tests.test_payslip import _PDF, _lines, _pdf_file

NET, PAID = "Net à payer avant impôt sur le revenu   {}", "Net payé en euros   {}"


def _flags(*more, gross="Salaire brut   3 100,00", contributions="Total des cotisations salariales   700,00",
           taxable="Net imposable   2 612,35", net="2 400,00", paid="2 217,14"):
    lines = _lines(before_tax=NET.format(net), net_paid=PAID.format(paid))
    replaced = {"Salaire brut ": gross, "Total des cot": contributions, "Net imposable": taxable}
    lines = [next((new for start, new in replaced.items() if line.startswith(start)), line) for line in lines]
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
    "Remboursement de frais professionnels   600,00",
    "Indemnité de transport   600,00",
    "Avantages en nature   600,00",
    "Prime exceptionnelle non soumise   600,00",
    "Régularisation mois précédent   600,00",
])
def test_money_on_top_of_the_gross_is_honest(line):
    assert _flags(line, net="3 400,00", paid="3 217,14") == []


@pytest.mark.parametrize("line", [
    "CSG/CRDS non déductible   75,00",
    "Mutuelle part salariale   42,00",
    "Acompte versé le 15   100,00",
])
def test_deductions_counted_apart_are_honest(line):
    assert "PAYSLIP_GROSS_CONTRIB_MISMATCH" not in _flags(line, net="2 358,00", paid="2 175,14")


@pytest.mark.parametrize("change", [
    {"gross": "Salaire brut de base   2 000,00"},                           # overtime not in it
    {"gross": "Salaire brut horaire   20,44"},
    {"gross": "Salaire brut   3 100,00   9 300,00"},                        # which is the month?
    {"contributions": "Total des cotisations salariales   700,00   1 302,00"},  # employer's column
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
