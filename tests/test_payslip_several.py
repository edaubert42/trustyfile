"""The payslips of several months in one file: each is checked on its own (issue #529)."""
from types import SimpleNamespace

import pytest

from src.modules.payslip import analyze_payslip
from src.modules.payslip.several import payslips_of
from tests.test_payslip import _lines

JANUARY = _lines()
FEBRUARY = ["Salaire brut   3 180,00", "Total des cotisations salariales   704,00",
            "Net à payer avant impôt sur le revenu   2 476,00", "Net payé en euros   2 293,14"]
RAISED = [line.replace("2 476,00", "2 976,00").replace("2 293,14", "2 793,14") for line in FEBRUARY]


def _flags(*pages):
    return analyze_payslip(SimpleNamespace(
        extraction_ok=True, file_path="synthetic.pdf", text_by_page=["\n".join(page) for page in pages])).flags


def test_honest_payslips_joined():
    assert _flags(JANUARY, FEBRUARY, JANUARY) == []


def test_one_changed_payslip_among_three():
    flag, = _flags(JANUARY, RAISED, FEBRUARY)
    assert (flag.code, flag.details["page"], flag.details["net_before_tax"]) == ("PAYSLIP_GROSS_CONTRIB_MISMATCH", 2, 2976.0)


def test_the_same_change_in_two_months_is_one_reason():
    assert len(_flags(RAISED, RAISED)) == 1


def test_one_payslip_gives_no_page():
    flag, = _flags(RAISED)
    assert "page" not in flag.details


@pytest.mark.parametrize("pages, expected", [
    ([JANUARY, FEBRUARY, RAISED], ([[0], [1], [2]], [])),
    ([JANUARY, JANUARY, FEBRUARY], ([[0], [1], [2]], [])),                    # two copies, or the same pay twice
    ([JANUARY, ["Vos congés"], FEBRUARY], ([[0], [2]], [1])),               # whose page is it?
    ([JANUARY, FEBRUARY, ["Récap", *RAISED]], ([[0], [1]], [2])),
    ([JANUARY, ["Synthèse", *JANUARY]], ([[0, 1]], [])),
    ([FEBRUARY[:3], [*FEBRUARY, *(f"Prime {x}   1,00" for x in "abcd")], JANUARY], ([[0, 1], [2]], [])),
    ([JANUARY[:8], JANUARY[8:]], ([[0, 1]], [])),                                # one payslip on two pages
    ([FEBRUARY[:2], FEBRUARY[2:], JANUARY], ([[0, 1, 2]], [])),
    ([], ([[]], [])),
])
def test_where_a_payslip_ends(pages, expected):
    assert payslips_of(pages) == expected


@pytest.mark.parametrize("page", [
    "Virement de 2 217,14 EUR sur votre compte bancaire", "Date de paiement : 28/01/2024",
    "Cumul annuel net imposable   2 012,35", "Titres restaurant   160,00", "Indemnité exceptionnelle   300,00"])
def test_an_appendix_accuses_no_payslip(page):
    paid_less = [line.replace("2 293,14", "2 133,14") for line in FEBRUARY] if "Titres" in page else FEBRUARY
    for first, second in ((JANUARY, paid_less), (paid_less, JANUARY)):
        assert _flags(first, [page], second) == _flags(first, second, [page]) == _flags([page], first, second) == []


def test_an_appendix_does_not_hide_a_changed_payslip():
    flag, = _flags(JANUARY, RAISED, ["Vos congés : 12 jours", "Titres restaurant   160,00"])
    assert (flag.code, flag.details["page"]) == ("PAYSLIP_GROSS_CONTRIB_MISMATCH", 2)


@pytest.mark.parametrize("pages", [
    [["Récap", "Salaire brut   9 380,00", "Net à payer avant impôt sur le revenu   7 276,00",
      "Net payé en euros   6 803,42"]],
    [FEBRUARY[:2], ["Net à payer avant impôt sur le revenu   2 300,00", "Net payé en euros   2 139,00"]],
])
def test_other_nets_do_not_hide_a_changed_payslip(pages):
    """A summary, or a month on two pages, prints nets of its own."""
    flag, = _flags(JANUARY, RAISED, *pages)
    assert (flag.code, flag.details["page"]) == ("PAYSLIP_GROSS_CONTRIB_MISMATCH", 2)


def test_other_dates_do_not_hide_an_early_payment():
    early = _lines(payment="Date de paiement : 28/01/2024")
    flag, = _flags(FEBRUARY, early, ["Récap", "Période du 01/01/2024 au 31/01/2024"])
    assert (flag.code, flag.details["page"]) == ("PAYSLIP_PAID_BEFORE_PERIOD", 2)


@pytest.mark.parametrize("title", ["Récapitulatif", "Synthèse de vos droits"])
def test_a_box_named_like_a_summary_on_each_month(title):
    flag, = _flags([*FEBRUARY, title], [*RAISED, title])
    assert (flag.code, flag.details["page"]) == ("PAYSLIP_GROSS_CONTRIB_MISMATCH", 2)


def test_a_payslip_and_its_summary():
    """The allowance that explains the net is on the first page only."""
    detail = ["Salaire brut   3 100,00", "Total des cotisations salariales   700,00", "Forfait mobilités durables   50,00",
              "Net à payer avant impôt sur le revenu   2 450,00"]
    assert _flags(detail, ["Récap", *(line for line in detail if "Forfait" not in line)], FEBRUARY) == []


def test_the_same_raise_every_month():
    """Fixed pay: the nets agree with one another, each is still checked."""
    flag, = _flags(RAISED, RAISED, RAISED)
    assert (flag.code, flag.details["page"]) == ("PAYSLIP_GROSS_CONTRIB_MISMATCH", 1)
