"""Swiss amounts, with an apostrophe between the thousands (issue #288)."""
import pytest

from src.modules.shared.span_conflict import amount_token, money_value
from src.modules.shared.visible_total import Reading, read_totals
from tests.test_arithmetic import _cii_xml, _codes, _pdf

SWISS_AMOUNTS = [
    ("1'878.37", 1878.37),
    ("1’878.37", 1878.37),
    ("1'234'567.89", 1234567.89),
    ("1’234’567.89", 1234567.89),
    ("12'500,00", 12500.0),
]


@pytest.mark.parametrize("printed, value", SWISS_AMOUNTS)
def test_swiss_amount_is_read_with_its_thousands(printed, value):
    assert read_totals(f"Total TTC CHF {printed}") == {Reading("to pay", value)}
    assert money_value(f"CHF {printed}") == value
    assert amount_token(f"CHF {printed}") == printed


def test_net_vat_and_total_on_one_line():
    line = "Total HT 1'742.46 TVA 135.91 Total TTC 1'878.37"
    assert read_totals(line) == {Reading("other", 135.91), Reading("to pay", 1878.37)}


def test_an_apostrophe_not_between_thousands_joins_nothing():
    assert read_totals("Total TTC 30' 120.00") == {Reading("to pay", 120.0)}


@pytest.mark.parametrize("total, code", [
    ("1'878.37", "ARITH_XML_CONSISTENT"),
    ("9'878.37", "ARITH_XML_VISIBLE_MISMATCH"),
    ("878.37", "ARITH_XML_VISIBLE_MISMATCH"),       # what the honest total was read as
])
def test_swiss_invoice_with_its_xml(tmp_path, total, code):
    lines = ["Total HT CHF 1'742.46", "TVA 7.8 % CHF 135.91", f"Total TTC CHF {total}"]
    xml = _cii_xml("1742.46", "135.91", "1878.37")
    assert _codes(_pdf(tmp_path, "swiss.pdf", lines, xml)) == {code}
