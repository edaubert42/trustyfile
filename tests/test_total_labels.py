"""One list of total labels for the two modules that read them (issue #156)."""
import pytest

from src.modules.shared import total_labels
from src.modules.invoice.checks import check_rows
from src.modules.invoice.reading import label_kind as _label_kind
from src.modules.shared.page_rows import normalize
from src.modules.shared.total_labels import BARE_TOTAL_LABELS, GRAND_TOTAL_LABELS, NET_LABELS
from src.modules.shared.visible_total import read_totals

TOTALS = "ARITH_VISIBLE_TOTALS_MISMATCH"
LINES = ["Conseil   3   200,00   600,00", "Support   2   200,00   400,00"]
LINES_WITH_VAT = ["Conseil   3   240,00   720,00", "Support   2   240,00   480,00"]

# invoice_sums does not read this one, which may be the amount to pay. A new label is
# read by both, or added here.
UNREAD_BY_INVOICE_SUMS = {"net amount"}


@pytest.mark.parametrize("labels, visible_kinds, sums_kinds", [
    (BARE_TOTAL_LABELS, {"total"}, {"total"}),
    (GRAND_TOTAL_LABELS, {"to pay"}, {"gross", "due", "total"}),        # "Gesamtbetrag" says no more than "Total"
    (NET_LABELS, set(), {"net"}),                               # a net is left out by visible_total
])
def test_both_modules_read_every_label(labels, visible_kinds, sums_kinds):
    for label in labels:
        assert {reading.kind for reading in read_totals(f"{label} : 120,00")} == visible_kinds, label
        expected = {"other"} if label in UNREAD_BY_INVOICE_SUMS else sums_kinds
        assert _label_kind(normalize(label)) in expected, label


def test_accented_words_are_listed_without_accent_too():
    """invoice_sums removes the accents: an accented word alone would never match there."""
    for name, words in vars(total_labels).items():
        if name.endswith(("_WORDS", "_NAMES", "_LABELS")):
            assert {normalize(word) for word in words} <= set(words), name


@pytest.mark.parametrize("rows", [
    [*LINES, "Total HT   1 000,00", "TVA 20 %   200,00", "Total taxes   200,00", "Net à payer   1 200,00"],
    ["Total HT   1 000,00", "TVA 20 %   200,00", "TVA incluse   200,00", "Net à payer   1 200,00"],
    [*LINES_WITH_VAT, "Total HT   1 000,00", "TVA incluse   200,00", "Net à payer   1 200,00"],
    [*LINES_WITH_VAT, "Subtotal   1,000.00", "VAT amount included   200.00", "Amount due   1,200.00"],
])
def test_vat_printed_under_another_name_is_not_the_total(rows):
    assert check_rows(rows) is None


@pytest.mark.parametrize("vat, gross", [("Tax", "Total"), ("VAT", "Total with VAT"), ("TVA", "Total avec TVA")])
def test_words_only_visible_total_knew_are_read(vat, gross):
    rows = [*LINES, "Subtotal   1,000.00", f"{vat}   200.00"]
    assert check_rows([*rows, f"{gross}   1,200.00"]) is None
    assert check_rows([*rows, f"{gross}   9,200.00"]).code == TOTALS


@pytest.mark.parametrize("label", [
    "TTC (TVA incluse)", "TTC, toutes taxes comprises", "TVA comprise", "TVA incluse", "incl. VAT",
])
@pytest.mark.parametrize("forged", ["9 200,00", "1 000,00", "500,00"])
def test_forged_total_under_a_tax_included_label_is_caught(label, forged):
    """Too large to be the VAT of the net: it is the total."""
    rows = [*LINES, "Total HT   1 000,00", "TVA 20 %   200,00"]
    assert check_rows([*rows, f"{label}   1 200,00"]) is None
    assert check_rows([*rows, f"{label}   {forged}"]).code == TOTALS


def test_german_shipping_above_the_net_accuses_nobody():
    rows = ["Versandkosten   10,00", "Zwischensumme   1.000,00", "MwSt 20 %   202,00", "Gesamtbetrag   1.212,00"]
    assert check_rows(rows) is None
