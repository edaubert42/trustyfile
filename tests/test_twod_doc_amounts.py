"""find_amount_in_pdf: one printed amount at a time, sign carried by the layout.

The text below reproduces the layout of a real Avis d'impôt 2023 (values
changed): a calculation column with one number per line, an operator minus
separated from the digits by spaces, and the balance repeated in words on
page 1. The old pattern used \\s and glued the column into one number.
"""
import pytest

from src.modules.twod_doc_values import find_amount_in_pdf

TAX_NOTICE = (
    "Impôt sur le revenu net\n       6215\n___________\n       6215\n"
    "-     11947\n-      2864\n       2864\n      52418\n      12860\n"
    "11/04/2024\n52 418\n1.0\nSomme qui vous est remboursée\n2 864,00 €\n"
)


@pytest.mark.parametrize("amount", [52418, 11947, -2864, 6215, 12860])
def test_values_of_a_calculation_column_are_found(amount):
    assert find_amount_in_pdf(TAX_NOTICE, amount) is not None


def test_numbers_on_consecutive_lines_are_not_glued():
    # "52\n418" is two numbers, not 52 418.
    assert find_amount_in_pdf("ligne 52\n418 fin", 52418) is None


def test_thousands_separator_space_is_still_understood():
    assert find_amount_in_pdf("Revenu fiscal de référence 52 418", 52418) == "52 418"
    assert find_amount_in_pdf("Total 1\u00a0234,56 €", 1234.56) == "1\u00a0234,56"


def test_a_changed_value_is_not_found():
    # The tamper case this check exists for: the visible RFR was lowered.
    assert find_amount_in_pdf("Revenu fiscal de référence 42 418", 52418) is None


def test_a_number_containing_the_value_is_not_a_match():
    assert find_amount_in_pdf("référence 152418", 52418) is None


@pytest.mark.parametrize("printed, amount", [
    ("1.234,50 €", 1234.5),
    ("12.345.678,90", 12345678.9),
    ("1.234,00", 1234),
])
def test_a_dot_between_the_thousands(printed, amount):
    assert find_amount_in_pdf(f"Total TTC {printed}", amount) == printed.removesuffix(" €")


@pytest.mark.parametrize("printed, amount", [
    ("1.234,50", 1243.5),     # two digits swapped
    ("1.234,50", 234.5),      # the end of a longer amount
    ("1.234,50", 50),
    ("12.1990", 12199),       # a month and its year
])
def test_a_dotted_number_is_read_whole(printed, amount):
    assert find_amount_in_pdf(f"Total TTC {printed}", amount) is None
