"""
The numbers, BIC and birth date signed in a 2D-Doc against the page.

A page prints the same value in its own way: digits in groups, a BIC without its
branch, a month in letters. A changed value is still flagged. All the values are
invented.
"""
import pytest

from src.modules.twod_doc import (
    TwoDocData,
    TwoDocField,
    _flags_from_verification,
    verify_2d_doc_against_pdf,
)

TAX_NUMBER = "3012345678901"


def mismatches(fields: dict[str, str], page: str) -> list[str]:
    """The DIs flagged as different from the page.

    Example:
        mismatches({"32": "EXAMFRPP"}, "BIC : AUTRFRPP") -> ["32"]
    """
    code = TwoDocData(header=None, fields=[TwoDocField(di, value) for di, value in fields.items()])
    flags = _flags_from_verification(verify_2d_doc_against_pdf(code, page))
    return [f.details["di"] for f in flags if f.code == "TWOD_DOC_FIELD_MISMATCH"]


# --- Bill number (18), tax numbers (47, 49) -----------------------------------

@pytest.mark.parametrize("di", ["18", "47", "49"])
@pytest.mark.parametrize("printed, flagged", [
    ("3012345678901", False),
    ("30 12 345 678 901", False),
    ("30\u00a012\u00a0345\u00a0678\u00a0901", False),
    ("30\u202f12\u202f345\u202f678\u202f901 C", False),       # the key letter of a tax notice
    ("n°3012345678901", False),
    ("30 12 345 678 902", True),
    ("30 12 345 687 901", True),                              # two digits swapped
    ("30 12 345 678", True),
    ("30 12 345 678 9012", True),                             # one more digit
    ("130 12 345 678 901", True),
    ("30 12 345\n678 901", True),                             # two numbers, on two lines
])
def test_a_number_printed_in_groups(di, printed, flagged):
    assert mismatches({di: TAX_NUMBER}, f"Numéro : {printed}\nTotal") == ([di] if flagged else [])


@pytest.mark.parametrize("signed, printed, flagged", [
    ("FA2024000123", "FA 2024 000123", False),
    ("FA2024000123", "FA-2024-000123", False),
    ("FA-2024-000123", "FA-2024-000123", False),
    ("FA-2024-000123", "FA 2024 000123", False),
    ("FA2024000123", "FA-2024-000124", True),
    ("FA2024000123", "FA-2023-000123", True),
    ("000123", "FA000123", False),                            # the prefix is not signed
    ("123", "FA 1234", True),
    ("---", "Facture", True),
])
def test_a_bill_number_and_its_punctuation(signed, printed, flagged):
    assert mismatches({"18": signed}, f"Facture {printed} du mois") == (["18"] if flagged else [])


# --- BIC (32) -----------------------------------------------------------------

@pytest.mark.parametrize("signed, printed, flagged", [
    ("EXAMFRPPXXX", "EXAMFRPPXXX", False),
    ("EXAMFRPPXXX", "EXAM FR PP XXX", False),
    ("EXAMFRPPXXX", "EXAMFRPP", False),
    ("EXAMFRPPXXX", "EXAM FR PP", False),
    ("EXAMFRPPXXX", "examfrpp", False),
    ("EXAMFRPP839", "EXAMFRPP", False),
    ("EXAMFRPP", "EXAMFRPPXXX", False),
    ("EXAMFRPPXXX", "EXAMFRPP Clé RIB 45", False),
    ("EXAMFRPPXXX", "AUTRFRPP", True),
    ("EXAMFRPPXXX", "AUTRFRPPXXX", True),
    ("EXAMFRPPXXX", "EXAMFR2A", True),                        # another town
    ("EXAMFRPP839", "EXAMFRPP831", True),                     # another branch
    ("EXAMFRPP839", "EXAM FR PP 831", True),
    ("EXAMFRPPXXX", "EXAMFRPP839", True),
])
def test_a_bic_with_or_without_its_branch(signed, printed, flagged):
    assert mismatches({"32": signed}, f"BIC : {printed}\nIBAN") == (["32"] if flagged else [])


# --- Birth date (69) ----------------------------------------------------------

@pytest.mark.parametrize("signed, printed, flagged", [
    ("01021990", "01/02/1990", False),
    ("01021990", "1/2/1990", False),
    ("01021990", "01.02.1990", False),
    ("01021990", "01-02-1990", False),
    ("01021990", "01 02 1990", False),
    ("01021990", "01021990", False),                          # a record that prints the raw field
    ("²²²²²²²²", "01/02/1990", True),                         # no figures: compared as a text
    ("01021990", "12/1990", True),                            # a month and its year
    ("01021990", "1er février 1990", False),
    ("01021990", "1ER FEVRIER 1990", False),
    ("01021990", "01 févr. 1990", False),
    ("15081990", "15 août 1990", False),
    ("00001990", "00/00/1990", False),                        # a day the civil registry does not know
    ("01021990", "02/01/1990", True),                         # a date keeps its order
    ("01021990", "2 janvier 1990", True),
    ("01021990", "11/02/1990", True),
    ("01021990", "11 février 1990", True),
    ("01021990", "1er mars 1990", True),
    ("01021990", "1er février 1991", True),
    ("01021990", "01.02.1991", True),
    ("01021990", "01/02/19901", True),
])
def test_a_birth_date_printed_another_way(signed, printed, flagged):
    page = f"Exemple, né le {printed} à Nantes"
    assert mismatches({"6G": "EXEMPLE", "69": signed}, page) == (["69"] if flagged else [])
