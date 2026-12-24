"""
The name signed in a 2D-Doc against the name printed on the page (#310).

The specification writes a person as title/surname/first name:
"MME/EXEMPLE/CLAIRE". A page never prints the slashes, and prints the words in
the order it likes. All the names are invented.
"""
import pytest

from src.modules.twod_doc import (
    TwoDocData,
    TwoDocField,
    _flags_from_verification,
    verify_2d_doc_against_pdf,
)

SIGNED = "MME/EXEMPLE/CLAIRE"
BILL = "Facture d'énergie\n{name}\n12 rue des Lilas\n44000 NANTES\nclaire.exemple@mail.example\n"


def mismatches(fields: dict[str, str], page: str) -> list[str]:
    """The DIs flagged as different from the page.

    Example:
        mismatches({"10": "M/DUPONT/JEAN", "25": "NANTES"}, "Jean Martin, Nantes") -> ["10"]
    """
    code = TwoDocData(header=None, fields=[TwoDocField(di, value) for di, value in fields.items()])
    flags = _flags_from_verification(verify_2d_doc_against_pdf(code, page))
    return [f.details["di"] for f in flags if f.code == "TWOD_DOC_FIELD_MISMATCH"]


@pytest.mark.parametrize("name", [
    "Mme Julie Exemple",                          # another first name
    "Mme Claire Martin",                          # another surname
    "Mme EXEMPLET Claire",                        # one more letter
    "Mme Exemple",                                # the first name is gone
    "M. Paul Exemple et Mme Claire Martin",       # the two words, of two people
    "M. Paul Exemple Mme Claire Martin",
    "Paul EXEMPLE\nClaire MARTIN",
    "Mme Julie Exemple, chez Claire Martin",
])
@pytest.mark.parametrize("fields", [{"10": SIGNED}, {"12": "CLAIRE", "13": "EXEMPLE"}],
                         ids=["one field", "two fields"])
def test_a_changed_name_is_flagged(fields, name):
    # The e-mail address of the bill still carries the true name: it does not count.
    assert mismatches({**fields, "25": "NANTES"}, BILL.format(name=name)) == ["10"]


@pytest.mark.parametrize("name", [
    "Mme Claire Exemple",
    "MME EXEMPLE CLAIRE",
    "Mme EXEMPLE Claire",
    "Madame Claire EXEMPLE",
    "Claire Exemple",                             # no title
    "Nom : EXEMPLE Prénom : Claire",
    "Nom\nEXEMPLE\nPrénom\nClaire",               # a form, one cell per line
])
@pytest.mark.parametrize("fields", [{"10": SIGNED}, {"12": "CLAIRE", "13": "EXEMPLE"}],
                         ids=["one field", "two fields"])
def test_the_same_name_printed_another_way_is_not_flagged(fields, name):
    assert mismatches({**fields, "25": "NANTES"}, BILL.format(name=name)) == []


@pytest.mark.parametrize("signed, printed", [
    ("M/SAINT-EXEMPLE/JEAN-PIERRE", "M. Jean Pierre Saint Exemple"),
    ("MLLE/D'EXEMPLE/ZOE", "Zoé d’Exemple"),
    ("M OU MME/EXEMPLE/CLAIRE", "M. et Mme Claire Exemple"),
    ("M//EXEMPLE", "M. Exemple"),
    ("SARL EXEMPLE ENERGIE", "EXEMPLE ENERGIE SARL"),
])
def test_compound_names_and_titles(signed, printed):
    assert mismatches({"10": signed}, BILL.format(name=printed)) == []


def test_a_title_signed_without_slashes_stays_required():
    # Nothing says "M" is a title there. A forged tax notice of the private corpus,
    # with the barcode of an energy bill, is only flagged by this missing word.
    assert mismatches({"10": "M EXEMPLE PAUL"}, "Client : M. Paul Exemple") == []
    assert mismatches({"10": "M EXEMPLE PAUL"}, "Client : Paul Exemple") == ["10"]


@pytest.mark.parametrize("signed, printed", [
    ("M/OU/WEI", "M. Wei Martin"),                # "OU" is a surname here, not "M ou Mme"
    ("MME//EXEMPLE", "Mme Martin\nrue Exemple"),  # a lone surname needs its title next to it
    ("///", "M. Exemple"),
])
def test_what_is_left_of_a_short_name_is_still_required(signed, printed):
    assert mismatches({"10": signed}, BILL.format(name=printed)) == ["10"]


def test_first_names_of_a_licence_record():
    fields = {"6G": "SAINT-EXEMPLE", "60": "CLAIRE/MARIE/ZOE", "69": "01021990"}
    page = "SAINT EXEMPLE\nClaire, Marie, Zoé\nné(e) le 01/02/1990"
    assert mismatches(fields, page) == []
    assert mismatches(fields, page.replace("Marie", "Julie")) == ["60"]
    assert mismatches(fields, page.replace("EXEMPLE", "MARTIN")) == ["6G"]
    assert mismatches(fields, page.replace("01/02", "02/01")) == ["69"]  # a date keeps its order
