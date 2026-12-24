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


@pytest.mark.parametrize("fields", [{"10": "M/EXEMPLE/HENRY"}, {"12": "HENRY", "13": "EXEMPLE"}],
                         ids=["one field", "two fields"])
@pytest.mark.parametrize("printed, flagged", [
    ("M. H. Exemple", False),
    ("M H EXEMPLE", False),
    ("M.H. EXEMPLE", False),
    ("Monsieur Henry Paul Exemple", False),
    ("M. Henry P. EXEMPLE", False),
    ("M. Henry-Paul Exemple", False),
    ("M. P. Exemple", True),                      # another initial
    ("M. Exemple", True),                         # "M" is a title, not a first name
    ("M. H. Martin", True),
    ("M. Paul Exemple", True),
    ("M. Hugo Exemple", True),                    # the same initial, and another first name
    ("M. Paul Henry Martin", True),
    ("M. Paul Henri Exemple", True),
    ("H. Exemple", True),                         # no title: could be anything
    ("M. Henry et Paul Exemple", True),           # two people
    ("M. Henry chez Exemple", True),
    ("M. Henry Martin, 12 rue Exemple", True),
    ("M. Henry Martin\nExemple", True),
    ("M. Paul Exemple\nTitulaire : M. H. Exemple", True),    # one of the two was changed
    ("Paul EXEMPLE\nTitulaire : M. H. EXEMPLE", True),
    ("M. EXEMPLE Paul\nTitulaire : M. H. EXEMPLE", True),
    ("M. Paul Exemple-Martin\nTitulaire : M. H. Exemple", True),
    ("M. H. Exemple-Martin", True),
])
def test_an_initial_or_one_more_first_name(fields, printed, flagged):
    page = f"Facture d'énergie\n{printed}\n44000 NANTES\nh.exemple@mail.example\n"
    assert mismatches({**fields, "25": "NANTES"}, page) == (["10"] if flagged else [])


@pytest.mark.parametrize("signed", [{"10": "M/EXEMPLE/HENRY"}, {"11": "M.", "12": "HENRY", "13": "EXEMPLE"}])
def test_an_initial_keeps_the_signed_title(signed):
    assert mismatches(signed, "Client : Monsieur H. Exemple") == []
    assert mismatches(signed, "Client : Mme H. Exemple") == ["10"]


def test_an_initial_needs_to_know_which_word_is_the_first_name():
    assert mismatches({"10": "M EXEMPLE HENRY"}, "Client : M. H. Exemple") == ["10"]
    assert mismatches({"10": "M/EXEMPLE"}, "Client : M. H. Exemple") == ["10"]
    assert mismatches({"10": "MME/SAINT-EXEMPLE/MARIE-ZOE"}, "Client : Mme M. Saint Exemple") == []
    assert mismatches({"10": "MME/EXEMPLE/MARIE"}, "Client : Mme Exemple, M. Exemple") == ["10"]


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


# --- Account holder, taxpayers, recipient and co-holders (#314) ---------------

IBAN, BIC = "FR7630006000011234567890189", "AGRIFRPP"
RIB = f"Relevé d'identité bancaire\nTitulaire du compte : {{name}}\nIBAN : {IBAN}\nBIC : {BIC}\n"
TWO_HOLDERS = "M EXEMPLE HENRY ET MME SPECIMEN NATACHA"  # as in the specification


def rib_mismatches(signed: str, printed: str) -> list[str]:
    """The DIs flagged on bank details signed for `signed` and printed for `printed`."""
    return mismatches({"30": signed, "31": IBAN, "32": BIC}, RIB.format(name=printed))


@pytest.mark.parametrize("signed, printed", [
    ("M/EXEMPLE/HENRY", "M. Paul Martin"),
    ("M/EXEMPLE/HENRY", "M. Henry Martin"),
    ("M/EXEMPLE/HENRY", "M. Paul Exemple"),
    ("M EXEMPLE HENRY", "M. Paul Exemple"),
    ("M EXEMPLE HENRY", "Paul Exemple\nHenry Martin"),        # the two words, of two people
    ("M EXEMPLE HENRY", "Paul Exemple et Henry Martin"),
    ("M EXEMPLE HENRY", "M. Paul Exemple M. Henry Martin"),
    (TWO_HOLDERS, "M. Henry Specimen et Mme Natacha Martin"),
    (TWO_HOLDERS, "M. Henry Exemple et Mme Julie Specimen"),
    (TWO_HOLDERS, "M. Paul Exemple et Mme Natacha Specimen"),
    (TWO_HOLDERS, "M. Henry Exemple"),                        # a holder is gone
    ("M OU MME EXEMPLE HENRY", "M ou Mme Martin Henry"),
    ("SARL EXEMPLE ET FILS", "SARL Martin et Fils"),
    ("SARL EXEMPLE ET FILS", "SARL Exemple et Frères"),
])
def test_a_changed_account_holder_is_flagged(signed, printed):
    assert rib_mismatches(signed, printed) == ["30"]


@pytest.mark.parametrize("signed, printed", [
    ("M/EXEMPLE/HENRY", "M. Henry Exemple"),
    ("M EXEMPLE HENRY", "Monsieur Henry EXEMPLE"),            # any order, any title
    ("M EXEMPLE HENRY", "EXEMPLE Henry"),
    ("HENRY EXEMPLE M", "M. EXEMPLE Henry"),
    ("M/OU/WEI", "M. Wei Ou"),                                # "OU" is a surname here
    (TWO_HOLDERS, "M EXEMPLE HENRY ET MME SPECIMEN NATACHA"),
    (TWO_HOLDERS, "M. Henry Exemple ou Mme Natacha Specimen"),
    (TWO_HOLDERS, "M. Henry Exemple\nMme Natacha Specimen"),
    ("M EXEMPLE HENRY ET MME EXEMPLE NATACHA", "M. et Mme Henry et Natacha Exemple"),
    ("M ET MME EXEMPLE HENRY ET NATACHA", "M. Henry Exemple\nMme Natacha Exemple"),
    ("M OU MME EXEMPLE HENRY", "M ou Mme Exemple Henry"),
    ("SARL EXEMPLE ET FILS", "SARL Exemple & Fils"),
    ("M D EXEMPLE HENRY", "M. Henry d'Exemple"),
    ("M DEXEMPLE HENRY", "M. Henry d’Exemple"),               # the issuer drops the punctuation
])
def test_an_honest_account_holder_is_not_flagged(signed, printed):
    assert rib_mismatches(signed, printed) == []


def test_unchanged_bank_details_stay_consistent():
    code = TwoDocData(header=None, fields=[TwoDocField("30", "M/EXEMPLE/HENRY"), TwoDocField("31", IBAN)])
    flags = _flags_from_verification(verify_2d_doc_against_pdf(code, RIB.format(name="M. Henry Exemple")))
    assert [(f.code, f.details["fields_compared"]) for f in flags] == [("TWOD_DOC_CONSISTENT", 2)]


NOTICE_FIELDS = {"46": "EXEMPLE JEAN", "47": "3000000000001", "48": "SPECIMEN MARIE", "49": "3000000000002"}
NOTICE = "Impôt sur les revenus\nDéclarant 1 : 3000000000001\nDéclarant 2 : 3000000000002\n{names}\n12 RUE DES LILAS\n"


@pytest.mark.parametrize("names, flagged", [
    ("EXEMPLE JEAN\nOU SPECIMEN MARIE", []),                  # the layout of a real notice
    ("M EXEMPLE JEAN\nOU MME SPECIMEN MARIE", []),
    ("M. Jean EXEMPLE et Mme Marie SPECIMEN", []),
    ("M OU MME EXEMPLE JEAN", []),                            # before 2020: one name for the couple
    ("EXEMPLE PAUL\nOU SPECIMEN MARIE", ["46"]),
    ("MARTIN JEAN\nOU SPECIMEN MARIE", ["46"]),
    ("EXEMPLE JEAN\nOU SPECIMEN JULIE", ["48"]),
    ("EXEMPLE JEAN", ["48"]),                                 # the second taxpayer is gone
    ("EXEMPLE JEANNOT\nOU SPECIMEN MARIELLE", ["46", "48"]),  # the signed names, made longer
    ("MARTIN PAUL\nOU MARTIN JULIE", ["46", "48"]),
    ("M OU MME EXEMPLE PAUL", ["46", "48"]),                  # one name, and not the signed one
    ("M ET MME EXEMPLE JEAN ET JULIE", ["48"]),               # both printed: not one name for the couple
    ("M. et Mme Jean & Julie EXEMPLE", ["48"]),
])
def test_taxpayers_of_a_tax_notice(names, flagged):
    assert mismatches(NOTICE_FIELDS, NOTICE.format(names=names)) == flagged


@pytest.mark.parametrize("fields", [
    {"14": "M/EXEMPLE/PAUL", "1M": "MME/EXEMPLE/CLAIRE"},
    {"16": "PAUL", "17": "EXEMPLE", "1O": "CLAIRE", "1P": "EXEMPLE"},
], ids=["one field", "two fields"])
@pytest.mark.parametrize("printed, flagged", [
    ("M. Paul Exemple\nMme Claire Exemple", []),
    ("M. et Mme Paul et Claire Exemple", []),
    ("M. et Mme Exemple Paul et Claire", []),
    ("M. Paul Martin\nMme Claire Exemple", ["14"]),
    ("M. Paul Exemple\nMme Claire Martin", ["1M"]),
    ("M. Paul Exemple et Mme Claire Martin", ["1M"]),
    ("M. et Mme Paul et Julie Exemple", ["1M"]),
    ("M. et Mme Exemple Paul et Julie", ["1M"]),
])
def test_recipients_of_a_bill(fields, printed, flagged):
    assert mismatches({**fields, "25": "NANTES"}, BILL.format(name=printed)) == flagged


@pytest.mark.parametrize("fields", [{"1I": "M/EXEMPLE/PAUL"}, {"1K": "PAUL", "1L": "EXEMPLE"}],
                         ids=["one field", "two fields"])
def test_co_beneficiary(fields):
    fields = {"10": SIGNED, **fields}
    assert mismatches(fields, BILL.format(name="Mme Claire Exemple\nM. Paul Exemple")) == []
    assert mismatches(fields, BILL.format(name="Mme Claire Exemple\nM. Paul Martin")) == ["1I"]


@pytest.mark.parametrize("field", [
    TwoDocField("46", "EXEMPLE MARIE CHRIST", truncated=True),
    TwoDocField("46", "EXEMPLE DE LA SPECIMENERIE MARIE CHRIS"),   # 38 characters, the longest allowed
])
def test_a_name_cut_by_the_issuer_is_not_compared(field):
    code = TwoDocData(header=None, fields=[field])
    assert verify_2d_doc_against_pdf(code, "EXEMPLE MARIE CHRISTINE").comparisons == []


@pytest.mark.parametrize("fields, printed, changed", [
    ({"10": "MME EXEMPLE CLAIRE ET MARI"}, "Mme Exemple Claire et Marie", "Mme Exemple Julie et Marie"),
    ({"10": "MME/EXEMPLE/MARI"}, "Mme Marie Exemple", "Mme Claire Exemple"),
    ({"10": "MME/MARTIN/MART"}, "Mme Martine Martin", "Mme Claire Martin"),
    ({"12": "CLAIRE", "13": "EXEMPL"}, "Mme Claire Exemple", "Mme Claire Martin"),
    ({"60": "PAUL/MARI"}, "Paul Marie", "Paul Claire"),
    ({"6G": "SPECIMEN EXEMPL"}, "Specimen Exemple", "Specimen Martin"),
])
def test_the_last_word_of_a_cut_name_may_go_on_on_the_page(fields, printed, changed):
    last = list(fields)[-1]  # the field that was cut

    def flagged(name: str, cut: bool) -> list[str]:
        code = TwoDocData(header=None, fields=[
            TwoDocField("69", "01021990"),                    # tells that the page shows the holder
            *(TwoDocField(di, value, truncated=cut and di == last) for di, value in fields.items())])
        result = verify_2d_doc_against_pdf(code, f"{name}\nNé le 01/02/1990")
        return [c.di for c in result.comparisons if not c.match]

    expected = ["10"] if last == "13" else [last]
    assert flagged(printed, cut=True) == []
    assert flagged(changed, cut=True) == expected             # another word is not the rest of it
    assert flagged(printed, cut=False) == expected            # not cut: whole words only


def test_a_name_of_the_longest_length_may_be_cut_too():
    name = "MME EXEMPLE DE LA SPECIMENERIE MARIE-CHRISTINE"
    assert mismatches({"10": name[:38]}, name) == []          # "... MARIE-C"
    assert mismatches({"10": name[:35]}, name) == ["10"]      # "... MARI", under the limit: not cut


def test_a_page_without_text_says_nothing_of_a_name():
    code = TwoDocData(header=None, fields=[TwoDocField("30", "M/EXEMPLE/HENRY")])
    assert verify_2d_doc_against_pdf(code, " \n").comparisons == []
