"""When a closed company is a finding.

A closed establishment of an active company is not a closed company (#98): one that
moved keeps its old SIRET on documents for a while, marked closed ("F") by the registry.
A company that closed after the day of the document was open that day (#397).
"""
from unittest.mock import patch

import pytest

from src.extractors.pdf_extractor import PDFData, PDFMetadata
from src.modules.external import analyze_external
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

SIRET = "73282932000074"  # Luhn-valid


def _registry(company_state: str, establishment_state: str, closed: str | None = None):
    """A mocked registry answer: the company, with the SIRET as a closed or open establishment."""
    answer = {"results": [{
        "siren": SIRET[:9],
        "nom_complet": "ACME",
        "etat_administratif": company_state,
        "date_fermeture": closed,
        "siege": {"siret": SIRET[:9] + "00099", "etat_administratif": company_state},
        "matching_etablissements": [{"siret": SIRET, "etat_administratif": establishment_state}],
    }]}

    class Response:
        status_code = 200

        def json(self):
            return answer

    return patch("requests.get", return_value=Response())


@pytest.mark.parametrize("company, establishment, flagged", [
    ("A", "F", False),  # moved: old establishment closed, company trades
    ("C", "F", True),   # the company itself has ceased
    ("A", "A", False),
])
def test_closed_flag_follows_the_company(company, establishment, flagged):
    pdf = PDFData(file_path="t.pdf", file_hash="h", page_count=1, metadata=PDFMetadata(),
                  text_by_page=[f"ACME SAS - SIRET {SIRET}"])
    with _registry(company, establishment):
        result = analyze_external(pdf)
    codes = [f.code for f in result.flags]
    assert ("EXTERNAL_COMPANY_CLOSED" in codes) is flagged


CLOSED = "2023-12-31"


def _closed_flags(text: str, closed: str | None = CLOSED):
    pdf = PDFData(file_path="t.pdf", file_hash="h", page_count=1, metadata=PDFMetadata(), text_by_page=[text])
    with _registry("C", "F", closed):
        return [flag for flag in analyze_external(pdf).flags if flag.code == "EXTERNAL_COMPANY_CLOSED"]


@pytest.mark.parametrize("number", [f"SIRET {SIRET}", "SIREN 732 829 320", "732 829 320"])
@pytest.mark.parametrize("printed, flagged", [
    ("Facture du 15/10/2020", False),
    ("Facture du 31/12/2023", False),                       # its last day
    ("Facture du 15/10/2026", True),
    ("BULLETIN DE PAIE\nPériode : décembre 2023", False),
    ("Facture du 15/10/2020\nDuplicata imprimé le 05/01/2026", False),
    # The day of the document, not any other date
    ("Facture du 15/10/2026\nCommande du 03/05/2020", True),
    ("Facture du 15/10/2026\nContrat signé le 03/05/2020", True),
    ("Facture du 15/10/2026\nSelon devis du 03/05/2020", True),
    ("Facture du 15/10/2026\nIntervention du 02/02/2021\nUne copie est conservée", True),
    # A reminder: the only labelled date is that of the invoice it speaks of
    ("RAPPEL\n15/10/2026\nFacture du 15/10/2020", True),
])
def test_the_company_was_open_that_day(number, printed, flagged):
    assert bool(_closed_flags(f"ACME SAS - {number}\n{printed}")) is flagged


@pytest.mark.parametrize("printed, closed, flagged", [
    ("", CLOSED, True),                                     # no date on the page
    ("Facture du 15/10/2020", None, True),                  # no date in the registry
    ("Facture du 15/10/2020", "31/12/2023", True),          # one we cannot read
    ("Du 03/01/2019 au 05/03/2021, selon contrat", CLOSED, False),      # unclear, but every date is before
    ("Du 03/01/2019 au 05/03/2025, selon contrat", CLOSED, True),
])
def test_a_missing_date_clears_nobody(printed, closed, flagged):
    assert bool(_closed_flags(f"ACME SAS - SIRET {SIRET}\n{printed}", closed)) is flagged


def test_the_sentence_says_when():
    flag, = _closed_flags(f"ACME SAS - SIRET {SIRET}\nFacture du 15/10/2026")
    assert "depuis le 31/12/2023." in SENTENCE_TEMPLATES_FR[flag.code](flag)
    assert "since 2023-12-31." in SENTENCE_TEMPLATES[flag.code](flag)
    flag, = _closed_flags(f"ACME SAS - SIRET {SIRET}", closed=None)
    assert SENTENCE_TEMPLATES_FR[flag.code](flag).endswith("fermée/inactive.")
