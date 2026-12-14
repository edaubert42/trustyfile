"""A closed establishment of an active company is not a closed company (#98).

A company that moved keeps its old SIRET on documents for a while: the
registry marks that establishment closed ("F") while the company is active.
"""
from unittest.mock import patch

import pytest

from src.extractors.pdf_extractor import PDFData, PDFMetadata
from src.modules.external import analyze_external

SIRET = "73282932000074"  # Luhn-valid


def _registry(company_state: str, establishment_state: str):
    """A mocked registry answer: the company, with the SIRET as a closed or open establishment."""
    answer = {"results": [{
        "siren": SIRET[:9],
        "nom_complet": "ACME",
        "etat_administratif": company_state,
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
