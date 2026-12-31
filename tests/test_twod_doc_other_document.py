"""
A 2D-Doc issued for another kind of document than the page it is on (#313).

The header of the code names the kind of document it was issued for. All the
people, numbers and addresses are invented.
"""
import io

import pytest

from src.analyzer import TrustyFileAnalyzer
from src.kind_sentences import SENTENCES
from src.modules import twod_doc
from src.modules.twod_doc import crypto as twod_doc_crypto
from src.modules.twod_doc import GS, US, PYLIBDMTX_AVAILABLE, analyze_twod_doc, parse_twod_doc
from src.modules.twod_doc.crypto import SignatureCheck
from src.modules.twod_doc.other_document import CODE, ISSUED_FOR
from src.scoring import create_analysis_result

HOLDER = "Claire Exemple\n12 rue des Lilas\n44000 NANTES\n"
NOTICE = ("AVIS D'IMPÔT 2025\nImpôt sur le revenu\nDirection générale des finances publiques\n" + HOLDER
          + "Revenu fiscal de référence 24 310\nVotre déclaration de revenus a été prise en compte.\n")
PAYSLIP = ("BULLETIN DE PAIE\nExemple Conseil SARL\n" + HOLDER
           + "Salaire de base 2 400,00\nCotisations salariales 528,00\nNet imposable 1 930,00\nNet payé 1 872,00\n")
BILL = ("FACTURE n° 2025-0117\nExemple Énergie SAS\n" + HOLDER
        + "Total HT 80,00 €\nTVA 20 % 16,00 €\nTotal TTC 96,00 €\nIBAN sur demande\n")
STATEMENT = ("RELEVÉ DE COMPTE\nBanque Exemple\n" + HOLDER
             + "Ancien solde 310,00\nDate de valeur\nTotal des opérations 90,00\nNouveau solde 400,00\n")

PAGES = {"notice": NOTICE, "payslip": PAYSLIP, "bill": BILL, "statement": STATEMENT}
GOOD_FOR_THE_PAGE = {"TWOD_DOC_CONSISTENT", "TWOD_DOC_SIGNATURE_VALID"}


def payload(kind: str, perimeter: str = "01") -> str:
    """A 2D-Doc of this type, about the holder of the pages above."""
    message = f"10Claire Exemple{GS}2212 rue des Lilas{GS}244400025NANTES"
    return f"DC03FR00000123452345{kind}{perimeter}{message}{US}" + "A" * 103


class Pages:
    extraction_ok = True
    file_path = "invented.pdf"

    def __init__(self, *text_by_page: str):
        self.text_by_page = list(text_by_page)


@pytest.fixture
def analyse(monkeypatch):
    """analyse(pages, payloads): the module's flags, with these codes read on page `on`."""
    def run(pages: Pages, *payloads: str, on: int = 0):
        codes = [parse_twod_doc(raw) for raw in payloads]
        for code in codes:
            code.page = on
        monkeypatch.setattr(twod_doc.analyze, "PYLIBDMTX_AVAILABLE", True)
        monkeypatch.setattr(twod_doc.analyze, "scan_pdf_for_2d_doc", lambda *_, **__: codes)
        return analyze_twod_doc(pages).flags
    return run


@pytest.fixture
def valid_signature(monkeypatch):
    monkeypatch.setattr(twod_doc_crypto, "verify_twod_doc_signature",
                        lambda _: SignatureCheck("valid", "FR00", "0001"))


def codes_of(flags) -> set[str]:
    return {f.code for f in flags}


# --- Forged pages -------------------------------------------------------------

@pytest.mark.parametrize("page, kind", [
    ("notice", "01"), ("notice", "09"), ("notice", "06"), ("notice", "11"),
    ("payslip", "01"), ("payslip", "04"), ("payslip", "28"), ("payslip", "11"),
    ("bill", "04"), ("bill", "06"),
    ("statement", "04"), ("statement", "06"),
])
def test_the_code_of_another_document_is_flagged(analyse, page, kind):
    flags = analyse(Pages(PAGES[page]), payload(kind))
    found = [f for f in flags if f.code == CODE]
    assert len(found) == 1 and found[0].severity == "high"
    assert found[0].details["code_type"] == kind
    assert create_analysis_result("h", [twod_doc.ModuleResult("twod_doc", flags, 70, 1.0)],
                                  document_type="tax_document").band == "REVIEW"


def test_a_typographic_apostrophe_in_the_title_changes_nothing(analyse):
    notice = NOTICE.replace("'", "’")
    assert CODE in codes_of(analyse(Pages(notice), payload("01")))
    assert CODE not in codes_of(analyse(Pages(notice), payload("04")))


def test_a_true_bill_pasted_on_a_notice_does_not_vouch_for_it(analyse, valid_signature):
    # The forger's own bill: the signature is valid, the name and the address are theirs.
    assert codes_of(analyse(Pages(BILL), payload("01"))) == GOOD_FOR_THE_PAGE
    assert codes_of(analyse(Pages(NOTICE), payload("01"))) == {CODE}


def test_the_page_of_the_code_is_the_one_that_counts(analyse):
    # A document declared as an identity document is read on two pages.
    assert CODE in codes_of(analyse(Pages(BILL, NOTICE), payload("01"), on=1))
    assert CODE not in codes_of(analyse(Pages(NOTICE, BILL), payload("01"), on=1))


# --- Honest pages -------------------------------------------------------------

@pytest.mark.parametrize("page, kind", [
    ("notice", "02"), ("notice", "04"), ("notice", "18"), ("notice", "24"), ("notice", "27"), ("notice", "28"),
    ("payslip", "06"), ("bill", "01"), ("bill", "09"), ("statement", "11"),
    ("bill", "03"),                       # a supplier's bank details, signed, on its invoice
    ("statement", "01"),                  # a water company calls its bill a "relevé de compte"
    ("bill", "11"),                       # a bank's statement "valant facture"
    ("notice", "B4"),                     # a certified translation of a notice
])
def test_the_code_of_the_document_is_not_flagged(analyse, page, kind):
    assert CODE not in codes_of(analyse(Pages(PAGES[page]), payload(kind)))


@pytest.mark.parametrize("raw", [
    payload("00"),                      # proof of address: any document can be one
    payload("ZZ"),                      # not in our table
    payload("01", perimeter="02"),      # types are numbered per perimeter
], ids=["generic", "unknown", "other perimeter"])
def test_a_generic_or_unknown_type_is_not_flagged(analyse, raw):
    assert CODE not in codes_of(analyse(Pages(NOTICE), raw))


@pytest.mark.parametrize("page", [
    "",                                                      # a scan
    "Exemple Énergie\n" + HOLDER,                            # says nothing of what it is
    "Attestation de contrat\n" + HOLDER,                     # an attestation can carry a bill's code
    # Local taxes collect bills too: the words of a notice, not its name
    "AVIS DES SOMMES À PAYER\nDirection générale des finances publiques\nDGFIP\nCotisation eau\n" + HOLDER,
    "FACTURE\nAvis d'impôt à joindre\n" + BILL,              # names two documents at its top
], ids=["scan", "no name", "attestation", "local bill", "two names"])
def test_a_page_that_does_not_clearly_name_itself_is_not_flagged(analyse, page):
    assert CODE not in codes_of(analyse(Pages(page), payload("01")))


def test_several_documents_in_one_file(analyse):
    assert CODE not in codes_of(analyse(Pages(BILL, NOTICE), payload("01")))     # one after the other
    assert CODE not in codes_of(analyse(Pages(NOTICE, BILL), payload("04")))
    side_by_side = Pages(NOTICE + "\n" + BILL)                                   # on one sheet
    assert CODE not in codes_of(analyse(side_by_side, payload("04"), payload("01")))
    assert CODE not in codes_of(analyse(side_by_side, payload("01")))            # only one could be read


# --- The whole analysis -------------------------------------------------------

def test_every_kind_has_a_sentence():
    assert set(SENTENCES[CODE]) == set(ISSUED_FOR.values())


@pytest.mark.skipif(not PYLIBDMTX_AVAILABLE, reason="libdmtx system library not installed")
@pytest.mark.parametrize("kind, band", [("04", "GENUINE"), ("01", "REVIEW")])
def test_a_notice_with_the_code_of_a_bill_is_not_genuine(tmp_path, valid_signature, kind, band):
    import fitz
    from PIL import Image
    from pylibdmtx.pylibdmtx import encode

    symbol = encode(payload(kind).encode("latin-1"))
    picture = io.BytesIO()
    Image.frombytes("RGB", (symbol.width, symbol.height), symbol.pixels).save(picture, format="PNG")
    path = tmp_path / "notice.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((36, 60), NOTICE.splitlines(), fontsize=11)
        page.insert_image(fitz.Rect(400, 36, 520, 156), stream=picture.getvalue())
        doc.save(str(path))
    result = TrustyFileAnalyzer().analyze(str(path))
    assert result.document_type == "tax_document"
    assert (CODE in {f.code for m in result.modules for f in m.flags}) == (kind == "01")
    assert result.band == band
