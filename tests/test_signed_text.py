"""A retyped text on a page whose 2D-Doc is valid (#444): excused only when the code signs it."""

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.models import Flag, ModuleResult
from src.modules.twod_doc.signed_text import explain_signed_text
from src.scoring import create_analysis_result
from tests.test_letter_template import SIGNED, code  # noqa: F401 (fixture)

CODE = "LAYOUT_VALUE_APART"
NAME, DATE = ((320, 130), "Mme Camille DURAND"), ((60, 420), "Fait a Lyon le 14/11/2026")
PAGE = [((60, 270), "Attestation de contrat"), ((60, 300), "Madame, voici le document que vous avez demande."),
        NAME, ((320, 143), "14 rue des Tilleuls"), ((320, 156), "69003 LYON"),
        ((60, 407), "Pour valoir ce que de droit."), DATE, ((60, 433), "Le service des contrats")]


@pytest.mark.parametrize("retyped, severity, band", [
    (None, None, "GENUINE"), (NAME, "low", "GENUINE"), (DATE, "medium", "REVIEW"),
], ids=["nothing", "the signed name", "a date the code does not sign"])
def test_the_whole_analysis(tmp_path, code, retyped, severity, band):  # noqa: F811
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_image(fitz.Rect(36, 36, 136, 136), stream=code)
        page.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
        for text in PAGE:
            if text != retyped:
                page.insert_text(*text, fontname="held")
        if retyped:                             # in a font the file only names
            page.insert_text(*retyped)
        doc.save(tmp_path / "page.pdf")
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(tmp_path / "page.pdf"))
    flags = {flag.code: flag for module in result.modules for flag in module.flags}
    assert "TWOD_DOC_SIGNATURE_VALID" in flags
    assert (flags[CODE].severity if CODE in flags else None) == severity
    assert result.band == band


@pytest.mark.parametrize("found, signed, severity", [
    ("Mme Durand", SIGNED, "low"),
    ("née le 01/02/1990", ["01021990"], "medium"),      # more than the value
    ("01/02/1990", ["01021990"], "low"),
    ("01/02/1991", ["01021990"], "medium"),
    ("69003", SIGNED, "low"),
    ("14", SIGNED, "medium"),                           # too short: any code holds it
    ("Mme Durand", [], "medium"),
    ("محمد", SIGNED, "medium"),                         # no letter we compare
])
def test_only_a_text_the_code_signs_is_explained(found, signed, severity):
    layout = ModuleResult("layout", [Flag("medium", CODE, "m", {"kind": "added", "found": found, "page": 0})], 70, 1.0)
    codes = ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": signed}]})
    results = explain_signed_text([layout, codes])
    assert [flag.severity for flag in results[0].flags] == [severity]
    assert results[1] == codes


def test_the_issuer_signature_of_the_whole_file_excuses_it():
    flags = [Flag("medium", CODE, "m", {"kind": "added", "found": DATE[1], "page": 0}),
             Flag("medium", "STRUCT_SIGNATURE_ISSUER_VERIFIED", "nothing changed since")]
    module = ModuleResult("layout", flags, 85, 1.0)
    assert create_analysis_result("hash", [module], document_type="certificate").band == "GENUINE"
