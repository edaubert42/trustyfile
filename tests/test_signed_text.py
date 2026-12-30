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
PAGE = [((320, 60), "Exemple Mutuelle"), ((60, 270), "Attestation de contrat"), ((60, 300), "Madame, voici le document que vous avez demande."),
        NAME, ((320, 143), "14 rue des Tilleuls"), ((320, 156), "69003 LYON"),
        ((60, 407), "Pour valoir ce que de droit."), DATE, ((60, 433), "Le service des contrats")]
TABLE = [((left, 550 + 16 * i), text) for i, row in enumerate([("Cotisation", "126,40"), ("Garantie", "47,20"), ("Dossier", "18,30")])
         for left, text in zip((60, 400), row)]
ROW = [((60, 598), "Camille DURAND"), ((400, 598), "8 917,35")]


@pytest.mark.parametrize("retyped, severity, band", [
    ([], None, "GENUINE"), ([NAME], "low", "GENUINE"), ([DATE], "medium", "REVIEW"), (ROW, "medium", "REVIEW"),
], ids=["nothing", "the signed name", "a date the code does not sign", "a row added under the signed name"])
@pytest.mark.parametrize("held", [False, True], ids=["a font the file only names", "a font added to the file"])
def test_the_whole_analysis(tmp_path, code, retyped, severity, band, held):  # noqa: F811
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_image(fitz.Rect(36, 36, 136, 136), stream=code)
        page.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
        for text in [*PAGE, *TABLE]:
            if text not in retyped:
                page.insert_text(*text, fontname="held")
        honest = doc.tobytes()
    with fitz.open("pdf", honest) as doc:       # an editor opens the file, then writes
        if held and retyped:
            doc[0].insert_font(fontname="new", fontbuffer=fitz.Font("helv").buffer)
        for text in retyped:
            doc[0].insert_text(*text, fontname="new" if held else "helv")
        doc.save(tmp_path / "page.pdf")
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(tmp_path / "page.pdf"))
    flags = {flag.code: flag for module in result.modules for flag in module.flags}
    assert "TWOD_DOC_SIGNATURE_VALID" in flags
    assert (flags[CODE].severity if CODE in flags else None) == severity
    assert result.band == band


@pytest.mark.parametrize("name_font, date_font, date_page", [
    ("helv", "new", 0),         # the name in a font only named, the date in a font added to the file
    ("new", "helv", 0),
    ("new", "newer", 0),        # two added fonts, the date's first
    ("newer", "new", 0),
    ("helv", "helv", 1),
    ("new", "new", 1),          # the date on another page than the name
], ids=["named then added", "added then named", "two fonts, date first", "two fonts, name first",
        "named, two pages", "added, two pages"])
def test_a_signed_name_does_not_hide_a_date_written_otherwise(tmp_path, code, name_font, date_font, date_page):  # noqa: F811
    with fitz.open() as doc:
        for number in range(date_page + 1):
            page = doc.new_page()
            if number == 0:
                page.insert_image(fitz.Rect(36, 36, 136, 136), stream=code)
            page.insert_font(fontname="held", fontbuffer=fitz.Font("tiro").buffer)
            for text in [*PAGE, *TABLE]:
                if not (number == 0 and text == NAME or number == date_page and text == DATE):
                    page.insert_text(*text, fontname="held")
        honest = doc.tobytes()
    with fitz.open("pdf", honest) as doc:
        writes = [(date_page, DATE, date_font), (0, NAME, name_font)]
        if date_font == "newer":            # the font added first is numbered first
            writes.reverse()
        for number, text, font in writes:
            if font != "helv":
                doc[number].insert_font(fontname=font, fontbuffer=fitz.Font({"new": "helv", "newer": "cour"}[font]).buffer)
            doc[number].insert_text(*text, fontname=font)
        doc.save(tmp_path / "page.pdf")
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(tmp_path / "page.pdf"))
    flags = [flag for module in result.modules for flag in module.flags if flag.code == CODE]
    assert [flag.severity for flag in flags] == ["medium"]
    assert result.band == "REVIEW"


@pytest.mark.parametrize("written, signed, severity", [
    ("Mme Durand", SIGNED, "low"),
    ("M. Paul Lebœuf", ["MR/LEBOEUF/PAUL"], "low"),
    ("Madame Petit", SIGNED, "medium"),
    ("Mme Durand|69003 Lyon|:", SIGNED, "low"),
    ("Mme Durand|14/11/2026", SIGNED, "medium"),
    ("née le 01/02/1990", ["01021990"], "medium"),      # more than the value
    ("01/02/1990", ["01021990"], "low"),
    ("01/02/1991", ["01021990"], "medium"),
    ("69003", SIGNED, "low"),
    ("14", SIGNED, "medium"),                           # too short: any code holds it
    ("Mme Durand", [], "medium"),
    ("محمد", SIGNED, "medium"),                         # no letter we compare
])
def test_only_a_text_the_code_signs_is_explained(written, signed, severity):
    layout = ModuleResult("layout", [Flag("medium", CODE, "m", {"kind": "added", "written": written.split("|")})], 70, 1.0)
    codes = ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": signed}]})
    results = explain_signed_text([layout, codes])
    assert [flag.severity for flag in results[0].flags] == [severity]
    assert results[1] == codes


def test_the_issuer_signature_of_the_whole_file_excuses_it():
    flags = [Flag("medium", CODE, "m", {"kind": "added", "found": DATE[1], "page": 0, "written": [DATE[1]]}),
             Flag("medium", "STRUCT_SIGNATURE_ISSUER_VERIFIED", "nothing changed since")]
    module = ModuleResult("layout", flags, 85, 1.0)
    assert create_analysis_result("hash", [module], document_type="certificate").band == "GENUINE"
