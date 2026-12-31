"""Two versions of a letter's template, under the values its 2D-Doc signs."""
import io

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.models import Flag, ModuleResult
from src.modules.twod_doc import crypto as twod_doc_crypto
from src.modules.overlay import analyze_overlay
from src.modules.twod_doc import GS, PYLIBDMTX_AVAILABLE, US, letter_template
from src.modules.twod_doc.letter_template import explain_template

CONFLICT = "OVERLAY_CONFLICTING_TEXT"
SIGNED = ["MME/DURAND/CAMILLE", "14 RUE DES TILLEULS", "69003", "LYON", "FR"]
VALUES = [((320, 130), "Mme Camille DURAND"), ((320, 146), "14 rue des Tilleuls"), ((320, 162), "69003 LYON")]

FOOTER = ((60, 780), "Exemple Mutuelle - 3 quai des Brumes 69002 Lyon - Bureau A")
OLDER = [((60, 270), "Madame, Monsieur, voici le document que vous avez demande a notre agence."),
         ((60, 300), "Nous confirmons que vous avez bien un contrat aupres de notre mutuelle."),
         ((60, 330), "Cotisation : 120,00 EUR"),
         ((60, 780), "Exemple Mutuelle - 3 quai des Brumes 69002 Lyon - Service B")]
OLDER_CITY = ((320, 162), "Votre agence 12")
BODY = [((60, 420), "Nous attestons que vous adherez a notre contrat depuis trois ans."), FOOTER]


HIDDEN, LEFT_HALF = b"0 0 5 5", b"0 0 160 842"           # what a clip leaves of the page


def _letter(tmp_path, *texts, clipped=OLDER, code=None) -> str:
    """One page: `clipped`, that nobody sees, then `texts` in this order, some with a clip of their own."""
    doc = fitz.open()
    page = doc.new_page()
    if code:
        page.insert_image(fitz.Rect(36, 36, 136, 136), stream=code)
    for place, text, *clip in [*((*older, HIDDEN) for older in clipped), *texts]:
        page.insert_text(place, text, fontsize=11)
        if clip:
            xref = page.get_contents()[-1]
            doc.update_stream(xref, b"q " + clip[0] + b" re W n " + doc.xref_stream(xref) + b" Q")
    path = tmp_path / "letter.pdf"
    doc.save(path)
    return str(path)


def _severities(path, signed=SIGNED) -> list[str]:
    code = ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": signed}] if signed else []})
    results = explain_template([analyze_overlay(extract_pdf_data(path)), code], path)
    return [flag.severity for flag in results[0].flags if flag.code == CONFLICT]


@pytest.mark.parametrize("clipped, conflicts", [(OLDER, 1), ([*OLDER, OLDER_CITY], 2)],
                         ids=["footer", "also under a signed value"])
def test_older_version_of_the_template(tmp_path, clipped, conflicts):
    path = _letter(tmp_path, *BODY, *VALUES, clipped=clipped)
    assert _severities(path) == ["low"] * conflicts
    assert _severities(path, signed=None) == ["critical"] * conflicts, "only with a valid code"


REWRITTEN = ((60, 300), "Nous confirmons que vous avez bien deux contrats aupres de notre mutuelle.")
LEGAL = (60, 795)


@pytest.mark.parametrize("texts, clipped", [
    ([REWRITTEN, *BODY, *VALUES], OLDER),
    ([*BODY, (LEGAL, "Capital de 9 000,00 EUR"), *VALUES], [*OLDER, (LEGAL, "Capital de 5 000,00 EUR")]),
    ([*BODY, (LEGAL, "Capital de 1 200 EUR"), *VALUES], [*OLDER, (LEGAL, "Capital de 12,00 EUR")]),
    ([*BODY, *VALUES, ((60, 360), "14")], [*OLDER, ((60, 360), "12")]),
    ([*BODY, *VALUES[:2], ((320, 162), "69003 LYON, contrat actif")], [*OLDER, ((320, 162), "Votre agence : Lyon Sud 2")]),
    ([*BODY, *VALUES, ((60, 330), "Cotisation : 980,00 EUR")], OLDER),
    ([*BODY, ((60, 330), "Cotisation : 980,00 EUR"), *VALUES], OLDER),
    ([*BODY, *VALUES, REWRITTEN], OLDER),
    ([*VALUES, *BODY], OLDER),
], ids=["sentence rewritten in place", "amount at the foot", "same digits at the foot", "a short signed word",
        "a signed value and more", "amount after", "amount before", "words after", "foot after the values"])
def test_a_text_typed_over_the_older_version_is_reported(tmp_path, texts, clipped):
    assert _severities(_letter(tmp_path, *texts, clipped=clipped)).count("critical") == 1


def test_text_hidden_among_the_signed_values_is_reported(tmp_path):
    """Drawn after the first signed value: somebody's own values, not the template."""
    path = _letter(tmp_path, *BODY, *VALUES[:2], (*OLDER_CITY, HIDDEN), VALUES[2])
    assert sorted(_severities(path)) == ["critical", "low"]


def test_text_partly_hidden_is_reported(tmp_path):
    """The words that are left seen are not the ones written over them."""
    path = _letter(tmp_path, ((60, 780), "Banque Nouvelle - 3 quai des Brumes 69002 Lyon - Bureau C", LEFT_HALF),
                   *BODY, *VALUES, clipped=OLDER[:2])
    assert _severities(path) == ["critical"]


def _digits(*places) -> ModuleResult:
    """What font_swaps finds when it reads the ink of another text."""
    return ModuleResult("fonts", [Flag("critical", "FONTS_TOUNICODE_DIGIT_COLLISION", "m", {
        "hits": [{"page": 0, "font": "Any", "read": "3", "shown": "8"}],
        "instances": [{"page": 0, "bbox": tuple(place)} for place in places]})], 0, 1.0)


@pytest.mark.parametrize("found, severity", [
    ("3", "low"), ("35", "critical"), ("5", "critical"), ("", "critical"), ("3" * 20, "critical"),
    ("7", "critical"),
], ids=["hidden", "one is seen", "seen", "no place", "list cut at 20", "another one is seen there"])
def test_a_digit_accused_in_the_older_version(tmp_path, found, severity):
    """The 3 of "Dossier 3" is hidden, the 5 of "Agence 5" is seen, a 7 is hidden under an 8."""
    path = _letter(tmp_path, *BODY, *VALUES, ((60, 700), "Agence 5"), ((60, 620), "Page 8"),
                   clipped=[*OLDER, ((60, 650), "Dossier 3"), ((60, 620), "Page 7")])
    with fitz.open(path) as doc:
        boxes = {chr(char[0]): char[3] for span in doc[0].get_texttrace() for char in span["chars"]
                 if 60 < char[3][0] < 130 and 600 < char[3][1] < 720}
    signed = ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": SIGNED}]})
    results = explain_template([_digits(*(boxes[digit] for digit in found)), signed], path)
    assert [flag.severity for flag in results[0].flags] == [severity]


def test_issuer_in_the_town_of_the_customer(tmp_path):
    """The town is also at the foot of the page, that the template draws first."""
    texts = [((60, 780), "Exemple Mutuelle - 3 quai des Brumes 29200 Brest - Bureau A"), *VALUES[:2],
             ((320, 162), "29200 BREST")]
    older = [*OLDER[:3], ((60, 780), "Exemple Mutuelle - 3 quai des Brumes 29200 Brest - Service B")]
    path = _letter(tmp_path, BODY[0], *texts, clipped=older)
    assert _severities(path, [*SIGNED[:2], "29200", "BREST"]) == ["low"]


def test_two_codes_on_one_page(tmp_path):
    """The values of both count, whatever their order."""
    path = _letter(tmp_path, *BODY, *VALUES)
    for codes in ([SIGNED[:2], SIGNED[2:]], [SIGNED, ["PETIT/JEANNE"]]):
        severities = []
        for order in (codes, codes[::-1]):
            code = ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": v} for v in order]})
            results = explain_template([analyze_overlay(extract_pdf_data(path)), code], path)
            severities.append([flag.severity for flag in results[0].flags if flag.code == CONFLICT])
        assert severities == ([["low"]] * 2 if codes[0] == SIGNED[:2] else [["critical"]] * 2)


def test_a_huge_page_is_not_read(tmp_path, monkeypatch):
    monkeypatch.setattr(letter_template, "_MAX_CHARACTERS", 100)
    assert _severities(_letter(tmp_path, *BODY, *VALUES)) == ["critical"]


def test_only_one_value_hidden_is_reported(tmp_path):
    """The name of somebody else, clipped away under the signed one: not a whole version."""
    path = _letter(tmp_path, *BODY, *VALUES, clipped=[((320, 130), "M. Hugo MOREAU-PETIT")])
    assert _severities(path) == ["critical"]


@pytest.mark.parametrize("over", [((60, 420), "Nous attestons que vous adherez a notre contrat depuis neuf ans."),
                                  ((320, 130), "Mme Julie DURANTON")], ids=["words", "name"])
def test_a_text_typed_over_one_that_is_seen_is_reported(tmp_path, over):
    assert sorted(_severities(_letter(tmp_path, *BODY, over, *VALUES))) == ["critical", "low"]
    assert sorted(_severities(_letter(tmp_path, *BODY, *VALUES, over))) == ["critical", "low"]


@pytest.mark.parametrize("signed", [["PETIT/JEANNE", *SIGNED[1:]], ["69003"], ["FR", "12"]],
                         ids=["a value not on the page", "one value", "short values"])
def test_the_values_must_be_found_on_the_page(tmp_path, signed):
    assert _severities(_letter(tmp_path, *BODY, *VALUES), signed) == ["critical"]


def test_unreadable_file_changes_nothing(tmp_path):
    results = [analyze_overlay(extract_pdf_data(_letter(tmp_path, *BODY, *VALUES))),
               ModuleResult("twod_doc", [], 100, 1.0, {"signed": [{"page": 0, "values": SIGNED}]})]
    assert explain_template(results, str(tmp_path / "missing.pdf")) == results


@pytest.fixture()
def code(monkeypatch) -> bytes:
    """The picture of a 2D-Doc with SIGNED, whose signature is taken for valid."""
    if not PYLIBDMTX_AVAILABLE:
        pytest.skip("libdmtx system library not installed")
    from PIL import Image
    from pylibdmtx.pylibdmtx import encode

    monkeypatch.setattr(twod_doc_crypto, "verify_twod_doc_signature", lambda td: twod_doc_crypto.SignatureCheck(
        status="valid", ca_id="FR00", cert_id="0001"))
    fields = "10" + SIGNED[0] + GS + "22" + SIGNED[1] + GS + "24" + SIGNED[2] + "25" + SIGNED[3] + GS + "26" + SIGNED[4]
    drawn = encode(("DC03FR000001234523450001" + fields + US + "A" * 103).encode("latin-1"))
    picture = io.BytesIO()
    Image.frombytes("RGB", (drawn.width, drawn.height), drawn.pixels).save(picture, format="PNG")
    return picture.getvalue()


@pytest.mark.parametrize("forged", [False, True])
def test_the_whole_analysis(tmp_path, code, forged):
    added = [((60, 420), "Nous attestons que vous adherez a notre contrat depuis neuf ans.")] if forged else []
    path = _letter(tmp_path, *BODY, *VALUES, *added, code=code)
    result = TrustyFileAnalyzer(enable_external=False).analyze(path)
    flags = [flag for module in result.modules for flag in module.flags]
    assert "TWOD_DOC_SIGNATURE_VALID" in {flag.code for flag in flags}, {flag.code for flag in flags}
    assert sorted(flag.severity for flag in flags if flag.code == CONFLICT) == ["critical", "low"][not forged:]
    assert (result.band == "GENUINE") is not forged
