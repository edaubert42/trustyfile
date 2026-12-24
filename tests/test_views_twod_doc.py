"""Tests for src/web/views/twod_doc.py and twod_summary.py: what a 2D-Doc shows."""

import json
from pathlib import Path

import pytest

from src.i18n import translator
from src.modules.twod_doc import FIELDS, GS, RS, US, TwoDocData, TwoDocField, parse_header, parse_twod_doc
from src.modules.twod_doc_crypto import SignatureCheck
from src.modules.twod_doc_photo import PhotoScanResult, photo_verdict
from src.web.views.common import esc
from src.web.views.twod_doc import photo_result_html, twod_pdf_panel_html
from src.web.views.twod_summary import format_field, summarize

EXAMPLES = json.loads((Path(__file__).parent / "fixtures" / "twod_doc_spec_examples.json").read_text(encoding="utf-8"))

_CODE = parse_twod_doc(
    "DC03FR000001234523450101"
    + "10" + "JEAN <script>alert(1)</script>" + GS
    + "24" + "75001" + "25" + "PARIS" + GS
    + US + "SIG"
)
# An invented tax notice: "44" is as long as it can be, so nothing ends it.
_TAX = parse_twod_doc(
    "DC04FR000001FFFF25CE2401FR" + "432,5" + GS + "44" + "2599000000017" + "45" + "2024" + "46MARTIN CLAIRE" + GS
    + "4B" + "12052025" + "4V2310" + GS + "4141250" + GS + "47" + "3009900000017" + "48MARTIN PAUL" + GS
    + "4W-145" + GS + "4X2455" + GS + US + "SIG"
)

# These tests read the French strings.
t = translator("fr")


def _decoded(status: str, confirmed: bool = False) -> PhotoScanResult:
    return PhotoScanResult(status="decoded", twod_doc=_CODE,
                           signature=SignatureCheck(status), invalid_confirmed=confirmed)


def _render(result: PhotoScanResult) -> str:
    return photo_result_html(result, *photo_verdict(result), "fr")


def _read(raw: str) -> TwoDocData:
    return parse_twod_doc(raw.replace("<GS>", GS).replace("<RS>", RS).replace("<US>", US))


# --- summarize ----------------------------------------------------------------

def test_a_tax_notice_shows_the_important_data_first():
    summary = summarize(_TAX, "fr")
    assert summary.holder == "MARTIN CLAIRE"
    assert summary.hero == ("Revenu fiscal de référence", "41\u202f250\u202f€")
    assert summary.highlights == [
        ("Impôt sur le revenu net", "2\u202f310\u202f€"), ("Retenue à la source", "2\u202f455\u202f€"),
        ("Reste à payer", "-145\u202f€"), ("Nombre de parts", "2,5"),
    ]
    assert summary.sections == [
        ("identity", [("Déclarant 2", "MARTIN PAUL")]),
        ("dates", [("Année des revenus", "2024"), ("Date de la déclaration", "12/05/2025"),
                   ("Signature du code", "01/07/2026")]),
        ("references", [("Référence de l’avis", "2599000000017"),
                        ("Numéro fiscal du déclarant 1", "3009900000017")]),
    ]


def test_an_address_is_put_back_together_line_by_line():
    summary = summarize(_read("DC03FR000001123F1636010126FR247500010MME/SPECIMEN/ANNE<GS>221 RUE DU TEST<GS>25PARIS"), "en")
    assert summary.holder == "MME SPECIMEN ANNE"
    assert summary.hero == ("Address", "1 RUE DU TEST\n75000 PARIS FR")


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_no_signed_field_is_lost(lang):
    # On every official example: each field is on the page, and something comes first.
    for example in EXAMPLES:
        code = _read(example["raw"])
        summary = summarize(code, lang)
        rows = [summary.hero, *summary.highlights, *(row for _, rows in summary.sections for row in rows)]
        shown = " | ".join([summary.holder or "", *(value for _, value in rows)])
        assert all(format_field(field, lang) in shown for field in code.fields), example["type"]


@pytest.mark.parametrize("di", [*FIELDS, "ZZ"])
def test_a_field_alone_is_shown_once(di):
    header = parse_header("DC04FR000001FFFFFFFF0101FR")
    summary = summarize(TwoDocData(header, [TwoDocField(di, "1")]), "fr")
    rows = [summary.hero, *summary.highlights, *(row for _, rows in summary.sections for row in rows)]
    assert sum(row is not None for row in rows) + (summary.holder is not None) == 1


@pytest.mark.parametrize(("di", "value", "expected"), [
    ("69", "08051942", "08/05/1942"),
    ("D3", "20210101", "01/01/2021"),            # the specification writes this field both ways
    ("69", "INCONNUE", "INCONNUE"),              # does not fit its format: as signed
    ("E1", "125E", "15/11/2012"),
    ("E8", "020220211522", "02/02/2021 à 15:22"),
    ("1D", "-1234567,5", "-1\u202f234\u202f567,50\u202f€"),
    ("5A", "0001850.00", "1\u202f850,00\u202f€"),
    ("1D", "9" * 5000, "9" * 5000),              # int() refuses it, the page must not
    ("E5", "50", "Valide"),
    ("65", "P ", "Passeport"),
    ("68", "F", "Féminin"),
    ("AG", "C", "12"),
    ("BF", "7E0", "2015-2016"),
    ("09", "0003", "3"),
])
def test_values_are_converted_for_a_reader(di, value, expected):
    assert format_field(TwoDocField(di, value), "fr") == expected


def test_a_value_cut_by_the_issuer_says_so():
    code = _read("DC04FR000001FFFFFFFF0101FR10MME/SPECIMEN/ANNE<RS>18F1")
    assert format_field(code.fields[0], "fr") == "MME SPECIMEN ANNE…"


# --- photo page ---------------------------------------------------------------

def test_barcode_text_is_escaped():
    # Barcode fields are attacker-controlled: never raw HTML.
    out = _render(_decoded("valid"))
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "75001 PARIS" in out


def test_a_confirmed_invalid_signature_is_the_only_red_card():
    assert 'data-level="alert"' in _render(_decoded("invalid", confirmed=True))
    for status in ("valid", "test_cert", "cert_not_found", "error"):
        assert 'data-level="alert"' not in _render(_decoded(status))
    assert 'data-level="alert"' not in _render(_decoded("invalid", confirmed=False))


@pytest.mark.parametrize(("status", "confirmed", "colour", "key"), [
    ("valid", False, "ok", "photo_sig_valid"),
    ("invalid", True, "alert", "photo_sig_invalid"),
    ("invalid", False, "neutral", "photo_sig_unconfirmed"),
    ("test_cert", False, "test", "photo_sig_test_cert"),
    ("cert_not_found", False, "neutral", "photo_sig_unverifiable"),
])
def test_each_verdict_has_its_colour_and_its_own_advice(status, confirmed, colour, key):
    out = _render(_decoded(status, confirmed))
    assert f'data-level="{colour}"' in out
    assert esc(t(f"{key}_title")) in out
    # "A valid signature proves..." would be false under any other verdict.
    for other in ("valid", "invalid", "unconfirmed", "test_cert", "unverifiable"):
        assert (esc(t(f"photo_sig_{other}_advice")) in out) == (key == f"photo_sig_{other}")


def test_the_card_names_who_signed():
    result = PhotoScanResult(status="decoded", twod_doc=_CODE, signature=SignatureCheck("valid", issuer="A & B"))
    assert "Signé par A &amp; B" in _render(result)


@pytest.mark.parametrize(("status", "key"), [("no_code", "photo_no_code"), ("unreadable_image", "photo_unreadable")])
def test_without_a_code_the_card_holds_the_message_alone(status, key):
    out = _render(PhotoScanResult(status=status))
    assert 'data-level="neutral"' in out
    assert esc(t(f"{key}_title")) in out and esc(t(key)) in out
    assert "tf-2d-holder" not in out and "tf-2d-advice" not in out


def test_a_field_that_breaks_the_summary_does_not_break_the_page(monkeypatch):
    import src.web.views.twod_doc as view

    monkeypatch.setattr(view, "summarize", lambda code, lang: 1 / 0)
    out = _render(_decoded("valid"))
    assert t("photo_sig_valid_title") in out          # the verdict is still there
    assert esc(t("photo_fields_error")) in out


# --- PDF results --------------------------------------------------------------

def test_no_code_no_panel():
    assert twod_pdf_panel_html([], [], "fr") == ""


def test_each_code_of_a_pdf_has_its_own_verdict():
    # An unchecked or forged code must not ride on another one's proof.
    statuses = ["valid", "malformed", "cert_not_found", "unavailable", "test_cert"]
    out = twod_pdf_panel_html([_TAX] * 5, [SignatureCheck(status) for status in statuses], "fr")
    assert out.count("MARTIN CLAIRE") == 5
    levels = [part.split('"')[0] for part in out.split('data-level="')[1:]]
    assert levels == ["ok", "alert", "neutral", "neutral", "test"]
