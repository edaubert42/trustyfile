"""The name of the software, erased or replaced, that an earlier version of the file still holds."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.metadata.erased_names import earlier_names, erased_names_flag
from src.scoring.modification import edited_unknown_codes
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

INKSCAPE = {"producer": "cairo 1.18.4 (https://cairographics.org)", "creator": "Inkscape 1.4 (https://inkscape.org)"}
ERASED = {"producer": "", "creator": "", "title": "Facture"}      # PyMuPDF keeps a name it is not given
ACME = {"producer": "Acme Billing 2.1", "creator": "Acme Portal"}
MARK = b"%BeginExifToolUpdate\n"


def _file(path, names, later=None, mark=b""):
    """An invoice made by the software `names`; `later`: the names a second version gives instead."""
    doc = fitz.open()
    page = doc.new_page()
    for i, line in enumerate(("FACTURE FA-2041", "Date de facture : 04/11/2026", "Total HT 100,00 EUR",
                              "TVA 20 % 20,00 EUR", "Total TTC 120,00 EUR", "Net a payer 120,00 EUR")):
        page.insert_text((60, 80 + 20 * i), line)
    doc.set_metadata(names)
    doc.save(path)
    doc.close()
    path.write_bytes(path.read_bytes().replace(b"\xc2\xb5\xc2\xb6", b"\xe2\xe3\xcf\xd3", 1))      # not the header of PyMuPDF
    if later is not None:
        path.write_bytes(path.read_bytes() + mark)
        doc = fitz.open(path)
        doc.set_metadata(later)
        doc.save(path, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
        doc.close()
    return str(path)


@pytest.mark.parametrize("later, mark, kind", [
    (ERASED, b"", "erased"),
    (ACME, MARK, "replaced"),
    ({**ACME, "creator": ""}, MARK, "erased"),
    (ACME, b"", None),          # a program may write its own name when it saves
    ({**INKSCAPE, "title": "Facture"}, MARK, None),         # only the title was changed
    (None, b"", None),                                      # one version
])
def test_the_name_an_earlier_version_holds(tmp_path, later, mark, kind):
    path = _file(tmp_path / "f.pdf", INKSCAPE, later, mark)
    now = later if later is not None else INKSCAPE
    earlier = earlier_names(path, now.get("producer"), now.get("creator"))
    assert earlier == ((INKSCAPE["producer"], INKSCAPE["creator"]) if kind else None)
    if kind:
        flag = erased_names_flag(now.get("producer"), now.get("creator"), earlier)
        assert flag.details["kind"] == kind
        for sentences in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
            assert "Inkscape 1.4" in sentences[flag.code](flag)


def test_a_name_added_or_changed_by_another_program_is_not_an_erased_one(tmp_path):
    only_added = _file(tmp_path / "a.pdf", {"producer": ACME["producer"]}, ACME, MARK)
    assert earlier_names(only_added, ACME["producer"], ACME["creator"]) is None
    # exiftool signed the second version, which kept the names; a program then saved the third
    path = _file(tmp_path / "b.pdf", INKSCAPE, {**INKSCAPE, "title": "Facture"}, MARK)
    with fitz.open(path) as doc:
        doc.set_metadata(ACME)
        doc.save(path, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    assert earlier_names(path, ACME["producer"], ACME["creator"]) is None


def test_end_marks_added_alone_do_not_hide_the_name(tmp_path):
    path = _file(tmp_path / "f.pdf", INKSCAPE, ERASED)
    with open(path, "ab") as file:
        file.write(b"%%EOF\n" * 30)
    assert earlier_names(path, None, None) == (INKSCAPE["producer"], INKSCAPE["creator"])


def test_a_file_that_never_named_its_software_hides_nothing(tmp_path):
    assert earlier_names(_file(tmp_path / "f.pdf", {}, ERASED), None, None) is None


@pytest.mark.parametrize("names, code, band", [
    ({"producer": "iLovePDF"}, "META_ONLINE_CONVERTER", "SUSPICIOUS"),
    (INKSCAPE, "META_REOPENED_IN_DRAW", "REVIEW"),
])
def test_erasing_the_name_of_an_editor_does_not_hide_it(tmp_path, names, code, band):
    result = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path / "f.pdf", names, ERASED))
    codes = {flag.code for module in result.modules for flag in module.flags}
    assert {"META_NAMES_ERASED", code} <= codes
    assert result.band == band


def test_a_document_of_unknown_type_is_capped_too():
    flag = erased_names_flag(None, None, (INKSCAPE["producer"], INKSCAPE["creator"]))
    assert edited_unknown_codes([flag], "unknown") == ["META_NAMES_ERASED"]
