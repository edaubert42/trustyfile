"""A signature removed or emptied (src/modules/signature_removed.py, issue #199).

The files are written by hand: a form, a signature field, a signature value.
tests/test_pades.py does the same to a file really signed.
"""

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.signature_removed import check_removed_signature
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

SIGNED = "<</Type/Sig/Filter/Adobe.PPKLite/ByteRange[0 840 960 240]/Contents<30820101>>>"


def _file(tmp_path, field=None, value=None, attach=True, flags=3, catalog=None) -> str:
    """An invoice with a form. `field`: its signature field, `value`: its signature."""
    doc = fitz.open()
    page = doc.new_page()
    for row, line in enumerate(["ATELIER MODELE SAS - 12 rue des Lilas, 21000 Dijon", "Facture n° 2026-1042",
                                "Date de la facture : 12/05/2026", "Total TTC 1 200,00 EUR"]):
        page.insert_text((50, 80 + 24 * row), line)
    fields = ""
    if value:
        signature = doc.get_new_xref()
        doc.update_object(signature, value)
    if field:
        xref = doc.get_new_xref()
        doc.update_object(xref, field.replace(">>", f"/V {signature} 0 R>>") if value and attach else field)
        fields = f"{xref} 0 R"
    if flags is not None:
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{fields}]/SigFlags {flags}>>")
    for key, content in (catalog or {}).items():
        doc.xref_set_key(doc.pdf_catalog(), key, content)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _trace(path: str) -> str | None:
    flags = check_removed_signature(path)
    assert all((f.code, f.severity) == ("STRUCT_SIGNATURE_REMOVED", "critical") for f in flags)
    return flags[0].details["trace"] if flags else None


FIELD = "<</FT/Sig/T(Signature1)>>"


@pytest.mark.parametrize("value", [
    "<</Type/Sig/ByteRange[0 0 0 0]/Contents<30820101>>>",
    "<</Type/Sig/Contents<30820101>>>",
    "<</Type/Sig/ByteRange[0 840 960 240]/Contents<0000000000>>>",
    "<</Type/Sig/ByteRange[0 840 960 240]/Contents<>>>",
    "<</Type/Sig/ByteRange[0 840 960 240]>>",
], ids=["range of zeros", "no range", "value of zeros", "empty value", "no value"])
def test_emptied(tmp_path, value):
    assert _trace(_file(tmp_path, FIELD, value)) == "emptied"


def test_removed(tmp_path):
    assert _trace(_file(tmp_path)) == "form"
    assert _trace(_file(tmp_path, flags=None, catalog={"DSS": "<</Type/DSS/Certs[]>>"})) == "certificates"
    assert _trace(_file(tmp_path, flags=None, catalog={"Perms": "<</DocMDP 999 0 R>>"})) == "permissions"
    assert _trace(_file(tmp_path, FIELD, SIGNED, attach=False)) == "value"


def test_honest_files_are_silent(tmp_path):
    assert _trace(_file(tmp_path, flags=None)) is None                    # never signed
    assert _trace(_file(tmp_path, flags=0)) is None
    assert _trace(_file(tmp_path, FIELD)) is None                         # still to be signed
    assert _trace(_file(tmp_path, FIELD, SIGNED)) is None                 # signed
    old = SIGNED.replace("<30820101>", "<0481800A>")                      # adbe.x509.rsa_sha1
    assert _trace(_file(tmp_path, FIELD, old)) is None
    # A form a reader may fill in and save: signed by Adobe, not by a person.
    assert _trace(_file(tmp_path, flags=None, catalog={"Perms": "<</UR3 " + SIGNED + ">>"})) is None


def test_name_of_the_field_on_its_parent(tmp_path):
    """The kid holds the signature, its parent says it is one: signed all the same."""
    path = _file(tmp_path, "<</T(Signature1)>>", SIGNED, catalog={"DSS": "<</Type/DSS/Certs[]>>"})
    assert _trace(path) is None


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 nothing"])
def test_broken_file_is_silent(tmp_path, data):
    path = tmp_path / "file.pdf"
    path.write_bytes(data)
    assert check_removed_signature(str(path)) == []


def test_verdict_and_sentences(tmp_path):
    for options in ({}, {"field": FIELD, "value": "<</Type/Sig/ByteRange[0 0 0 0]/Contents<0000>>>"}):
        result = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, **options))
        flags = {f.code: f for m in result.modules for f in m.flags}
        assert result.band in ("REVIEW", "SUSPICIOUS")
        # "Unreadable signature" would count as a signed document.
        assert not {"STRUCT_SIGNATURE_UNVERIFIABLE", "STRUCT_SIGNATURE_UNVERIFIED"} & set(flags)
        flag = flags["STRUCT_SIGNATURE_REMOVED"]
        assert "signature" in SENTENCE_TEMPLATES[flag.code](flag)
        assert "signature" in SENTENCE_TEMPLATES_FR[flag.code](flag)
