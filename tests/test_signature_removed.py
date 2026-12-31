"""A signature removed or emptied (src/modules/structure/signatures/removed.py, issue #199).

The files are written by hand: a form, a signature field, a signature value.
tests/test_pades.py does the same to a file really signed.
"""

import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.signatures.removed import check_removed_signature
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


def test_field_to_sign_that_was_deleted(tmp_path):
    """/SigFlags 1 says that there is a field to sign, not that somebody signed."""
    assert _trace(_file(tmp_path, flags=1)) is None
    path = _file(tmp_path)
    with fitz.open(path) as doc:
        number = doc.get_new_xref()
        doc.update_object(number, "0")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm/SigFlags", f"{number} 0 R")
        doc.save(tmp_path / "indirect.pdf")
    assert _trace(str(tmp_path / "indirect.pdf")) is None


def test_usage_rights_removed(tmp_path):
    """Adobe signed the form for its reader, and a tool dropped that: nobody had signed."""
    rights = SIGNED.replace("/Filter", "/Reference[<</Type/SigRef/TransformMethod/UR3>>]/Filter")
    assert _trace(_file(tmp_path, value=rights, flags=None)) is None


def test_field_out_of_the_form_but_still_in_the_file(tmp_path):
    """Nothing leads to the field any more: it does not make the file a signed one."""
    path = _file(tmp_path, FIELD, SIGNED)
    with fitz.open(path) as doc:
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</Fields[]/SigFlags 0>>")
        doc.save(tmp_path / "unlinked.pdf", garbage=0)
    assert _trace(str(tmp_path / "unlinked.pdf")) == "value"


def test_value_that_is_not_in_the_file(tmp_path):
    assert _trace(_file(tmp_path, "<</FT/Sig/T(Signature1)/V 9999 0 R>>")) == "emptied"


def test_value_written_in_the_field(tmp_path):
    binary = SIGNED.replace("<30820101>", "<" + "3082fffe80e9" * 50 + ">")
    assert _trace(_file(tmp_path, FIELD.replace(">>", f"/V{binary}>>"))) is None
    empty = SIGNED.replace("<30820101>", "<0000>")
    assert _trace(_file(tmp_path, FIELD.replace(">>", f"/V{empty}>>"))) == "emptied"


def test_large_value_shared_by_many_fields_is_read_once(tmp_path):
    doc = fitz.open()
    doc.new_page()
    value = doc.get_new_xref()
    doc.update_object(value, f"<</Type/Sig/ByteRange[0 1 2 3]/Reason({'x' * 1_000_000})/Contents<3082>>>")
    fields = []
    for number in range(2_000):
        fields.append(doc.get_new_xref())
        doc.update_object(fields[-1], f"<</FT/Sig/T(S{number})/V {value} 0 R>>")
    kids = " ".join(f"{xref} 0 R" for xref in fields)
    doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{kids}]/SigFlags 3>>")
    path = tmp_path / "file.pdf"
    doc.save(path)
    start = time.perf_counter()
    assert _trace(str(path)) is None
    assert time.perf_counter() - start < 5


def test_name_of_the_field_on_its_parent(tmp_path):
    """The kid holds the signature, its parent says it is one: signed all the same."""
    path = _file(tmp_path, "<</T(Signature1)>>", SIGNED, catalog={"DSS": "<</Type/DSS/Certs[]>>"})
    assert _trace(path) is None


def test_certified_signature_whose_field_was_deleted(tmp_path):
    """/Perms still leads to the value: the file is not a signed one for all that."""
    path = _file(tmp_path, value=SIGNED, flags=None)
    with fitz.open(path) as doc:
        value = next(x for x in range(1, doc.xref_length()) if "/ByteRange" in doc.xref_object(x))
        doc.xref_set_key(doc.pdf_catalog(), "Perms", f"<</DocMDP {value} 0 R>>")
        doc.save(tmp_path / "certified.pdf", garbage=0)
    assert _trace(str(tmp_path / "certified.pdf")) == "value"


@pytest.mark.parametrize("signature, trace", [
    (SIGNED, None),
    ("<</Type/Sig/ByteRange[0 0 0 0]/Contents<0000>>>", "emptied"),
], ids=["signed", "emptied"])
def test_field_type_inherited_from_the_parent(tmp_path, signature, trace):
    path = _file(tmp_path, "<</T(Signature1)>>", signature)
    with fitz.open(path) as doc:
        kid = next(x for x in range(1, doc.xref_length()) if "(Signature1)" in doc.xref_object(x))
        parent = doc.get_new_xref()
        doc.update_object(parent, f"<</FT/Sig/T(Group)/Kids[{kid} 0 R]>>")
        doc.xref_set_key(kid, "Parent", f"{parent} 0 R")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{parent} 0 R]/SigFlags 3>>")
        doc.save(tmp_path / "kid.pdf")
    assert _trace(str(tmp_path / "kid.pdf")) == trace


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


def test_empty_signature_is_not_said_to_have_been_signed(tmp_path):
    """A file sent before it was signed holds an empty signature too."""
    [flag] = check_removed_signature(_file(tmp_path, FIELD, "<</Type/Sig/ByteRange[0 0 0 0]/Contents<0000>>>"))
    english, french = SENTENCE_TEMPLATES[flag.code](flag), SENTENCE_TEMPLATES_FR[flag.code](flag)
    assert "The document was signed" not in english and "sent before it was signed" in english
    assert "Le document a été signé" not in french and "envoyé avant d'être signé" in french
    assert "was emptied" not in flag.message
