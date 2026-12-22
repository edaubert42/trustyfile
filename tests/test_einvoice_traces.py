"""An e-invoice whose XML was taken out or replaced (src/modules/einvoice_traces.py)."""

import hashlib

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.einvoice_traces import check_einvoice_traces

XML = "<?xml version='1.0'?><facture><total>1200,00 é</total></facture>".encode()
MD5 = hashlib.md5(XML).hexdigest()
ANNOUNCED = ("<pdfaProperty:name>DocumentFileName</pdfaProperty:name>"
             "<fx:DocumentFileName>factur-x.xml</fx:DocumentFileName>")
MISSING, REPLACED = "STRUCT_EINVOICE_XML_MISSING", "STRUCT_ATTACHMENT_REPLACED"


def _file(tmp_path, attached=XML, params=None, xmp=ANNOUNCED, listed=True, name="factur-x.xml") -> str:
    """An invoice with one attached file, `params` being what is written next to it."""
    doc = fitz.open()
    page = doc.new_page()
    for row, line in enumerate(["Facture 2026-1042", "Net a payer 1 200,00 EUR"] * 8):
        page.insert_text((60, 80 + 20 * row), line)
    if attached is not None:
        doc.embfile_add(name, attached)
        stream = next(x for x in range(1, doc.xref_length()) if "/EmbeddedFile" in doc.xref_object(x)
                      and doc.xref_is_stream(x))
        if params is not None:
            doc.xref_set_key(stream, "Params", params)
        if not listed:
            doc.xref_set_key(doc.pdf_catalog(), "Names", "null")
            doc.xref_set_key(doc.pdf_catalog(), "AF", f"[<</Type/Filespec/F(a.xml)/EF<</F {stream} 0 R>>>>]")
    if xmp:
        doc.set_xml_metadata(xmp)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _codes(path) -> list[str]:
    return [f.code for f in check_einvoice_traces(path)]


@pytest.mark.parametrize("case", [
    dict(attached=None),
    dict(attached=None, xmp='<rdf:Description fx:DocumentFileName="factur-x.xml"/>'),
    dict(attached=b"%PDF-1.7 general terms", name="cgv.pdf"),
], ids=["element", "attribute", "another file left"])
def test_xml_announced_and_absent(tmp_path, case):
    assert _codes(_file(tmp_path, **case)) == [MISSING]


@pytest.mark.parametrize("params", [
    f"<</CheckSum<{'0' * 31}1>>>", f"<</CheckSum({'0' * 31}1)>>", "<</Size 12>>",
], ids=["checksum", "checksum as a text", "size"])
@pytest.mark.parametrize("listed", [True, False], ids=["listed", "associated only"])
def test_attached_file_replaced(tmp_path, params, listed):
    assert _codes(_file(tmp_path, params=params, listed=listed)) == [REPLACED]


@pytest.mark.parametrize("case", [
    dict(),
    dict(listed=False),
    dict(attached=XML.decode().encode("utf-16")),
    dict(params=f"<</CheckSum<{MD5.upper()}>/Size {len(XML)}>>"),
    dict(params=f"<</CheckSum({MD5})>>"),
    dict(params=f"<</Size {len(XML.decode())}>>"),
    dict(params="<</CheckSum()/Size 9999 0 R>>"),
    dict(params="9999 0 R"),
    dict(attached=None, xmp=None),
    dict(attached=None, xmp=ANNOUNCED.split("<fx:")[0]),
], ids=["attached", "associated only", "utf-16", "right checksum", "checksum as a text", "size in letters",
        "empty checksum", "values not in the file", "no e-invoice", "property described only"])
def test_silent(tmp_path, case):
    assert _codes(_file(tmp_path, **case)) == []


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 nothing"])
def test_broken_file_is_silent(tmp_path, data):
    path = tmp_path / "file.pdf"
    path.write_bytes(data)
    assert _codes(str(path)) == []


@pytest.mark.parametrize("case", [dict(attached=None), dict(params="<</Size 12>>")], ids=["absent", "replaced"])
def test_verdict(tmp_path, case):
    assert TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, **case)).band == "REVIEW"
