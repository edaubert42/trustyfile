"""An e-invoice whose XML was taken out or replaced (src/modules/structure/einvoice_traces.py)."""

import hashlib
import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.einvoice_traces import check_einvoice_traces

XML = "<?xml version='1.0'?><Invoice><Total>1200,00 é</Total></Invoice>".encode()
MD5 = hashlib.md5(XML).hexdigest()
ANNOUNCED = ("<pdfaProperty:name>DocumentFileName</pdfaProperty:name>"
             "<fx:DocumentFileName>factur-x.xml</fx:DocumentFileName>")
MISSING, REPLACED = "STRUCT_EINVOICE_XML_MISSING", "STRUCT_ATTACHMENT_REPLACED"


def _file(tmp_path, attached=XML, params=None, xmp=ANNOUNCED, listed=True, name="factur-x.xml", apart=False,
          linked=False) -> str:
    """An invoice with one attached file, `params` being what is written next to it.

    Not listed: only linked to by /AF. Apart: its /EF is an object of its own.
    Linked: listed and linked to by /AF, the Factur-X layout.
    """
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
        if linked:
            spec = next(x for x in range(1, doc.xref_length()) if f"{stream} 0 R" in doc.xref_object(x))
            doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{spec} 0 R]")
        if not listed:
            doc.xref_set_key(doc.pdf_catalog(), "Names", "null")
            files = f"<</F {stream} 0 R>>"
            if apart:
                xref = doc.get_new_xref()
                doc.update_object(xref, files)
                files = f" {xref} 0 R"
            doc.xref_set_key(doc.pdf_catalog(), "AF", f"[<</Type/Filespec/F(a.xml)/EF{files}>>]")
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
    dict(attached=b"<svg/>", name="logo.svg"),
], ids=["element", "attribute", "another file left", "a logo left"])
def test_xml_announced_and_absent(tmp_path, case):
    assert _codes(_file(tmp_path, **case)) == [MISSING]


@pytest.mark.parametrize("rewrite", [
    dict(garbage=0), dict(garbage=3), dict(incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)],
    ids=["save", "full rewrite", "incremental"])
@pytest.mark.parametrize("linked", [False, True], ids=["listed", "listed and /AF"])
def test_xml_removed_with_a_library(tmp_path, rewrite, linked):
    """The removed file stays in the PDF, out of the list; /AF may still lead to it."""
    path = _file(tmp_path, linked=linked)
    with fitz.open(path) as doc:
        doc.embfile_del("factur-x.xml")
        target = path if "incremental" in rewrite else str(tmp_path / "removed.pdf")
        doc.save(target, **rewrite)
    assert _codes(target) == [MISSING]


@pytest.mark.parametrize("params", [
    f"<</CheckSum<{'0' * 31}1>>>", f"<</CheckSum({'0' * 31}1)>>", "<</Size 12>>",
], ids=["checksum", "checksum as a text", "size"])
@pytest.mark.parametrize("link", [dict(), dict(linked=True), dict(listed=False), dict(listed=False, apart=True)],
                         ids=["listed", "listed and /AF", "associated only", "/EF apart"])
def test_attached_file_replaced(tmp_path, params, link):
    assert _codes(_file(tmp_path, params=params, **link)) == [REPLACED]


@pytest.mark.parametrize("case", [
    dict(),
    dict(linked=True),
    dict(listed=False),
    dict(listed=False, apart=True),
    dict(attached=XML.decode().encode("utf-16")),
    dict(params=f"<</CheckSum<{MD5.upper()}>/Size {len(XML)}>>"),
    dict(params=f"<</CheckSum({MD5})>>"),
    dict(params=f"<</Size {len(XML.decode())}>>"),
    dict(params="<</CheckSum()/Size 9999 0 R>>"),
    dict(params="9999 0 R"),
    dict(attached=None, xmp=None),
    dict(attached=None, xmp=ANNOUNCED.split("<fx:")[0]),
], ids=["attached", "listed and /AF", "associated only", "/EF apart", "utf-16", "right checksum", "checksum as a text", "size in letters",
        "empty checksum", "values not in the file", "no e-invoice", "property described only"])
def test_silent(tmp_path, case):
    assert _codes(_file(tmp_path, **case)) == []


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 nothing"])
def test_broken_file_is_silent(tmp_path, data):
    path = tmp_path / "file.pdf"
    path.write_bytes(data)
    assert _codes(str(path)) == []


@pytest.mark.parametrize("key, value, codes", [
    ("Filter", "[/FlateDecode]", [REPLACED]),
    ("Filter", "[/ASCIIHexDecode/FlateDecode]", []),
    ("DecodeParms", "<</Predictor 12/Columns 4>>", []),
], ids=["filter in a list", "two filters", "predictor"])
def test_ways_to_pack_a_file(tmp_path, key, value, codes):
    path = _file(tmp_path, params="<</Size 12>>")
    with fitz.open(path) as doc:
        stream = next(x for x in range(1, doc.xref_length()) if "/EmbeddedFile" in doc.xref_object(x)
                      and doc.xref_is_stream(x))
        doc.xref_set_key(stream, key, value)
        doc.save(tmp_path / "packed.pdf")
    assert _codes(str(tmp_path / "packed.pdf")) == codes


def test_file_over_the_limit_is_not_judged(tmp_path, monkeypatch):
    monkeypatch.setattr("src.modules.structure.einvoice_traces.MAX_BYTES", 20)
    assert _codes(_file(tmp_path, params="<</Size 12>>")) == []


def test_hostile_files_do_not_hold_the_analysis(tmp_path):
    doc = fitz.open(_file(tmp_path, xmp=":DocumentFileName>" + " " * 20_000))
    xref = doc.get_new_xref()
    doc.update_object(xref, "[" + "(/EF<<)" * 20_000 + "]")
    doc.xref_set_key(doc.pdf_catalog(), "Extra", f"{xref} 0 R")
    doc.save(tmp_path / "hostile.pdf")
    start = time.perf_counter()
    assert _codes(str(tmp_path / "hostile.pdf")) == []
    assert time.perf_counter() - start < 10  # each took 13 seconds or more


@pytest.mark.parametrize("case", [dict(attached=None), dict(params="<</Size 12>>")], ids=["absent", "replaced"])
def test_verdict(tmp_path, case):
    assert TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, **case)).band == "REVIEW"
