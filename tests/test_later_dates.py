"""Dates in the file after its last recorded save (src/modules/structure/later_dates/__init__.py)."""

import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.dates import parse_xmp_date
from src.modules.structure.later_dates import check_later_dates
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

SAVED = "D:20260105100000+01'00'"
LATER = "D:20260126100000+01'00'"
HISTORY = ('<rdf:li stEvt:action="saved" stEvt:when="{}"/>'
           '<rdf:li><stEvt:when>2026-01-04T10:00:00Z</stEvt:when></rdf:li>')


def _file(tmp_path, change=None, saved=SAVED) -> str:
    """An invoice saved on 5 January 2026, then `change(doc, page)`."""
    doc = fitz.open()
    page = doc.new_page()
    for row, line in enumerate(["Facture 2026-1042", "Net a payer 1 200,00 EUR"] * 8):
        page.insert_text((60, 80 + 20 * row), line)
    doc.set_metadata({"producer": "Test", "creationDate": saved, "modDate": saved})
    if change:
        change(doc, page)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _found(path) -> list[tuple]:
    return [(f.details["place"], f.details["days"]) for f in check_later_dates(path)]


def _object(doc, source) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, source)
    return xref


def _attached(date):
    def change(doc, page):
        doc.embfile_add("facture.xml", b"<a/>")
        for xref in range(1, doc.xref_length()):
            if "/EmbeddedFile" in doc.xref_object(xref):
                doc.xref_set_key(xref, "Params", f"<</Size 4/CreationDate({SAVED})/ModDate({date})>>")
    return change


def _source(doc, page):
    info = int(doc.xref_get_key(-1, "Info")[1].split()[0])
    doc.xref_set_key(info, "SourceModified", f"({LATER})")


@pytest.mark.parametrize("change, place", [
    (lambda doc, page: doc.xref_set_key(page.xref, "LastModified", f"({LATER})"), "page"),
    (lambda doc, page: doc.xref_set_key(
        page.xref, "PieceInfo", f"<</Illustrator<</LastModified({LATER})/Private 1 0 R>>>>"), "page"),
    (_source, "source"),
    (_attached(LATER), "attachment"),
    (lambda doc, page: _object(doc, f"<</Producer(Test)/ModDate({LATER})>>"), "old information"),
    (lambda doc, page: doc.set_xml_metadata(HISTORY.format("2026-01-26T10:00:00+01:00")), "history"),
], ids=["page", "editor data", "source", "attachment", "old information", "history"])
def test_date_after_the_last_save(tmp_path, change, place):
    assert _found(_file(tmp_path, change)) == [(place, 21)]


def _note(doc, page):
    note = page.add_freetext_annot((60, 500, 300, 520), "a verifier")
    doc.xref_set_key(note.xref, "CreationDate", f"({LATER})")
    doc.xref_set_key(note.xref, "M", f"({LATER})")


@pytest.mark.parametrize("change", [
    None,
    _attached("D:20260106230000Z"),
    _note,
    lambda doc, page: _object(doc, f"<</Type/Sig/M({LATER})>>"),
    lambda doc, page: doc.xref_set_key(page.xref, "LastModified", "(D:20251201)"),
    lambda doc, page: (doc.xref_set_key(page.xref, "LastModified", f"({LATER})"),
                       doc.set_xml_metadata("<xmp:MetadataDate>2026-01-26T09:00:00Z</xmp:MetadataDate>")),
    lambda doc, page: doc.xref_set_key(page.xref, "LastModified", "(D:20260126+99'99')"),
], ids=["nothing", "next day", "note of a reader", "signature", "earlier", "save recorded in the XMP", "not a date"])
def test_silent(tmp_path, change):
    assert _found(_file(tmp_path, change)) == []


def test_stale_modification_date_is_one_finding(tmp_path):
    """A template's /ModDate left behind: the XMP says the same thing, once is enough."""
    def change(doc, page):
        doc.set_metadata({"producer": "Test", "creationDate": SAVED, "modDate": "D:20250110100000Z"})
        doc.set_xml_metadata("<xmp:CreateDate>2026-01-05T09:00:00Z</xmp:CreateDate>"
                             "<xmp:ModifyDate>2026-01-05T09:00:00Z</xmp:ModifyDate>")
    result = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, change))
    codes = {f.code for m in result.modules for f in m.flags}
    assert "META_IMPOSSIBLE_DATES" in codes and "STRUCT_XMP_DATE_MISMATCH" not in codes
    assert result.band == "REVIEW"


def test_thousands_of_dates_in_one_object(tmp_path):
    many = "".join(f"<</ModDate(D:2025{n})>>" for n in range(20_000))
    path = _file(tmp_path, lambda doc, page: _object(doc, f"[{many}]"))
    start = time.perf_counter()
    check_later_dates(path)
    assert time.perf_counter() - start < 10  # took 33 seconds


@pytest.mark.parametrize("saved", ["", "D:19700101000000Z"], ids=["no date", "clock never set"])
def test_no_save_to_compare_with(tmp_path, saved):
    assert _found(_file(tmp_path, _attached(LATER), saved)) == []


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 nothing"])
def test_broken_file_is_silent(tmp_path, data):
    path = tmp_path / "file.pdf"
    path.write_bytes(data)
    assert _found(str(path)) == []


def test_xmp_date_out_of_range_is_not_a_date():
    assert parse_xmp_date("0001-01-01T00:00:00+14:00") is None


def test_verdict_and_sentences(tmp_path):
    path = _file(tmp_path, lambda doc, page: doc.xref_set_key(page.xref, "LastModified", f"({LATER})"))
    result = TrustyFileAnalyzer(enable_external=False).analyze(path)
    assert result.band == "REVIEW"
    flag = next(f for m in result.modules for f in m.flags if f.code == "STRUCT_DATE_AFTER_LAST_SAVE")
    assert "2026-01-26" in SENTENCE_TEMPLATES[flag.code](flag)
    assert "26/01/2026" in SENTENCE_TEMPLATES_FR[flag.code](flag)
