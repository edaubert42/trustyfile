"""A date moved by the server that delivers the file (iText, 3-Heights) is explained; an edit is not."""
import re

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.delivery import delivered_by, explain_delivery
from src.models import Flag
from src.summary import get_flag_sentence

STAMPED = "PrintServer 4.1 ; modified using iText\u00ae 5.5.10 \u00a92000-2016 iText Group NV (AGPL-version)"
SECURED = "3-Heights(TM) PDF Security Shell 7.3.1 (http://www.pdf-tools.com)"
LATE = Flag("high", "META_DOCUMENT_MODIFIED", "modified 90 days after creation", {"time_difference_hours": 2160})
FUTURE = Flag("high", "META_FUTURE_CREATION_DATE", "created in the future")


def _sign_as_itext(path):
    """Write iText's own mark where iText puts it: right before the last startxref."""
    head, tail = path.read_bytes().rsplit(b"startxref", 1)
    path.write_bytes(head + b"%iText-5.5.10\nstartxref" + tail)


def _statement(path, producer=STAMPED, change=None, signed=True, pages=2):
    doc = fitz.open()
    for number in range(pages):
        page = doc.new_page()
        page.insert_text((60, 80), f"FACTURE FA-2026-0042 page {number + 1}\nDate : 05/03/2026\n\nPrestation de conseil 413,70 EUR\n"
                                   "Total HT 413,70 EUR\nTVA 20 % 82,74 EUR\nTotal TTC 496,44 EUR", fontname="helv", fontsize=11)
        page.clean_contents()
    if change:
        change(doc)
    doc.set_metadata({"producer": producer, "creationDate": "D:20260305101010+01'00'", "modDate": "D:20260603101010+02'00'"})
    doc.save(path)
    doc.close()
    if signed:
        _sign_as_itext(path)
    return path


def _add_stream(doc):
    doc[-1].insert_text((300, 300), "9 999,00 EUR", fontname="helv", fontsize=11)


def _add_annotation(doc):
    doc[0].add_freetext_annot(fitz.Rect(300, 300, 400, 320), "9 999,00 EUR")


def _add_field(doc):
    field = fitz.Widget()
    field.field_name, field.field_type, field.rect = "total", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(300, 300, 400, 320)
    field.field_value = "9 999,00"
    doc[0].add_widget(field)


def _late_flags(path):
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(path))
    return result, [f for m in result.modules for f in m.flags if f.code == "META_DOCUMENT_MODIFIED"]


def test_a_delivered_file_is_not_accused_for_its_date(tmp_path):
    result, [flag] = _late_flags(_statement(tmp_path / "a.pdf"))
    assert flag.severity == "low"
    assert "META_DOCUMENT_MODIFIED" not in result.forced_codes
    assert "It added nothing to the pages" in get_flag_sentence(flag, "en")
    assert "Il n'a rien ajouté aux pages" in get_flag_sentence(flag, "fr")


# How the security tool, then pypdf, write the end of a file.
SECURED_END = b"trailer\n<<\n/Size %d\n/Root %d 0 R\n/Info %d 0 R\n/ID [<0A1B> <2C3D>]\n>>\nstartxref\n%d\n%%%%EOF\n"
PYPDF_END = b"trailer\n<<\n/Size %d\n/Root %d 0 R\n/Info %d 0 R\n/ID [ <0a1b> <2c3d> ]\n>>\nstartxref\n%d\n%%%%EOF\n"


def _secure(path, change=None, end=SECURED_END, producer=SECURED):
    """The file as the security tool writes it: its name alone, its own ending."""
    _statement(path, producer=producer, change=change, signed=False)
    data = path.read_bytes()
    trailer = data[data.rindex(b"trailer"):]
    numbers = [int(re.search(key + rb"\s*(\d+)", trailer)[1]) for key in (b"/Size", b"/Root", b"/Info", b"startxref")]
    path.write_bytes(data[:-len(trailer)] + end % tuple(numbers))
    return path


def test_a_file_the_security_tool_delivered_is_not_accused_for_its_date(tmp_path):
    result, [flag] = _late_flags(_secure(tmp_path / "a.pdf"))
    assert flag.severity == "low" and "META_DOCUMENT_MODIFIED" not in result.forced_codes
    assert "3-Heights PDF Security, a tool used by servers" in get_flag_sentence(flag, "en")
    assert "3-Heights PDF Security, un outil de serveur" in get_flag_sentence(flag, "fr")


@pytest.mark.parametrize("form", [
    {"change": _add_stream}, {"change": _add_annotation}, {"change": _add_field},
    {"end": PYPDF_END},                                       # keeps the producer and both dates
    {"producer": SECURED + "; modified using iText 5.5.10"},
    {"producer": "3-Heights(TM) PDF Optimization Shell 7.3.1 (http://www.pdf-tools.com)"},
], ids=["stream", "annotation", "field", "pypdf", "iText", "another tool"])
def test_a_file_changed_around_the_security_tool_is_accused(tmp_path, form):
    _, [flag] = _late_flags(_secure(tmp_path / "a.pdf", **form))
    assert flag.severity == "high"


def test_a_save_after_the_security_tool_is_not_a_delivery(tmp_path):
    path = _secure(tmp_path / "a.pdf")
    doc = fitz.open(path)
    doc.set_metadata({**doc.metadata, "title": "x"})
    doc.saveIncr()
    doc.close()
    assert not delivered_by(str(path), SECURED)


def test_the_same_file_without_the_mark_is_accused_as_before(tmp_path):
    result, [flag] = _late_flags(_statement(tmp_path / "a.pdf", signed=False))
    assert flag.severity == "high"
    assert result.forced_codes["META_DOCUMENT_MODIFIED"] == "SUSPICIOUS"


@pytest.mark.parametrize("change", [_add_stream, _add_annotation, _add_field])
def test_what_itext_writes_on_a_page_is_not_a_delivery(tmp_path, change):
    assert not delivered_by(str(_statement(tmp_path / "a.pdf", change=change)), STAMPED)


def test_a_file_made_by_itext_itself_is_not_a_delivery(tmp_path):
    made = "iText\u00ae 5.5.10 \u00a92000-2016 iText Group NV"
    assert not delivered_by(str(_statement(tmp_path / "a.pdf", producer=made)), made)


def test_a_save_after_or_before_itext_is_not_a_delivery(tmp_path):
    after = _statement(tmp_path / "after.pdf")
    doc = fitz.open(after)
    doc.set_metadata({**doc.metadata, "title": "x"})
    doc.saveIncr()
    doc.close()
    assert not delivered_by(str(after), STAMPED)
    _sign_as_itext(after)                              # iText last, over a file saved twice
    assert not delivered_by(str(after), STAMPED)


def test_a_mark_that_is_not_at_the_very_end_is_not_a_delivery(tmp_path):
    path = _statement(tmp_path / "a.pdf")
    path.write_bytes(path.read_bytes() + b"% added by another program\n")
    assert not delivered_by(str(path), STAMPED)


def test_a_file_with_a_broken_table_is_not_a_delivery(tmp_path):
    path = _statement(tmp_path / "a.pdf")
    head, tail = path.read_bytes().rsplit(b"startxref", 1)
    path.write_bytes(head + b"startxref\n7\n%%EOF\n")
    assert not delivered_by(str(path), STAMPED)


def test_a_field_the_form_does_not_list_is_not_a_delivery(tmp_path):
    def orphan_field(doc):
        _add_field(doc)
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "null")
    assert not delivered_by(str(_statement(tmp_path / "a.pdf", change=orphan_field)), STAMPED)


def test_only_the_date_is_explained_and_the_flag_of_the_caller_stays(tmp_path):
    path = str(_statement(tmp_path / "a.pdf"))
    late, future = explain_delivery([LATE, FUTURE], path, STAMPED)
    assert (late.severity, future.severity, LATE.severity) == ("low", "high", "high")
    assert late.details["time_difference_hours"] == 2160


def test_a_broken_file_explains_nothing(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\n%iText-5.5.10\nstartxref\n9\n%%EOF\n")
    assert explain_delivery([LATE], str(broken), STAMPED) == [LATE]
    assert explain_delivery([LATE], str(tmp_path / "missing.pdf"), STAMPED) == [LATE]


ADOBE = "Adobe XMP Core 9.1-c001 79.675d0f7, 2023/06/11-19:21:16"
MADE, SAVED_LATER = "2026-03-05T10:10:10+01:00", "2026-03-05T10:13:30+01:00"


def _with_adobe_library(path, toolkit=ADOBE, info="D:20260305091011Z", create=MADE, modify=MADE, metadata=MADE,
                        producer="Payroll Print 7.2"):
    """A document whose XMP was written by Adobe's library, as attributes or (create) as an element."""
    _statement(path, producer, signed=False)
    dates = "".join(f' xmp:{kind}Date="{day}"' for kind, day in (("Modify", modify), ("Metadata", metadata)) if day)
    with fitz.open(path) as doc:
        doc.set_metadata({"producer": producer, "creationDate": "D:20260305101010+01'00'", "modDate": info})
        doc.set_xml_metadata(
            f'<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{toolkit}"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description{dates}><xmp:CreateDate>{create}</xmp:CreateDate></rdf:Description></rdf:RDF></x:xmpmeta>')
        doc.save(f"{path}.pdf")
    return f"{path}.pdf"


def _editor_flags(path):
    result = TrustyFileAnalyzer(enable_external=False).analyze(path)
    return [f.code for m in result.modules for f in m.flags if f.code == "STRUCT_XMP_EDITOR_MISMATCH"]


@pytest.mark.parametrize("toolkit", [ADOBE, "Adobe XMP Core 5.6-c016 91.163616, 2018/10/29-16:58:49"])
def test_the_library_that_made_the_file_is_not_an_editor(tmp_path, toolkit):
    assert _editor_flags(_with_adobe_library(tmp_path / "a", toolkit)) == []


@pytest.mark.parametrize("case", [
    {"info": "D:20260305101330+01'00'", "modify": SAVED_LATER, "metadata": SAVED_LATER},
    {"metadata": SAVED_LATER},                       # the dates of /Info alone were set back
    {"modify": ""},                                  # a date is missing
    {"info": ""},
    {"create": "2026"},
    {"toolkit": "Adobe XMP Core 4.2.1-c043 52.372728, 2009/01/18-15:08:04"},   # what TCPDF writes, under another name
    {"modify": "2026-03-05T10:10:13+01:00"},         # three seconds are a save of their own
])
def test_an_editor_that_may_have_come_later_is_still_reported(tmp_path, case):
    assert _editor_flags(_with_adobe_library(tmp_path / "a", **case)) == ["STRUCT_XMP_EDITOR_MISMATCH"]


def test_an_editor_is_reported_when_the_xmp_of_the_file_is_broken(tmp_path):
    path = _with_adobe_library(tmp_path / "a", toolkit="Foxit PDF Editor 13")
    with fitz.open(path) as doc:
        doc.xref_set_key(doc.pdf_catalog(), "Metadata", "<</Type/Metadata>>")
        doc.save(tmp_path / "broken.pdf")
    assert _editor_flags(str(tmp_path / "broken.pdf")) == ["STRUCT_XMP_EDITOR_MISMATCH"]
