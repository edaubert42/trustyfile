"""A date moved by the server that delivers the file (iText) is explained; an edit made with iText is not."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.itext_delivery import explain_delivery, is_itext_delivery
from src.models import Flag
from src.summary import get_flag_sentence

STAMPED = "PrintServer 4.1 ; modified using iText\u00ae 5.5.10 \u00a92000-2016 iText Group NV (AGPL-version)"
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


def test_the_same_file_without_the_mark_is_accused_as_before(tmp_path):
    result, [flag] = _late_flags(_statement(tmp_path / "a.pdf", signed=False))
    assert flag.severity == "high"
    assert result.forced_codes["META_DOCUMENT_MODIFIED"] == "SUSPICIOUS"


@pytest.mark.parametrize("change", [_add_stream, _add_annotation, _add_field])
def test_what_itext_writes_on_a_page_is_not_a_delivery(tmp_path, change):
    assert not is_itext_delivery(str(_statement(tmp_path / "a.pdf", change=change)), STAMPED)


def test_a_file_made_by_itext_itself_is_not_a_delivery(tmp_path):
    made = "iText\u00ae 5.5.10 \u00a92000-2016 iText Group NV"
    assert not is_itext_delivery(str(_statement(tmp_path / "a.pdf", producer=made)), made)


def test_a_save_after_or_before_itext_is_not_a_delivery(tmp_path):
    after = _statement(tmp_path / "after.pdf")
    doc = fitz.open(after)
    doc.set_metadata({**doc.metadata, "title": "x"})
    doc.saveIncr()
    doc.close()
    assert not is_itext_delivery(str(after), STAMPED)
    _sign_as_itext(after)                              # iText last, over a file saved twice
    assert not is_itext_delivery(str(after), STAMPED)


def test_a_mark_that_is_not_at_the_very_end_is_not_a_delivery(tmp_path):
    path = _statement(tmp_path / "a.pdf")
    path.write_bytes(path.read_bytes() + b"% added by another program\n")
    assert not is_itext_delivery(str(path), STAMPED)


def test_a_file_with_a_broken_table_is_not_a_delivery(tmp_path):
    path = _statement(tmp_path / "a.pdf")
    head, tail = path.read_bytes().rsplit(b"startxref", 1)
    path.write_bytes(head + b"startxref\n7\n%%EOF\n")
    assert not is_itext_delivery(str(path), STAMPED)


def test_a_field_the_form_does_not_list_is_not_a_delivery(tmp_path):
    def orphan_field(doc):
        _add_field(doc)
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "null")
    assert not is_itext_delivery(str(_statement(tmp_path / "a.pdf", change=orphan_field)), STAMPED)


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
