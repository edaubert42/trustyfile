"""The dates of a Word document, copied by Aspose.Words, are no edit; a file saved again is one."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.summary import get_flag_sentence

ASPOSE, WORD = "Aspose.Words for .NET 21.5.0", "Microsoft Office Word"
SAME, OTHER = "[<A1B2C3D4> <A1B2C3D4>]", "[<A1B2C3D4> <99887766>]"


def _late_flag(tmp_path, producer=ASPOSE, creator=WORD, identifiers=SAME, saved_again=False, broken=False):
    doc = fitz.open()
    doc.new_page().insert_text((60, 80), "FACTURE FA-2026-0042\nDate : 01/04/2026\n\nPrestation de conseil 413,70 EUR\n"
                                         "Total HT 413,70 EUR\nTVA 20 % 82,74 EUR\nTotal TTC 496,44 EUR", fontname="helv", fontsize=11)
    doc.set_metadata({"producer": producer, "creator": creator,
                      "creationDate": "D:20260305101010+01'00'", "modDate": "D:20260318101010+01'00'"})
    if identifiers:
        doc.xref_set_key(-1, "ID", identifiers)
    path = tmp_path / "invoice.pdf"
    doc.save(path, no_new_id=True)
    if saved_again:
        doc = fitz.open(path)
        doc[0].insert_text((300, 300), "9 999,00 EUR")
        doc.save(path, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP, no_new_id=True)
    if broken:
        path.write_bytes(path.read_bytes().replace(b"startxref\n", b"startxref\n9"))
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(path))
    [flag] = [f for module in result.modules for f in module.flags if f.code == "META_DOCUMENT_MODIFIED"]
    return flag


def test_dates_of_the_word_document_are_no_edit(tmp_path):
    flag = _late_flag(tmp_path)
    assert flag.severity == "low"
    assert "document Word" in get_flag_sentence(flag, "fr")
    assert "Word document" in get_flag_sentence(flag, "en")


@pytest.mark.parametrize("change", [
    {"producer": "iText 2.1.7"},
    {"creator": "InvoiceServer 4"},
    {"identifiers": OTHER},
    {"identifiers": None},
    {"saved_again": True},
    {"broken": True},
], ids=["another program", "not from Word", "saved again in full", "no identifier", "saved again at the end", "changed by hand"])
def test_later_date_is_still_reported(tmp_path, change):
    assert _late_flag(tmp_path, **change).severity == "high"
