"""A page that is not written the way the software named by the file writes."""
import fitz
import pytest

from src.models import Flag
from src.modules.page_dialect import CODE, check_page_dialect, other_page_writer
from src.scoring import edited_unknown_codes, proven_modification_codes

WORD = "Microsoft® Word 2021"
CHROME = "Skia/PDF m156"

# How each generator opens a page, then writes its first line.
PAGES = {
    "Chrome": b".23999999 0 0 -.23999999 0 841.91998 cm\nq\n187.5 187.5 2102.393 3129.93 re\nW* n\nBT\n/F4 50 Tf\n<0001> Tj\nET\nQ\n",
    "Qt/wkhtmltopdf": b"/GSa gs /CSp cs /CSp CS\n0.750000000 0 0 -0.750000000 28.5 813.5 cm\nq q\nQ\nQ q\n",
    "LibreOffice": b"0.1 w\n/Artifact BMC\nq 0 0.028 595.276 841.861 re\nW* n\nEMC\n/Standard<</MCID 0>>BDC\n",
    "Microsoft Office": b"/P <</MCID 0>> BDC q\r\n0 0 595.32 841.92 re\r\nW* n\r\nBT\r\n/F1 12 Tf\r\n1 0 0 1 72 760 Tm\r\n0 g\r\n[(A)] TJ\r\nET\r\nQ\r\nEMC \r\n",
    "Microsoft Print to PDF": b"0.750000 0.000000 0.000000 -0.750000 0.000000 841.920044 cm\nq\n",
    "TCPDF/FPDF/Dompdf": b"0.57 w 0 J 0 j [] 0 d 0 G 0 g\nBT /F1 9.00 Tf ET\nBT 42.52 785.20 Td [(A)] TJ ET\n",
    "ReportLab": b"1 0 0 1 0 0 cm  BT /F1 12 Tf 14.4 TL ET\n.1 .2 .45 rg\nBT 1 0 0 1 45 780 Tm (A) Tj T* ET\n",
}
# The names real files give, old versions included.
PRODUCERS = {
    "Chrome": [CHROME, "Skia/PDF m131 Google Docs Renderer"],
    "Qt/wkhtmltopdf": ["Qt 4.8.7", "wkhtmltopdf"],
    "LibreOffice": ["LibreOffice 26.8.3.1 (X86_64)", "OpenOffice.org 3.2"],
    "Microsoft Office": [WORD, "Microsoft® Excel® pour Microsoft 365", "Microsoft® Office Word 2007"],
    "Microsoft Print to PDF": ["Microsoft: Print To PDF"],
    "TCPDF/FPDF/Dompdf": ["TCPDF 6.7.8 (http://www.tcpdf.org)", "FPDF 1.86", "mPDF 8.3.2", "dompdf 3.1.6 + CPDF"],
}
REWRITTEN_BY_PDFIUM = b"q\n1 w 0 J 0 j\n/FXE1 gs /NonStruct <</MCID 0>> BDC\nq .1 .2 .4 rg BT /FXF1 12 Tf (A) Tj ET Q\n"
REWRITTEN_BY_SCRIPT = b".23999999\n0\n0\n-.23999999\n0\n841.91998\ncm\nq\nBT\n/F4\n50\nTf\n<0001>\nTj\nET\nQ\n"
REWRITTEN_BY_ACROBAT = b"/P <</MCID 0 >>BDC \nq\n0 0 595.32 841.92 re\nW* n\nBT\n/TT0 12 Tf\n72 760 Td\n(A)Tj\nET\nQ\nEMC \n"
CLEANED_BY_MUTOOL = b"/GSa gs\n/CSp cs\n/CSp CS\n.75 0 0 -.75 28.5 813.5 cm\nq\n0 0 717 1046 re\nW*\nn\nQ\n"
STAMP = PAGES["ReportLab"]


@pytest.fixture
def pdf(tmp_path):
    """Write a PDF whose pages are given as lists of content streams, and return its path."""
    def write(*pages: list[bytes], form: bytes = b"") -> str:
        doc = fitz.open()
        for streams in pages:
            page = doc.new_page()
            xrefs = []
            for stream in streams:
                xrefs.append(doc.get_new_xref())
                doc.update_object(xrefs[-1], "<<>>")
                doc.update_stream(xrefs[-1], stream)
            doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{x} 0 R" for x in xrefs) + "]")
            if form:
                xref = doc.get_new_xref()
                doc.update_object(xref, "<</Type/XObject/Subtype/Form/BBox[0 0 595 842]>>")
                doc.update_stream(xref, form)
                doc.xref_set_key(page.xref, "Resources", f"<</XObject<</Fm0 {xref} 0 R>>>>")
        path = str(tmp_path / "page.pdf")
        doc.save(path)
        return path
    return write


@pytest.mark.parametrize("writer, producer", [(w, p) for w, names in PRODUCERS.items() for p in names])
def test_a_page_agrees_with_its_own_software_only(pdf, writer, producer):
    for other, stream in PAGES.items():
        expected = None if other == writer else {"kind": "generator", "found": other, "declared": writer}
        assert other_page_writer(pdf([stream]), producer) == expected


@pytest.mark.parametrize("stream, program", [
    (REWRITTEN_BY_PDFIUM, "PDFium"), (REWRITTEN_BY_SCRIPT, "a text-replacing script"),
])
def test_a_page_written_again_by_an_editor(pdf, stream, program):
    assert other_page_writer(pdf([stream]), CHROME) == {
        "kind": "rewritten", "found": program, "declared": "Chrome"}


def test_a_page_drawn_by_pymupdf_under_another_name(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((45, 60), "Facture")
    doc.save(tmp_path / "drawn.pdf")
    assert other_page_writer(str(tmp_path / "drawn.pdf"), WORD)["found"] == "PyMuPDF"


def test_what_is_added_to_a_page_does_not_change_its_writer(pdf):
    word = PAGES["Microsoft Office"]
    assert other_page_writer(pdf([b"q\n", word, b"Q\n", STAMP]), WORD) is None                  # stamp over
    assert other_page_writer(pdf([b"q\n" + STAMP + b"Q\nq\n" + word + b"Q\n"]), WORD) is None   # letterhead, merged
    assert other_page_writer(pdf([STAMP + b"/Fm0 Do\n"], form=word), WORD) is None              # page put in a form
    assert other_page_writer(pdf([STAMP], [word]), WORD) is None                                # cover page added


@pytest.mark.parametrize("stream, producer", [
    (REWRITTEN_BY_ACROBAT, WORD),                                                   # made accessible in Acrobat
    (CLEANED_BY_MUTOOL, "Qt 4.8.7"),
    (b"BT\n/F9 12 Tf\n(A) Tj\nET\n", WORD),                                         # a writing nobody knows
    (PAGES["TCPDF/FPDF/Dompdf"], "macOS Version 13.1 (Build 22C65) Quartz PDFContext, AppendMode 1.1"),
    (PAGES["Chrome"], "iText 2.1.7 by 1T3XT"),                                      # takes in pages as they are
    (PAGES["Chrome"], "Facturation 4.2"), (PAGES["Chrome"], ""), (PAGES["Chrome"], None),
])
def test_nothing_is_said_when_it_cannot_be_known(pdf, stream, producer):
    assert check_page_dialect(pdf([stream]), producer) == []


def test_the_finding_counts_as_a_file_that_is_not_the_original(pdf):
    flags = check_page_dialect(pdf([PAGES["TCPDF/FPDF/Dompdf"]]), WORD)
    assert [(f.severity, f.code, f.details["declared"]) for f in flags] == [("high", CODE, "Microsoft Office")]
    assert proven_modification_codes(flags, "invoice") == [CODE]
    assert proven_modification_codes(flags, "scientific") == []
    assert edited_unknown_codes(flags, "unknown") == [CODE]
    verified = Flag("medium", "TWOD_DOC_SIGNATURE_VALID", "")
    assert proven_modification_codes([*flags, verified], "invoice") == []


def test_a_file_that_cannot_be_read_gives_nothing(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 nothing")
    assert check_page_dialect(str(tmp_path / "broken.pdf"), WORD) == []


def test_an_endless_number_does_not_slow_the_search(pdf):
    import time
    start = time.perf_counter()
    other_page_writer(pdf([b"1" * 1_500_000 + b"\n" + b"q " * 200_000]), WORD)
    assert time.perf_counter() - start < 5
