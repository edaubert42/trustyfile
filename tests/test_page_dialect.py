"""A page that is not written the way the software named by the file writes."""
import random
import time
import zlib

import fitz
import pytest

from src.kind_sentences import kind_sentence
from src.models import Flag, ModuleResult
from src.modules.provenance.page_dialect import (
    CODE, CODE_APART, check_page_dialect, other_page_writer, page_compressed_apart,
)
from src.scoring import create_analysis_result
from src.scoring.doubts import CONTRADICTION_CODES
from src.scoring.modification import edited_unknown_codes, proven_modification_codes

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


# --- A page compressed by another program than the rest of its file -------------

ADOBE, MACOS, PRINT = "Adobe PDF Library 17.0", "macOS Version 15.1 (Build 24B83) Quartz PDFContext", "Microsoft: Print To PDF"
FONT_FILE = bytes(range(256)) * 8
# Long and varied: the settings of zlib give the same bytes on a short text
TEXT = b"BT /F1 12 Tf\n" + b"".join(b"%d Td (%d) Tj\n" % (i * 7919 % 10007, i * i % 9973) for i in range(9000)) + b"ET\n"
# How each one starts a stream, on the same data
OWN = {
    ADOBE: lambda data: b"\x48\x89" + zlib.compress(data, 6)[2:],
    "Acrobat Distiller 11.0": lambda data: b"\x68\xde" + zlib.compress(data, 9)[2:],
    MACOS: lambda data: zlib.compress(data, 1),
    PRINT: lambda data: b"\x78\x9c" + zlib.compress(data, 1)[2:],
}


def _compressed_by(path, page_by, font_by, text=TEXT, second_page_by=None, font_on=(0,), font_file=FONT_FILE) -> str:
    """A page whose text and whose font file are compressed as asked, and maybe a second page."""
    doc = fitz.open()
    for _ in range(1 + bool(second_page_by)):
        doc.new_page()
    font, descriptor, file = (doc.get_new_xref() for _ in range(3))
    doc.update_object(font, f"<</Type/Font/Subtype/TrueType/BaseFont/Exemple/FontDescriptor {descriptor} 0 R>>")
    doc.update_object(descriptor, f"<</Type/FontDescriptor/FontName/Exemple/FontFile2 {file} 0 R>>")
    for number in font_on:
        doc.xref_set_key(doc.page_xref(number), "Resources", f"<</Font<</F1 {font} 0 R>>>>")
    streams = [(file, font_by(font_file))]
    for number, writer in zip(range(doc.page_count), (page_by, second_page_by)):
        streams.append((doc.get_new_xref(), writer(text)))
        doc.xref_set_key(doc.page_xref(number), "Contents", f"{streams[-1][0]} 0 R")
    for xref, raw in streams:
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, raw, compress=False)
        doc.xref_set_key(xref, "Filter", "/FlateDecode")
    doc.save(path)
    return str(path)


def _with_more_memory(data: bytes) -> bytes:
    packer = zlib.compressobj(6, memLevel=9)
    return packer.compress(data) + packer.flush()


@pytest.mark.parametrize("producer", OWN)
@pytest.mark.parametrize("editor", [zlib.compress, lambda data: zlib.compress(data, 9), lambda data: zlib.compress(data, 4), _with_more_memory],
                         ids=["level 6", "level 9", "level 4", "more memory"])
def test_a_page_compressed_apart_from_its_fonts(tmp_path, producer, editor):
    own = OWN[producer]
    apart = _compressed_by(tmp_path / "edited.pdf", editor, own)
    [flag] = check_page_dialect(apart, producer)
    assert (flag.code, flag.severity, flag.details["kind"], flag.details["page"]) == (CODE_APART, "medium", "recompressed", 0)
    assert check_page_dialect(_compressed_by(tmp_path / "own.pdf", own, own), producer) == []
    assert check_page_dialect(_compressed_by(tmp_path / "all.pdf", editor, editor), producer) == []       # the whole file again
    assert check_page_dialect(apart, "PDFsharp 1.50") == []                                               # takes pages in from other files


@pytest.mark.parametrize("producer, says_more", [
    (MACOS, MACOS + ", AppendMode 1.1"),                            # macOS added its name to a page it did not draw
    (ADOBE, ADOBE + "; modified using iText 5.5.13"),               # the file says itself that a server wrote in it
    (MACOS, MACOS + "; modified using iText 5.5.13"),
    (PRINT, PRINT + "; modified using iText 5.5.13"),
])
def test_a_producer_that_explains_the_trace(tmp_path, producer, says_more):
    path = _compressed_by(tmp_path / "edited.pdf", zlib.compress, OWN[producer])
    assert check_page_dialect(path, producer) and check_page_dialect(path, says_more) == []


def _with_contents(source: str, path, streams: list[bytes]) -> str:
    """The same file, the first page drawn by these compressed streams."""
    with fitz.open(source) as doc:
        xrefs = [doc.get_new_xref() for _ in streams]
        for xref, raw in zip(xrefs, streams):
            doc.update_object(xref, "<<>>")
            doc.update_stream(xref, raw, compress=False)
            doc.xref_set_key(xref, "Filter", "/FlateDecode")
        doc.xref_set_key(doc.page_xref(0), "Contents", "[" + " ".join(f"{xref} 0 R" for xref in xrefs) + "]")
        doc.save(path)
    return str(path)


def test_a_text_added_by_a_server_is_not_a_page_written_again(tmp_path):
    base, own, edited = _compressed_by(tmp_path / "own.pdf", OWN[ADOBE], OWN[ADOBE]), OWN[ADOBE](TEXT), zlib.compress(TEXT)
    for streams, seen in (([own, own, edited], False), ([edited, own], False), ([edited, own, edited], False),
                          ([own, edited, own], True), ([edited, edited], True)):
        assert bool(check_page_dialect(_with_contents(base, tmp_path / "x.pdf", streams), ADOBE)) == seen, streams


@pytest.mark.parametrize("text", [b"BT ET\n", TEXT * 5], ids=["short", "long"])
def test_a_stamp_on_a_very_short_or_very_long_page(tmp_path, text):
    base = _compressed_by(tmp_path / "own.pdf", OWN[PRINT], OWN[PRINT])
    stamped = _with_contents(base, tmp_path / "stamped.pdf", [OWN[PRINT](text), zlib.compress(TEXT)])
    assert page_compressed_apart(stamped, PRINT) is None


def test_an_odd_object_does_not_silence_the_check(tmp_path):
    edited = _compressed_by(tmp_path / "edited.pdf", zlib.compress, OWN[ADOBE])
    own = OWN[ADOBE](TEXT)
    damaged = _with_contents(edited, tmp_path / "damaged.pdf", [own, b"\x78\x9c" + b"\xff" * 300, zlib.compress(TEXT), own])
    assert check_page_dialect(damaged, ADOBE)
    with fitz.open(edited) as doc:                      # a font written inside the page
        doc.xref_set_key(doc.page_xref(0), "Resources/Font/F2", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
        doc.save(tmp_path / "inside.pdf")
    assert check_page_dialect(str(tmp_path / "inside.pdf"), ADOBE)


def test_a_large_blank_picture_says_nothing(tmp_path):
    """Read in part, it does not give the same bytes: that is not another program."""
    blank = bytes(2_000_000)
    assert check_page_dialect(_compressed_by(tmp_path / "blank.pdf", zlib.compress, zlib.compress, font_file=blank), PRINT) == []


@pytest.mark.parametrize("ink", [0.0005, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.3])
@pytest.mark.parametrize("editor", [zlib.compress, _with_more_memory], ids=["level 6", "more memory"])
def test_a_large_white_picture_with_some_text_says_nothing(tmp_path, editor, ink):
    """A scan, more or less written on, in a file compressed again as a whole: its picture is not by the first program."""
    draw = random.Random(1)
    scan = bytearray(b"\xff" * 3_000_000)
    for _ in range(int(len(scan) * ink)):
        scan[draw.randrange(len(scan))] = draw.randrange(256)
    path = _compressed_by(tmp_path / "scan.pdf", editor, editor, font_file=bytes(scan))
    assert page_compressed_apart(path, PRINT) is None


def test_a_very_long_page_is_still_recognised(tmp_path):
    """Read in part too, but varied enough: written again by zlib or not, it can be told."""
    edited = _compressed_by(tmp_path / "edited.pdf", zlib.compress, OWN[PRINT], text=TEXT * 5)
    assert page_compressed_apart(edited, PRINT) == {"kind": "recompressed", "declared": "Microsoft Print to PDF", "page": 0}
    long_font = _compressed_by(tmp_path / "font.pdf", zlib.compress, OWN[PRINT], font_file=TEXT * 5)
    assert page_compressed_apart(long_font, PRINT) is not None


def test_a_page_added_from_another_file(tmp_path):
    """It has nothing of the first program: two files put together, not an edit."""
    assert check_page_dialect(_compressed_by(tmp_path / "two.pdf", OWN[ADOBE], OWN[ADOBE], second_page_by=zlib.compress), ADOBE) == []


def test_the_page_that_was_edited_is_named(tmp_path):
    own = OWN[ADOBE]
    path = _compressed_by(tmp_path / "second.pdf", own, own, second_page_by=zlib.compress, font_on=(0, 1))
    assert page_compressed_apart(path, ADOBE) == {"kind": "recompressed", "declared": "Adobe", "page": 1}


@pytest.mark.parametrize("kind", ["Image", "Form"])
def test_a_picture_or_a_form_tells_as_much_as_a_font(tmp_path, kind):
    with fitz.open(_compressed_by(tmp_path / "text.pdf", zlib.compress, zlib.compress)) as doc:
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, OWN[ADOBE](FONT_FILE), compress=False)
        for key, value in {"Type": "/XObject", "Filter": "/FlateDecode", "Subtype": f"/{kind}"}.items():
            doc.xref_set_key(xref, key, value)
        doc.xref_set_key(doc.page_xref(0), "Resources/XObject", f"<</X {xref} 0 R>>")
        path = str(tmp_path / "drawn.pdf")
        doc.save(path)
    assert page_compressed_apart(path, ADOBE) == {"kind": "recompressed", "declared": "Adobe", "page": 0}


def test_a_short_stream_says_nothing(tmp_path):
    assert check_page_dialect(_compressed_by(tmp_path / "text.pdf", zlib.compress, OWN[ADOBE], text=b"BT ET\n"), ADOBE) == []
    assert check_page_dialect(_compressed_by(tmp_path / "font.pdf", zlib.compress, OWN[PRINT], font_file=b"A" * 50), PRINT) == []


def test_macos_keeps_the_pages_that_adobe_made(tmp_path):
    assert check_page_dialect(_compressed_by(tmp_path / "saved.pdf", OWN[ADOBE], OWN[MACOS]), MACOS) == []


def test_no_more_streams_are_read_than_the_limit(tmp_path, monkeypatch):
    path = _compressed_by(tmp_path / "edited.pdf", zlib.compress, OWN[ADOBE])
    assert check_page_dialect(path, ADOBE)
    monkeypatch.setattr("src.modules.provenance.page_dialect.MAX_STREAMS", 1)
    assert check_page_dialect(path, ADOBE) == []


def test_a_font_compressed_by_a_third_program_says_nothing(tmp_path):
    assert check_page_dialect(_compressed_by(tmp_path / "third.pdf", zlib.compress, OWN[MACOS]), ADOBE) == []


def test_a_page_compressed_apart_asks_for_a_check_only():
    """A server that stamps a page leaves the same trace: no weight, and never SUSPICIOUS."""
    flag = Flag("medium", CODE_APART, "", {"kind": "recompressed", "declared": "Adobe", "page": 0})
    result = create_analysis_result("h", [ModuleResult("provenance", [flag], 90, 1.0), ModuleResult("metadata", [], 100, 1.0)],
                                    document_type="invoice")
    assert proven_modification_codes([flag], "invoice") == [] and CODE_APART in CONTRADICTION_CODES
    assert "Adobe" in kind_sentence(flag, "fr") and "Adobe" in kind_sentence(flag, "en")
    assert result.band == "REVIEW"


def test_thousands_of_streams_that_swell_are_read_fast(tmp_path):
    doc = fitz.open()
    bomb = b"\x78\x9c" + zlib.compress(b"A" * 1_000_000, 1)[2:]
    for number in range(20):
        doc.new_page()
        xrefs = [doc.get_new_xref() for _ in range(100)]
        for xref in xrefs:
            doc.update_object(xref, "<<>>")
            doc.update_stream(xref, bomb, compress=False)
            doc.xref_set_key(xref, "Filter", "/FlateDecode")
        doc.xref_set_key(doc.page_xref(number), "Contents", "[" + " ".join(f"{xref} 0 R" for xref in xrefs) + "]")
    doc.save(tmp_path / "swell.pdf")
    start = time.perf_counter()
    assert check_page_dialect(str(tmp_path / "swell.pdf"), ADOBE) == []
    assert time.perf_counter() - start < 15


def test_objects_that_point_to_each_other_are_read_once(tmp_path):
    path = _compressed_by(tmp_path / "loop.pdf", zlib.compress, zlib.compress)
    with fitz.open(path) as doc:
        font = doc[0].get_fonts()[0][0]
        loop = [doc.get_new_xref() for _ in range(300)]
        for xref in loop:
            doc.update_object(xref, "[" + " ".join(f"{other} 0 R" for other in (*loop, font)) + "]")
        doc.xref_set_key(font, "Widths", f"{loop[0]} 0 R")
        doc.save(tmp_path / "looped.pdf")
    start = time.perf_counter()
    assert check_page_dialect(str(tmp_path / "looped.pdf"), ADOBE) == []
    assert time.perf_counter() - start < 5
