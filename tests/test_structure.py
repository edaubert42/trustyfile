"""
Tests for Module E: PDF Structure Analysis.

This module checks the internal structure of PDFs:
- Incremental updates (edits after creation)
- JavaScript (suspicious in invoices)
- Hidden annotations
- Embedded files
- AcroForm fields
- Deleted objects (ghost data)

Unlike other modules, structure checks need actual PDF files.
We create tiny PDFs programmatically with fitz (PyMuPDF)
so tests are self-contained and reproducible.
"""

import os
import sys
import pytest
import fitz  # PyMuPDF
from src.models import Flag
from src.modules.structure.attachments import check_embedded_files
from src.modules.structure.ghost_objects import check_object_streams
from src.modules.structure.interactive import check_acroform, check_hidden_annotations, check_javascript
from src.modules.structure.versions import check_incremental_updates, count_incremental_updates


# =============================================================================
# FIXTURES — Create test PDFs programmatically
# =============================================================================

# Directory for temporary test PDFs
TEST_DIR = os.path.join(os.path.dirname(__file__), ".test_pdfs")


@pytest.fixture(autouse=True)
def setup_test_dir(tmp_path, monkeypatch):
    """Point TEST_DIR at a directory of its own for each test (tests run in parallel)."""
    monkeypatch.setattr(sys.modules[__name__], "TEST_DIR", str(tmp_path))


def create_clean_pdf(filename: str = "clean.pdf") -> str:
    """
    Create a minimal, clean PDF with one page of text.
    This should have 1 EOF, no JS, no forms, no annotations.
    """
    path = os.path.join(TEST_DIR, filename)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 100), "Clean invoice content")
    doc.save(path)
    doc.close()
    return path


def create_pdf_with_annotation(filename: str = "annotated.pdf") -> str:
    """Create a PDF with a text annotation (comment)."""
    path = os.path.join(TEST_DIR, filename)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 100), "Invoice content")
    # Add a text annotation (comment)
    annot = page.add_text_annot((200, 200), "This is a hidden comment")
    doc.save(path)
    doc.close()
    return path


def create_pdf_with_embedded_file(filename: str = "embedded.pdf") -> str:
    """Create a PDF with an embedded file attachment."""
    path = os.path.join(TEST_DIR, filename)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 100), "Invoice with attachment")
    # Embed a small text file
    doc.embfile_add("secret.txt", b"Hidden data inside PDF", filename="secret.txt")
    doc.save(path)
    doc.close()
    return path


# =============================================================================
# TEST count_incremental_updates
# =============================================================================

class TestCountIncrementalUpdates:
    """
    Count %%EOF markers in the PDF.
    1 = clean (generated once), >1 = edited.
    """

    def test_clean_pdf_one_eof(self):
        """A freshly created PDF should have exactly 1 EOF."""
        path = create_clean_pdf()
        count = count_incremental_updates(path)
        assert count == 1

    def test_nonexistent_file(self):
        """Missing file should return 1 (assume clean)."""
        count = count_incremental_updates("/nonexistent/file.pdf")
        assert count == 1


# =============================================================================
# TEST check_incremental_updates
# =============================================================================

class TestCheckIncrementalUpdates:
    """
    Incremental updates = the PDF was edited after creation.
    Clean PDFs have 1 EOF, edited ones have more.
    """

    def test_clean_pdf_no_flags(self):
        """A clean PDF should not be flagged."""
        path = create_clean_pdf()
        # Disable signature verification (no network in tests)
        flags = check_incremental_updates(path)
        assert len(flags) == 0


def create_incrementally_saved_pdf(filename: str = "resaved.pdf", saves: int = 1) -> str:
    """A PDF re-saved `saves` times incrementally (each adds one %%EOF)."""
    path = os.path.join(TEST_DIR, filename)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((100, 100), "Signed document content")
    doc.save(path)
    doc.close()
    for _ in range(saves):
        doc = fitz.open(path)
        doc[0].insert_text((100, 120 + 10 * _), "annotation pass")
        doc.saveIncr()
        doc.close()
    return path


class TestSignatureHandling:
    """A merely-unverified signature is NOT an invalid signature (audit FP #4).

    The offline verifier never validates cryptographically, so every signed
    document used to fall through to STRUCT_SIGNATURE_INVALID (high) — a
    factually wrong claim. And each real signing pass appends exactly one
    incremental update, so signature presence must excuse matching updates.
    """

    def test_present_signature_reports_unverified_not_invalid(self):
        """A field pyHanko finds no filled signature in is UNVERIFIED (low), never INVALID."""
        from src.modules.structure import signatures
        flags = signatures.check_signature({"has_signature": True, "checked": True, "count": 0})
        assert [(f.code, f.severity) for f in flags] == [("STRUCT_SIGNATURE_UNVERIFIED", "low")]

    def test_signature_presence_excuses_one_update(self, monkeypatch):
        """1 signature + 1 incremental update = a normal signing pass."""
        from src.modules.structure import versions
        path = create_incrementally_saved_pdf("signed2.pdf", saves=1)
        monkeypatch.setattr(versions, "has_digital_signature", lambda *a: True)
        monkeypatch.setattr(versions, "count_signature_fields", lambda *a: 1)
        flags = versions.check_incremental_updates(path)
        assert not [f for f in flags if f.code == "STRUCT_INCREMENTAL_UPDATES"], flags

    def test_multi_signer_document_not_critical(self, monkeypatch):
        """3 signers + 3 updates = routine multi-party attestation, no flag."""
        from src.modules.structure import versions
        path = create_incrementally_saved_pdf("signed3.pdf", saves=3)
        monkeypatch.setattr(versions, "has_digital_signature", lambda *a: True)
        monkeypatch.setattr(versions, "count_signature_fields", lambda *a: 3)
        flags = versions.check_incremental_updates(path)
        assert not [f for f in flags if f.code == "STRUCT_INCREMENTAL_UPDATES"], flags

    def test_updates_beyond_signature_count_still_flagged(self, monkeypatch):
        """Edits EXCEEDING the signature count remain suspicious."""
        from src.modules.structure import versions
        path = create_incrementally_saved_pdf("signed4.pdf", saves=3)
        monkeypatch.setattr(versions, "has_digital_signature", lambda *a: True)
        monkeypatch.setattr(versions, "count_signature_fields", lambda *a: 1)
        flags = versions.check_incremental_updates(path)
        upd = [f for f in flags if f.code == "STRUCT_INCREMENTAL_UPDATES"]
        assert len(upd) == 1  # 3 edits - 1 excused = 2 effective

    def test_unsigned_pdf_updates_unchanged(self):
        """No signature → incremental updates flagged exactly as before."""
        path = create_incrementally_saved_pdf("unsigned.pdf", saves=2)
        flags = check_incremental_updates(path)
        upd = [f for f in flags if f.code == "STRUCT_INCREMENTAL_UPDATES"]
        assert len(upd) == 1

    def test_empty_signature_field_does_not_launder_tamper_edit(self):
        """Adversarial-review finding: an EMPTY, UNSIGNED signature field must
        not excuse an incremental update. Attack: edit the amount and add an
        empty AcroForm signature widget in one saveIncr() pass — the field
        represents ZERO signing passes (adding it IS the edit)."""
        from src.modules.structure import versions
        path = os.path.join(TEST_DIR, "laundered.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((100, 100), "Total: 1000 EUR")
        doc.save(path)
        doc.close()
        # Tamper pass: change content + add empty signature field, one update
        doc = fitz.open(path)
        page = doc[0]
        page.insert_text((100, 120), "Total: 9000 EUR")
        w = fitz.Widget()
        w.field_type = fitz.PDF_WIDGET_TYPE_SIGNATURE
        w.field_name = "Sig1"
        w.rect = fitz.Rect(400, 700, 500, 730)
        page.add_widget(w)
        doc.saveIncr()
        doc.close()
        flags = versions.check_incremental_updates(path)
        upd = [f for f in flags if f.code == "STRUCT_INCREMENTAL_UPDATES"]
        assert len(upd) == 1, "empty signature field must not excuse the tamper edit"


# =============================================================================
# TEST check_javascript
# =============================================================================

class TestCheckJavascript:
    """
    JavaScript in a PDF invoice is very suspicious.
    Legitimate invoices never need JS.
    """

    def test_clean_pdf_no_js(self):
        """A normal PDF should not contain JavaScript."""
        path = create_clean_pdf()
        flags = check_javascript(path)
        js_flags = [f for f in flags if f.code == "STRUCT_JAVASCRIPT_DETECTED"]
        assert len(js_flags) == 0


# =============================================================================
# TEST check_hidden_annotations
# =============================================================================

class TestCheckHiddenAnnotations:
    """
    Hidden annotations (comments) can contain information
    the creator forgot to remove — or evidence of editing.
    """

    def test_clean_pdf_no_annotations(self):
        """A clean PDF should have no annotations."""
        path = create_clean_pdf()
        flags = check_hidden_annotations(path)
        assert len(flags) == 0

    def test_visible_annotation_not_flagged(self):
        """
        A visible text annotation is not 'hidden' — it should NOT be flagged.
        The check only flags annotations with opacity=0 or suspicious types
        (FileAttachment, Sound, Movie, etc.).
        """
        path = create_pdf_with_annotation()
        flags = check_hidden_annotations(path)
        hidden_flags = [f for f in flags if f.code == "STRUCT_HIDDEN_ANNOTATIONS"]
        assert len(hidden_flags) == 0


# =============================================================================
# TEST check_embedded_files
# =============================================================================

class TestCheckEmbeddedFiles:
    """
    Embedded files in an invoice are unusual and suspicious.
    They could hide malware or leaked data.
    """

    def test_clean_pdf_no_embedded(self):
        """A clean PDF should have no embedded files."""
        path = create_clean_pdf()
        flags = check_embedded_files(path)
        assert len(flags) == 0

    def test_embedded_file_flagged(self):
        """A PDF with an embedded file should be flagged."""
        path = create_pdf_with_embedded_file()
        flags = check_embedded_files(path)
        embedded_flags = [f for f in flags if f.code == "STRUCT_EMBEDDED_FILES"]
        assert len(embedded_flags) == 1
        assert embedded_flags[0].severity == "high"

    def test_ubl_einvoice_attachment_not_flagged(self):
        """A UBL e-invoice XML (the other EN 16931 syntax, used by Peppol) is a
        LEGITIMATE attachment, like Factur-X/ZUGFeRD CII — must not be flagged.
        Verified audit FP: i2d_AzureInterior.pdf embeds UBL-Invoice-2.1.xml."""
        path = os.path.join(TEST_DIR, "ubl.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((100, 100), "Invoice with UBL e-invoice data")
        doc.embfile_add("UBL-Invoice-2.1.xml", b"<Invoice/>", filename="UBL-Invoice-2.1.xml")
        doc.save(path)
        doc.close()
        flags = check_embedded_files(path)
        assert [f for f in flags if f.code == "STRUCT_EMBEDDED_FILES"] == []


# =============================================================================
# TEST check_acroform
# =============================================================================

class TestCheckAcroform:
    """
    Interactive form fields in invoices are suspicious.
    They allow modifying displayed content.
    """

    def test_clean_pdf_no_forms(self):
        """A clean PDF should have no form fields."""
        path = create_clean_pdf()
        flags = check_acroform(path)
        assert len(flags) == 0


# =============================================================================
# TEST check_object_streams
# =============================================================================

class TestCheckObjectStreams:
    """
    Deleted objects (ghost data) in the PDF structure
    suggest previous content was removed but not fully purged.
    """

    def test_clean_pdf_no_ghost_data(self):
        """A clean PDF should have minimal deleted objects."""
        path = create_clean_pdf()
        flags = check_object_streams(path)
        deleted_flags = [f for f in flags if f.code == "STRUCT_DELETED_OBJECTS"]
        assert len(deleted_flags) == 0

    def test_trusted_signature_higher_threshold(self):
        """With trusted signature, the threshold for deleted objects is higher."""
        path = create_clean_pdf()
        # Even with has_trusted_signature=True, a clean PDF should pass
        flags = check_object_streams(path, has_trusted_signature=True)
        deleted_flags = [f for f in flags if f.code == "STRUCT_DELETED_OBJECTS"]
        assert len(deleted_flags) == 0


class TestXmpLibraryBoilerplate:
    """A library's frozen xmptk string is not proof an editor touched the file.

    Regression: TCPDF hardcodes Adobe's 2009 XMP Core string in its own XMP
    template, so every TCPDF-generated PDF claimed "created by TCPDF but later
    modified with Adobe Acrobat" at HIGH severity. Observed on the known-good
    i2d_NetpresseInvoice.pdf, where it was the document's only ledger entry.
    """

    def test_tcpdf_boilerplate_is_not_an_editor_mismatch(self):
        from src.modules.structure.xmp import XMP_TOOLKIT_LIBRARY_BOILERPLATE
        boilerplate = "adobe xmp core 4.2.1-c043 52.372728, 2009/01/18-15:08:04"
        assert XMP_TOOLKIT_LIBRARY_BOILERPLATE[boilerplate] == "tcpdf"

    def test_real_acrobat_edit_of_a_tcpdf_file_still_flags(self):
        """The exemption is pinned to the frozen string: a genuine Acrobat edit
        rewrites xmptk to Acrobat's current version, which must still flag."""
        from src.modules.structure.xmp import XMP_TOOLKIT_LIBRARY_BOILERPLATE
        current_acrobat = "adobe xmp core 5.6-c015 84.159810, 2016/09/10-02:41:30"
        assert not any(b in current_acrobat
                       for b in XMP_TOOLKIT_LIBRARY_BOILERPLATE)


from src.modules.structure.xmp import check_xmp_toolkit_mismatch  # noqa: E402


class TestWordXmpBoilerplate:
    """Word 365 writes Adobe's 2018 XMP Core string on its own PDF export.

    Regression 2026-11-12: every Word 365 PDF was reported "later modified
    with Adobe Acrobat" at high severity (ANTS specs, a law firm's invoice).
    """

    WORD_XMPTK = "Adobe XMP Core 5.6-c016 91.163616, 2018/10/29-16:58:49        "

    def _pdf(self, tmp_path, producer: str) -> str:
        doc = fitz.open()
        doc.new_page()
        doc.set_metadata({"producer": producer, "creator": producer})
        doc.set_xml_metadata(
            f'<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{self.WORD_XMPTK}">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>'
            '</x:xmpmeta>'
        )
        path = str(tmp_path / "word.pdf")
        doc.save(path)
        doc.close()
        return path

    def test_word_export_is_not_an_acrobat_edit(self, tmp_path):
        producer = "Microsoft® Word pour Microsoft 365"
        path = self._pdf(tmp_path, producer)
        assert check_xmp_toolkit_mismatch(path, producer, producer) == []

    def test_same_string_on_another_producer_still_flags(self, tmp_path):
        producer = "macOS Version 10.14.5 (Build 18F132) Quartz PDFContext"
        path = self._pdf(tmp_path, producer)
        codes = [f.code for f in check_xmp_toolkit_mismatch(path, producer, None)]
        assert codes == ["STRUCT_XMP_EDITOR_MISMATCH"]


class TestToolkitThatIsNotAcrobat:
    """Adobe's toolkit is also inside iText, Spire.PDF, TCPDF and Distiller."""

    TCPDF_XMPTK = "Adobe XMP Core 4.2.1-c043 52.372728, 2009/01/18-15:08:04"
    ACROBAT_XMPTK = "Adobe XMP Core 9.1-c001 79.675d0f7, 2023/06/11-19:21:16"

    def _flags(self, tmp_path, xmptk, producer, xmp_producer=""):
        doc = fitz.open()
        doc.new_page()
        doc.set_xml_metadata(
            f'<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{xmptk}">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<pdf:Producer>{xmp_producer or producer}</pdf:Producer></rdf:RDF></x:xmpmeta>'
        )
        path = str(tmp_path / "toolkit.pdf")
        doc.save(path)
        doc.close()
        return check_xmp_toolkit_mismatch(path, producer, None)

    @pytest.mark.parametrize("xmptk, producer, xmp_producer", [
        ("Adobe XMP Core 5.1.0-jc003", "iText® Core 9.0.0 (AGPL version)", ""),
        ("Adobe XMP Core 6.1.10", "LibreOffice 26.8.3.1 (X86_64)", ""),
        (ACROBAT_XMPTK, "Acrobat Distiller 20.0 (Windows)", ""),
        (TCPDF_XMPTK, "pdfcpu 0.16.4", "TCPDF 6.7.8 (http://www.tcpdf.org)"),
    ])
    def test_not_taken_for_an_acrobat_edit(self, tmp_path, xmptk, producer, xmp_producer):
        assert self._flags(tmp_path, xmptk, producer, xmp_producer) == []

    @pytest.mark.parametrize("xmptk, producer", [
        (ACROBAT_XMPTK, "iText® Core 9.0.0 (AGPL version)"),
        # TCPDF's string under a name that is not TCPDF, in /Info and in the XMP
        (TCPDF_XMPTK, "Sage 100 Gestion commerciale 9.00"),
    ])
    def test_still_flagged(self, tmp_path, xmptk, producer):
        assert [f.severity for f in self._flags(tmp_path, xmptk, producer)] == ["high"]


# =============================================================================
# XMP <-> INFO CREATION DATE CROSS-CHECK
# =============================================================================

def _xmp_packet(create_date: str) -> str:
    """A minimal document-level XMP packet carrying one xmp:CreateDate."""
    return (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        f'xmp:CreateDate="{create_date}"/>'
        '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def create_pdf_with_dates(info_date: str | None, xmp_date: str | None,
                          filename: str = "dated.pdf") -> str:
    """A PDF whose Info /CreationDate and XMP CreateDate are set independently.

    PyMuPDF does not keep the two in sync — exactly like the Info-only
    metadata editors a forger would use, which is what makes it a good fixture.
    """
    path = os.path.join(TEST_DIR, filename)
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Facture 100,00 EUR")
    if info_date:
        doc.set_metadata({"creationDate": info_date})
    if xmp_date:
        doc.set_xml_metadata(_xmp_packet(xmp_date))
    doc.save(path)
    doc.close()
    return path


def _info_date(path: str):
    """The Info creation date as the analyzer sees it (parsed, aware UTC)."""
    from src.extractors.pdf_extractor import parse_pdf_date
    doc = fitz.open(path)
    try:
        return parse_pdf_date(doc.metadata.get("creationDate"))
    finally:
        doc.close()


class TestParseXmpDate:
    def test_offset_is_normalised_to_utc(self):
        from datetime import datetime, timezone
        from src.dates import parse_xmp_date
        assert parse_xmp_date("2024-01-15T10:00:00+01:00") == datetime(
            2024, 1, 15, 9, 0, tzinfo=timezone.utc)

    def test_z_suffix_and_fractional_seconds(self):
        from src.dates import parse_xmp_date
        assert parse_xmp_date("2024-01-15T10:00:00.25Z").hour == 10

    def test_naive_value_is_read_as_utc(self):
        """Same convention as parse_pdf_date, so both sides compare alike."""
        from datetime import timezone
        from src.dates import parse_xmp_date
        assert parse_xmp_date("2024-01-15T10:00:00").tzinfo == timezone.utc

    @pytest.mark.parametrize("value", [
        None, "", "2024", "2024-01", "not a date",
        # LibreOffice 24.2 writes this when the source file carries no
        # creation date (plain .txt export) — observed, not hypothetical.
        "0000-00-00T00:00:00Z",
    ])
    def test_uncomparable_values_return_none(self, value):
        from src.dates import parse_xmp_date
        assert parse_xmp_date(value) is None


class TestExtractXmpCreateDate:
    def test_attribute_form(self):
        from src.modules.structure.xmp_dates import extract_xmp_create_date
        assert extract_xmp_create_date(_xmp_packet("2024-01-15")) == "2024-01-15"

    def test_element_form_with_legacy_xap_prefix(self):
        from src.modules.structure.xmp_dates import extract_xmp_create_date
        xmp = "<xap:CreateDate> 2003-05-01T12:00:00Z </xap:CreateDate>"
        assert extract_xmp_create_date(xmp) == "2003-05-01T12:00:00Z"

    def test_other_dates_are_not_mistaken_for_create_date(self):
        from src.modules.structure.xmp_dates import extract_xmp_create_date
        assert extract_xmp_create_date('<x xmp:ModifyDate="2024-01-15"/>') is None
        assert extract_xmp_create_date(None) is None


class TestCheckXmpInfoDateMismatch:
    def _check(self, path):
        from src.modules.structure.xmp_dates import check_xmp_info_date_mismatch
        return check_xmp_info_date_mismatch(path, _info_date(path))

    def test_backdated_info_date_is_flagged(self):
        """Info moved two months back; the XMP still holds the real date."""
        path = create_pdf_with_dates("D:20240115100000Z", "2024-03-20T10:00:00Z")
        flags = self._check(path)
        assert [f.code for f in flags] == ["STRUCT_XMP_DATE_MISMATCH"]
        assert flags[0].severity == "medium"
        assert flags[0].details["difference_days"] == 65

    def test_matching_dates_are_clean(self):
        path = create_pdf_with_dates("D:20240115100000+01'00'",
                                     "2024-01-15T10:00:00+01:00")
        assert self._check(path) == []

    def test_time_zone_and_date_only_drift_is_tolerated(self):
        """Info at 23:30 local time (UTC+14), XMP written as a bare date the
        next day: ~1.4 days apart on paper, nothing tampered."""
        path = create_pdf_with_dates("D:20240115233000+14'00'", "2024-01-16")
        assert self._check(path) == []

    def test_info_later_than_xmp_is_not_flagged(self):
        """Template generators embed a static XMP with the template's old
        CreateDate and stamp a fresh Info date on each export — genuine."""
        path = create_pdf_with_dates("D:20240320100000Z", "2019-06-01T08:00:00Z")
        assert self._check(path) == []

    def test_missing_xmp_or_info_is_not_flagged(self):
        no_xmp = create_pdf_with_dates("D:20240115100000Z", None, "no_xmp.pdf")
        assert self._check(no_xmp) == []
        from src.modules.structure.xmp_dates import check_xmp_info_date_mismatch
        no_info = create_pdf_with_dates(None, "2024-03-20T10:00:00Z", "no_info.pdf")
        assert check_xmp_info_date_mismatch(no_info, None) == []

    def test_image_level_xmp_is_ignored(self):
        """Only the catalog's /Metadata counts. An XMP stream elsewhere in the
        file (an embedded logo's, say) has its own unrelated CreateDate."""
        path = os.path.join(TEST_DIR, "image_xmp.pdf")
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Facture")
        doc.set_metadata({"creationDate": "D:20240115100000Z"})
        stray = doc.get_new_xref()
        doc.update_object(stray, "<< /Type /Metadata /Subtype /XML >>")
        doc.update_stream(stray, _xmp_packet("2026-03-20T10:00:00Z").encode())
        doc.save(path)
        doc.close()
        assert self._check(path) == []

    def test_unreadable_file_never_raises(self):
        from datetime import datetime, timezone
        from src.modules.structure.xmp_dates import check_xmp_info_date_mismatch
        when = datetime(2024, 1, 15, tzinfo=timezone.utc)
        assert check_xmp_info_date_mismatch("/nonexistent.pdf", when) == []

    def test_wired_into_analyze_structure(self):
        from src.extractors.pdf_extractor import extract_pdf_data
        from src.modules.structure import analyze_structure
        path = create_pdf_with_dates("D:20240115100000Z", "2024-03-20T10:00:00Z")
        result = analyze_structure(extract_pdf_data(path), verify_signatures=False)
        assert "STRUCT_XMP_DATE_MISMATCH" in [f.code for f in result.flags]


# =============================================================================
# XMP EDITOR NAMED WITHOUT x:xmptk, AND XMP ModifyDate GAP
# =============================================================================

def _pdf_with_xmp(tmp_path, body: str, producer: str = "wkhtmltopdf",
                  mod_date: str = "D:20240115100000Z") -> str:
    """A PDF with the given /Info and a catalog XMP without x:xmptk."""
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Facture 100,00 EUR")
    doc.set_metadata({"producer": producer, "modDate": mod_date,
                      "creationDate": "D:20240115100000Z"})
    doc.set_xml_metadata(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:pdf="http://ns.adobe.com/pdf/1.3/" '
        f'xmlns:xmp="http://ns.adobe.com/xap/1.0/">{body}</rdf:Description>'
        '</rdf:RDF></x:xmpmeta>'
    )
    path = str(tmp_path / "xmp.pdf")
    doc.save(path)
    doc.close()
    return path


def _structure_flags(path: str) -> list:
    from src.extractors.pdf_extractor import extract_pdf_data
    from src.modules.structure import analyze_structure
    return analyze_structure(extract_pdf_data(path), verify_signatures=False).flags


class TestXmpDeclaredEditor:
    @pytest.mark.parametrize("body, editor", [
        ("<pdf:Producer>Foxit PDF Editor 12</pdf:Producer>", "Foxit PDF Editor"),
        ("<pdf:Producer>Adobe Acrobat Pro 23</pdf:Producer>", "Adobe Acrobat"),
        ("<xmp:CreatorTool>Nitro Pro 13</xmp:CreatorTool>", "Nitro PDF"),
        ("<xmp:CreatorTool>sejda.com</xmp:CreatorTool>", "Sejda"),
    ])
    def test_editor_without_xmptk_is_flagged(self, tmp_path, body, editor):
        flags = [f for f in _structure_flags(_pdf_with_xmp(tmp_path, body))
                 if f.code == "STRUCT_XMP_EDITOR_MISMATCH"]
        assert [(f.severity, f.details["detected_editor"], f.details["online_editor"]) for f in flags] == [
            ("high", editor, editor == "Sejda")]

    def test_an_online_editor_is_named_before_acrobat(self, tmp_path):
        """Whichever comes first, and even when it kept the toolkit string Adobe wrote."""
        for body in ("<pdf:Producer>Adobe Acrobat 23</pdf:Producer><xmp:CreatorTool>LightPDF</xmp:CreatorTool>",
                     '<x:xmpmeta x:xmptk="Adobe XMP Core 9.1-c001"/><pdf:Producer>Sejda</pdf:Producer>'):
            flag, = [f for f in _structure_flags(_pdf_with_xmp(tmp_path, body))
                     if f.code == "STRUCT_XMP_EDITOR_MISMATCH"]
            assert flag.details["online_editor"], body

    @pytest.mark.parametrize("body, producer", [
        ("<pdf:Producer>Nitro Pro 13</pdf:Producer>", "Nitro Pro 13"),
        ("<xmp:CreatorTool>Acrobat PDFMaker 23 for Word</xmp:CreatorTool>", "x"),
        ("<pdf:Producer>Acrobat Distiller 23</pdf:Producer>", "x"),
        ("<pdf:Producer>wkhtmltopdf</pdf:Producer>", "wkhtmltopdf"),
    ])
    def test_agreeing_or_generator_names_are_clean(self, tmp_path, body, producer):
        path = _pdf_with_xmp(tmp_path, body, producer=producer)
        assert "STRUCT_XMP_EDITOR_MISMATCH" not in [
            f.code for f in _structure_flags(path)]

    def test_scanner_is_downgraded(self, tmp_path):
        path = _pdf_with_xmp(tmp_path, "<pdf:Producer>Adobe Acrobat</pdf:Producer>",
                             producer="ScanSnap Manager")
        flags = [f for f in _structure_flags(path)
                 if f.code == "STRUCT_XMP_EDITOR_MISMATCH"]
        assert [f.severity for f in flags] == ["medium"]


class TestXmpModifyDateGap:
    LATER = "<xmp:ModifyDate>2024-01-25T10:00:00Z</xmp:ModifyDate>"

    def _date_flags(self, path):
        return [f for f in _structure_flags(path)
                if f.code == "STRUCT_XMP_DATE_MISMATCH"]

    def test_later_xmp_modify_date_is_flagged(self, tmp_path):
        flags = self._date_flags(_pdf_with_xmp(tmp_path, self.LATER))
        assert [f.severity for f in flags] == ["critical"]
        assert flags[0].details["date_field"] == "ModifyDate"
        assert flags[0].details["difference_days"] == 10

    @pytest.mark.parametrize("xmp_date", [
        "2024-01-16T10:00:00Z",   # within the tolerance
        "2023-06-01T10:00:00Z",   # XMP older than Info: template pattern
    ])
    def test_tolerated_gaps(self, tmp_path, xmp_date):
        body = f"<xmp:ModifyDate>{xmp_date}</xmp:ModifyDate>"
        assert self._date_flags(_pdf_with_xmp(tmp_path, body)) == []

    @pytest.mark.parametrize("extra, einvoice, severity", [
        ([], False, "critical"),
        (["STRUCT_SIGNATURE_TRUSTED"], False, "low"),
        ([], True, "low"),
        (["ARITH_XML_VISIBLE_MISMATCH"], True, "critical"),
    ])
    def test_excused_on_signed_or_consistent_einvoice(
            self, tmp_path, extra, einvoice, severity):
        from src.models import Flag, ModuleResult
        from src.scoring import create_analysis_result
        flags = self._date_flags(_pdf_with_xmp(tmp_path, self.LATER))
        original = ModuleResult(
            module="structure", score=85, confidence=0.95,
            flags=flags + [Flag("low", code, "m") for code in extra],
            details={"einvoice_xml": einvoice})
        result = create_analysis_result("h", [original], 1, document_type="invoice")
        assert result.modules[0].flags[0].severity == severity
        assert original.flags[0].severity == "critical"  # input not mutated


# =============================================================================
# LINEARIZED ("Fast Web View") FILES ARE NOT EDITED FILES
# =============================================================================
# Regression (2026-11-04): 4 of 5 real documents sent by the owner were
# linearized and all were reported "modified once after creation", with a
# phantom version in the history card. A linearized file carries a second
# %%EOF near its start, by construction.

pikepdf = pytest.importorskip("pikepdf")


def _linearized_copy(filename: str) -> str:
    src = create_clean_pdf("lin_src.pdf")
    dst = os.path.join(TEST_DIR, filename)
    with pikepdf.open(src) as pdf:
        pdf.save(dst, linearize=True)
    return dst


class TestLinearizedFiles:
    def test_detects_linearization(self):
        from src.modules.shared.pdf_objects import is_linearized
        raw = open(_linearized_copy("lin.pdf"), "rb").read()
        assert is_linearized(raw)
        assert raw.count(b"%%EOF") == 2  # the trap: two markers, one version
        assert not is_linearized(open(create_clean_pdf(), "rb").read())

    def test_linearized_file_is_one_version(self):
        from src.modules.shared.pdf_objects import find_eof_positions
        from src.modules.structure.versions.history import get_modification_history
        path = _linearized_copy("lin.pdf")
        assert len(find_eof_positions(open(path, "rb").read())) == 1
        assert count_incremental_updates(path) == 1
        assert get_modification_history(path)["version_count"] == 1

    def test_linearized_file_raises_no_incremental_update_flag(self):
        path = _linearized_copy("lin.pdf")
        codes = [f.code for f in check_incremental_updates(path)]
        assert "STRUCT_INCREMENTAL_UPDATES" not in codes

    def test_edit_after_linearization_is_still_one_revision(self):
        """Linearize, then an incremental save: exactly one real edit."""
        path = _linearized_copy("lin_edited.pdf")
        doc = fitz.open(path)
        doc[0].insert_text((100, 200), "ajout")
        doc.saveIncr()
        doc.close()
        assert count_incremental_updates(path) == 2
        codes = [f.code for f in check_incremental_updates(path)]
        assert "STRUCT_INCREMENTAL_UPDATES" in codes
