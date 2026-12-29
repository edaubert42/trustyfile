"""
Tests for Module F: Embedded Images Analysis.

This module checks:
- Screenshot detection (screen-resolution-sized images)
- Resolution consistency (logo 72dpi vs document 300dpi)
- Heavy JPEG compression (re-saved images)
- Image count anomalies
- Missing images (unusual for branded invoices)
- Image-only PDFs (no text layer = possible screenshot/scan)
- Paste artifact detection (focused on amount regions)

Most checks take ImageInfo objects, so no real PDFs needed.
Image-only and paste detection tests use programmatic PDFs via fitz.
"""

import os
import pytest
import fitz  # PyMuPDF
import numpy as np
import cv2
from src.models import Flag
from src.modules.images import (
    ImageInfo,
    check_screenshot_dimensions,
    check_resolution_consistency,
    check_heavy_compression,
    check_image_count,
    check_no_images,
    check_image_only_pdf,
    find_amount_regions,
    check_paste_artifacts,
    SCREEN_RESOLUTIONS,
)


# =============================================================================
# HELPERS
# =============================================================================

def make_image(
    width: int = 200,
    height: int = 100,
    filter: str = "FlateDecode",
    size_bytes: int = 10000,
    dpi_x: float = 150.0,
    dpi_y: float = 150.0,
    page: int = 0,
) -> ImageInfo:
    """Shortcut to create an ImageInfo for testing."""
    return ImageInfo(
        xref=1,
        page=page,
        width=width,
        height=height,
        colorspace="DeviceRGB",
        bpc=8,
        filter=filter,
        size_bytes=size_bytes,
        dpi_x=dpi_x,
        dpi_y=dpi_y,
    )


# =============================================================================
# TEST check_screenshot_dimensions
# =============================================================================

class TestCheckScreenshotDimensions:
    """
    Images matching common screen resolutions (1920x1080, etc.)
    suggest the document is a screenshot, not a real PDF.
    """

    @pytest.mark.parametrize("width, height", [
        (1920, 1080),   # Full HD
        (1366, 768),    # Common laptop
        (2560, 1440),   # 2K
        (3840, 2160),   # 4K
        (1280, 720),    # HD
    ])
    def test_screen_resolution_flagged(self, width, height):
        images = [make_image(width=width, height=height)]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_SCREENSHOT_DETECTED"
        assert flags[0].severity == "high"

    def test_rotated_screen_flagged(self):
        """Portrait orientation (1080x1920) should also match."""
        images = [make_image(width=1080, height=1920)]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 1

    def test_within_tolerance(self):
        """Within the tightened 20px tolerance should match; beyond it should not."""
        # 1920x1080 + 10px each way → still a screenshot
        images = [make_image(width=1930, height=1075)]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 1

    def test_beyond_tolerance_not_flagged(self):
        """A4 at 90 PPI (744x1052) must NOT match iPad (768x1024) — the FP that drove 50→20px."""
        images = [make_image(width=744, height=1052)]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 0

    def test_normal_image_not_flagged(self):
        """A small logo (200x100) is not a screenshot."""
        images = [make_image(width=200, height=100)]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 0

    def test_empty_list(self):
        assert check_screenshot_dimensions([]) == []

    def test_multiple_images_one_screenshot(self):
        """Only the screenshot-sized image should be flagged."""
        images = [
            make_image(width=200, height=100),   # normal logo
            make_image(width=1920, height=1080),  # screenshot
            make_image(width=300, height=50),     # normal banner
        ]
        flags = check_screenshot_dimensions(images)
        assert len(flags) == 1


# =============================================================================
# TEST check_resolution_consistency
# =============================================================================

class TestCheckResolutionConsistency:
    """
    Mixed DPI values suggest images come from different sources.
    A logo at 72dpi + document at 300dpi = pasted logo.
    """

    def test_consistent_dpi_no_flag(self):
        """All images at ~150 DPI → consistent, no flag."""
        images = [
            make_image(dpi_x=150, dpi_y=150),
            make_image(dpi_x=155, dpi_y=145),
        ]
        flags = check_resolution_consistency(images)
        assert len(flags) == 0

    def test_inconsistent_dpi_flagged(self):
        """72 DPI vs 300 DPI (>2.5x ratio) → medium flag."""
        images = [
            make_image(dpi_x=72, dpi_y=72),
            make_image(dpi_x=300, dpi_y=300),
        ]
        flags = check_resolution_consistency(images)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_RESOLUTION_MISMATCH"
        assert flags[0].severity == "medium"

    def test_single_image_no_flag(self):
        """Can't compare with only one image."""
        images = [make_image(dpi_x=72, dpi_y=72)]
        flags = check_resolution_consistency(images)
        assert len(flags) == 0

    def test_zero_dpi_ignored(self):
        """Images with 0 DPI should be skipped, not cause errors."""
        images = [
            make_image(dpi_x=0, dpi_y=0),
            make_image(dpi_x=150, dpi_y=150),
        ]
        flags = check_resolution_consistency(images)
        assert len(flags) == 0  # Can't compare — only 1 valid DPI


# =============================================================================
# TEST check_heavy_compression
# =============================================================================

class TestCheckHeavyCompression:
    """
    Heavy JPEG compression (>50:1 ratio) suggests the image
    was re-saved multiple times, losing quality each time.
    """

    def test_heavy_compression_flagged(self):
        """
        1000x1000 RGB = 3,000,000 bytes uncompressed.
        File 25,000 bytes → ratio 120:1 → exceeds the 80:1 threshold → flagged.
        """
        images = [make_image(
            width=1000, height=1000,
            filter="DCTDecode",  # JPEG
            size_bytes=25000,
        )]
        flags = check_heavy_compression(images)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_HEAVY_COMPRESSION"

    def test_a_letterhead_on_every_page_counts_once(self):
        """Two small pictures on six pages: one finding, for the most compressed one, not twelve."""
        images = [make_image(width=1000, height=1000, filter="DCTDecode", size_bytes=size, page=page)
                  for page in range(6) for size in (30000, 20000)]
        [flag] = check_heavy_compression(images)
        assert flag.severity == "medium"
        assert flag.details["compression_ratio"] == 150
        assert flag.details["page"] == 0

    def test_normal_compression_not_flagged(self):
        """
        1000x1000 RGB = 3,000,000 bytes.
        If file is 300,000 bytes → ratio = 10:1 → normal.
        """
        images = [make_image(
            width=1000, height=1000,
            filter="DCTDecode",
            size_bytes=300000,
        )]
        flags = check_heavy_compression(images)
        assert len(flags) == 0

    def test_png_not_checked(self):
        """Only JPEG (DCTDecode) should be checked for compression."""
        images = [make_image(
            width=1000, height=1000,
            filter="FlateDecode",  # PNG/ZIP, not JPEG
            size_bytes=100,  # Very small but irrelevant
        )]
        flags = check_heavy_compression(images)
        assert len(flags) == 0

    def test_zero_size_not_checked(self):
        """Images with unknown size should be skipped."""
        images = [make_image(
            width=1000, height=1000,
            filter="DCTDecode",
            size_bytes=0,
        )]
        flags = check_heavy_compression(images)
        assert len(flags) == 0


# =============================================================================
# TEST check_image_count
# =============================================================================

class TestCheckImageCount:
    """Suspicious number of images relative to page count."""

    def test_normal_count_no_flag(self):
        """5 images on 2 pages is normal."""
        images = [make_image() for _ in range(5)]
        flags = check_image_count(images, page_count=2)
        assert len(flags) == 0

    def test_excessive_count_flagged(self):
        """20 images on 1 page → flagged."""
        images = [make_image() for _ in range(20)]
        flags = check_image_count(images, page_count=1)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_EXCESSIVE_COUNT"

    def test_many_images_many_pages_ok(self):
        """30 images across 10 pages = 3 per page → fine."""
        images = [make_image() for _ in range(30)]
        flags = check_image_count(images, page_count=10)
        assert len(flags) == 0

    def test_empty_images(self):
        flags = check_image_count([], page_count=1)
        assert len(flags) == 0


# =============================================================================
# TEST check_no_images
# =============================================================================

class TestCheckNoImages:
    """
    Most branded invoices have at least a logo.
    No images at all is slightly unusual.
    """

    def test_no_images_with_text_flagged(self):
        """Substantial text but no images → low flag."""
        flags = check_no_images([], text_length=1000)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_NO_IMAGES"
        assert flags[0].severity == "low"

    def test_no_images_no_text_ok(self):
        """Empty document with no images → no flag (nothing to analyze)."""
        flags = check_no_images([], text_length=100)
        assert len(flags) == 0

    def test_has_images_no_flag(self):
        """Document with images → no flag."""
        images = [make_image()]
        flags = check_no_images(images, text_length=1000)
        assert len(flags) == 0


# =============================================================================
# TEST check_image_only_pdf
# =============================================================================

class TestCheckImageOnlyPdf:
    """
    Detect PDFs that are entirely images with no real text layer.
    This catches screenshots and scans saved as PDF.
    """

    def test_full_page_image_no_text_flagged(self):
        """One full-page image + no text → medium flag (could be a legitimate scan)."""
        images = [make_image(width=800, height=1000)]
        flags = check_image_only_pdf(images, text_length=0, page_count=1)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_IMAGE_ONLY_PDF"
        assert flags[0].severity == "medium"

    def test_full_page_image_little_text_flagged(self):
        """Full-page image + very little text (< 200 chars/page) → medium flag."""
        images = [make_image(width=800, height=1000)]
        flags = check_image_only_pdf(images, text_length=100, page_count=1)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_MOSTLY_IMAGE_PDF"
        assert flags[0].severity == "medium"

    def test_full_page_image_with_text_no_flag(self):
        """Full-page image + substantial text → no flag (probably scanned + OCR)."""
        images = [make_image(width=800, height=1000)]
        flags = check_image_only_pdf(images, text_length=2000, page_count=1)
        assert len(flags) == 0

    def test_small_images_no_text_no_flag(self):
        """Small images (logos) + no text → not image-only (images don't cover page)."""
        images = [make_image(width=200, height=100)]
        flags = check_image_only_pdf(images, text_length=0, page_count=1)
        assert len(flags) == 0

    def test_no_images_no_flag(self):
        """No images at all → not image-only."""
        flags = check_image_only_pdf([], text_length=0, page_count=1)
        assert len(flags) == 0

    def test_multi_page_scan(self):
        """4-page scan (1 full-page image per page, no text) → flagged."""
        images = [
            make_image(width=800, height=1000, page=0),
            make_image(width=800, height=1000, page=1),
            make_image(width=800, height=1000, page=2),
            make_image(width=800, height=1000, page=3),
        ]
        flags = check_image_only_pdf(images, text_length=0, page_count=4)
        assert len(flags) == 1
        assert flags[0].code == "IMAGES_IMAGE_ONLY_PDF"

    def test_mixed_pages_not_flagged(self):
        """Half the pages have big images but half don't → not triggered."""
        images = [
            make_image(width=800, height=1000, page=0),
        ]
        # 1 full-page image for 3 pages → 33% coverage, below 80% threshold
        flags = check_image_only_pdf(images, text_length=0, page_count=3)
        assert len(flags) == 0

    def test_zero_pages_no_crash(self):
        """Edge case: zero pages should not crash."""
        flags = check_image_only_pdf([], text_length=0, page_count=0)
        assert len(flags) == 0


# =============================================================================
# FIXTURES for PDF-based tests
# =============================================================================

@pytest.fixture
def pdf_dir(tmp_path):
    """A directory of its own for each test's PDFs (tests run in parallel)."""
    return str(tmp_path)


def create_pdf_with_text(pdf_dir, filename, text, position=(100, 100)):
    """Create a simple PDF with text at a given position."""
    path = os.path.join(pdf_dir, filename)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(position, text)
    doc.save(path)
    doc.close()
    return path


def create_image_only_pdf(pdf_dir, filename):
    """
    Create a PDF that is a single full-page image with no text layer.
    This simulates a screenshot saved as PDF.
    """
    path = os.path.join(pdf_dir, filename)
    doc = fitz.open()
    page = doc.new_page()

    # Create a pixmap (bitmap image) to insert as a full-page image.
    # No alpha channel (0) so set_rect takes 3 color values (R, G, B).
    img_w, img_h = 595, 842
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, img_w, img_h), 0)
    pixmap.set_rect(pixmap.irect, (250, 250, 250))  # Light gray background

    # Insert image covering the full page
    page.insert_image(page.rect, pixmap=pixmap)

    doc.save(path)
    doc.close()
    return path


# =============================================================================
# TEST find_amount_regions
# =============================================================================

class TestFindAmountRegions:
    """
    find_amount_regions locates text blocks containing currency amounts.
    It returns pixel coordinates scaled by the zoom factor.
    """

    def test_finds_euro_amount(self, pdf_dir):
        """A PDF with '100,00 €' should return one region."""
        path = create_pdf_with_text(pdf_dir, "euro.pdf", "Total: 100,00 €")
        doc = fitz.open(path)
        regions = find_amount_regions(doc[0], zoom=2.0)
        doc.close()
        assert len(regions) >= 1
        # Each region is (x0, y0, x1, y1)
        for r in regions:
            assert len(r) == 4
            assert all(isinstance(c, int) for c in r)

    def test_finds_dollar_amount(self, pdf_dir):
        """A PDF with '$50.00' should return one region."""
        path = create_pdf_with_text(pdf_dir, "dollar.pdf", "Price: $50.00")
        doc = fitz.open(path)
        regions = find_amount_regions(doc[0], zoom=2.0)
        doc.close()
        assert len(regions) >= 1

    def test_no_amounts_empty_list(self, pdf_dir):
        """A PDF with no numbers should return empty list."""
        path = create_pdf_with_text(pdf_dir, "noamount.pdf", "Hello World")
        doc = fitz.open(path)
        regions = find_amount_regions(doc[0], zoom=2.0)
        doc.close()
        assert len(regions) == 0

    def test_zoom_scales_coordinates(self, pdf_dir):
        """Higher zoom should produce larger coordinates."""
        path = create_pdf_with_text(pdf_dir, "zoom.pdf", "Total: 99,99 €")
        doc = fitz.open(path)
        regions_1x = find_amount_regions(doc[0], zoom=1.0)
        regions_2x = find_amount_regions(doc[0], zoom=2.0)
        doc.close()
        if regions_1x and regions_2x:
            # At zoom=2, coordinates should be roughly 2x larger
            assert regions_2x[0][0] > regions_1x[0][0]


# =============================================================================
# TEST check_paste_artifacts
# =============================================================================

class TestCheckPasteArtifacts:
    """
    Paste detection focused on amount regions.
    Digital PDFs (no noise) should never trigger.
    """

    def test_clean_digital_pdf_no_flags(self, pdf_dir):
        """A purely digital PDF has zero noise → paste detection skipped."""
        path = create_pdf_with_text(
            pdf_dir, "digital.pdf",
            "Facture n° 2024-001\nTotal: 150,00 €\nTVA: 30,00 €"
        )
        flags = check_paste_artifacts(path)
        assert len(flags) == 0

    def test_no_amounts_no_flags(self, pdf_dir):
        """A PDF without any amounts → nothing to analyze."""
        path = create_pdf_with_text(
            pdf_dir, "noamounts.pdf",
            "This document has no numbers or currency values."
        )
        flags = check_paste_artifacts(path)
        assert len(flags) == 0

    def test_nonexistent_file_no_crash(self):
        """Missing file should return empty list, not crash."""
        flags = check_paste_artifacts("/nonexistent/file.pdf")
        assert len(flags) == 0

    def test_image_only_pdf_no_paste_flags(self, pdf_dir):
        """
        An image-only PDF (no text layer) has no amount regions
        to analyze, so paste detection returns no flags.
        (Image-only detection is handled by check_image_only_pdf instead.)
        """
        path = create_image_only_pdf(pdf_dir, "imageonly.pdf")
        flags = check_paste_artifacts(path)
        assert len(flags) == 0


# =============================================================================
# EXIF checks (audit item 21): date-after-doc (medium) + editor software (low)
# =============================================================================
import io
from datetime import datetime, timezone

from PIL import Image

from src.modules.images import _read_exif, check_exif_metadata


def _jpeg_bytes(exif_datetime: str | None = None, software: str | None = None) -> bytes:
    img = Image.new("RGB", (40, 40), "white")
    exif = Image.Exif()
    if exif_datetime:
        exif[306] = exif_datetime            # DateTime
    if software:
        exif[305] = software                 # Software
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _jpeg_bytes_with_original(
    datetime_str: str | None = None,
    original_str: str | None = None,
    software: str | None = None,
) -> bytes:
    """Like _jpeg_bytes, but can set DateTime and DateTimeOriginal to
    DIFFERENT/CONFLICTING values, so tests can prove which one wins.

    - datetime_str  -> tag 306 (DateTime / last save), top-level IFD.
    - original_str  -> tag 36867 (DateTimeOriginal / capture time), stored
      in the EXIF sub-IFD (0x8769), same as real cameras/exporters do.
    """
    img = Image.new("RGB", (40, 40), "white")
    exif = Image.Exif()
    if datetime_str:
        exif[306] = datetime_str              # DateTime (last save)
    if original_str:
        exif[0x8769] = {36867: original_str}  # DateTimeOriginal (capture)
    if software:
        exif[305] = software                  # Software
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _pdf_with_jpeg(tmp_path, jpeg: bytes) -> str:
    import fitz
    p = tmp_path / "img.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(36, 36, 136, 136), stream=jpeg)
    doc.save(str(p)); doc.close()
    return str(p)


DOC_DATE = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)


class TestReadExif:
    def test_reads_datetime_and_software(self):
        dt, sw = _read_exif(_jpeg_bytes("2026:03:01 10:00:00", "Adobe Photoshop 25.0"))
        assert dt == datetime(2026, 3, 1, 10, 0, 0)
        assert sw == "Adobe Photoshop 25.0"

    def test_no_exif(self):
        assert _read_exif(_jpeg_bytes()) == (None, None)

    def test_corrupt_bytes_silent(self):
        assert _read_exif(b"\xff\xd8not-really-a-jpeg") == (None, None)

    def test_prefers_datetime_original_over_datetime(self):
        """DateTimeOriginal (capture) must win over DateTime (last save),
        even though DateTime is the LATER of the two timestamps.

        This is the FP guard: an old logo that gets re-exported/re-saved
        later only bumps DateTime, not DateTimeOriginal. If _read_exif took
        the max of the two (as it used to), the re-save would masquerade as
        a "future" capture relative to the document.
        """
        jpeg = _jpeg_bytes_with_original(
            datetime_str="2026:06:01 10:00:00",   # DateTime: later (re-save)
            original_str="2024:01:01 10:00:00",   # DateTimeOriginal: earlier (capture)
        )
        dt, _ = _read_exif(jpeg)
        assert dt == datetime(2024, 1, 1, 10, 0, 0)


class TestExifChecks:
    def test_image_created_after_doc_flagged_medium(self, tmp_path):
        path = _pdf_with_jpeg(tmp_path, _jpeg_bytes("2026:03:01 10:00:00"))
        flags = check_exif_metadata(path, DOC_DATE)
        assert [f.code for f in flags] == ["IMAGES_EXIF_DATE_AFTER_DOC"]
        assert flags[0].severity == "medium"

    def test_image_created_before_doc_clears(self, tmp_path):
        """Old logo in a new invoice: perfectly normal (spec: NOT flagged)."""
        path = _pdf_with_jpeg(tmp_path, _jpeg_bytes("2024:06:01 10:00:00"))
        assert check_exif_metadata(path, DOC_DATE) == []

    def test_resave_after_doc_not_flagged_when_capture_before_doc(self, tmp_path):
        """FP guard: old logo (DateTimeOriginal BEFORE the doc) that was
        re-saved/re-exported later (DateTime AFTER the doc) must NOT fire
        IMAGES_EXIF_DATE_AFTER_DOC. Capture time is what matters, not the
        last-save timestamp.
        """
        jpeg = _jpeg_bytes_with_original(
            datetime_str="2026:03:01 10:00:00",   # DateTime: AFTER doc date
            original_str="2024:06:01 10:00:00",   # DateTimeOriginal: BEFORE doc date
        )
        path = _pdf_with_jpeg(tmp_path, jpeg)
        assert check_exif_metadata(path, DOC_DATE) == []

    def test_within_24h_slack_clears(self, tmp_path):
        """Timezone slop: same-day EXIF stamps never fire (24h margin)."""
        path = _pdf_with_jpeg(tmp_path, _jpeg_bytes("2026:01:16 06:00:00"))
        assert check_exif_metadata(path, DOC_DATE) == []

    def test_editor_software_flagged_low(self, tmp_path):
        path = _pdf_with_jpeg(tmp_path, _jpeg_bytes(software="Adobe Photoshop 25.0"))
        flags = check_exif_metadata(path, DOC_DATE)
        assert [f.code for f in flags] == ["IMAGES_EXIF_EDITOR_SOFTWARE"]
        assert flags[0].severity == "low"

    def test_missing_doc_date_skips_date_check(self, tmp_path):
        path = _pdf_with_jpeg(tmp_path, _jpeg_bytes("2026:03:01 10:00:00"))
        assert check_exif_metadata(path, None) == []

    def test_one_flag_per_code_max(self, tmp_path):
        """Two offending images -> still one flag (details carry the list)."""
        import fitz
        p = tmp_path / "img2.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_image(fitz.Rect(36, 36, 136, 136),
                          stream=_jpeg_bytes("2026:03:01 10:00:00"))
        page.insert_image(fitz.Rect(150, 36, 250, 136),
                          stream=_jpeg_bytes("2026:04:01 10:00:00"))
        doc.save(str(p)); doc.close()
        flags = check_exif_metadata(str(p), DOC_DATE)
        assert len(flags) == 1
        assert len(flags[0].details["images"]) == 2


# =============================================================================
# Paste detection on rotated pages and digital pages with a photo
# =============================================================================

def _noise_png(width: int, height: int) -> bytes:
    """A grey image full of random sensor-like noise."""
    rng = np.random.default_rng(0)
    pixels = rng.normal(128, 80, (height, width)).clip(0, 255).astype(np.uint8)
    return cv2.imencode(".png", pixels)[1].tobytes()


def _amount_page(tmp_path, name: str, image_rect, white_patch: bool, rotate: int = 0) -> str:
    """A page with a noisy image at image_rect and "Total: 1 250,00 €" at (60, 300).

    The text ends at x=140: an image from x=150 lies in its neighbourhood
    but not under it.
    """
    path = tmp_path / name
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(*image_rect), stream=_noise_png(600, 600))
    if white_patch:   # Paint-style paste: a clean box with the new amount
        page.draw_rect(fitz.Rect(55, 285, 200, 305), color=None, fill=(1, 1, 1))
    # Light grey text: its glyph edges stay below the scan noise.
    page.insert_text((60, 300), "Total: 1 250,00 €", fontname="helv", fontsize=11,
                     color=(0.8, 0.8, 0.8))
    page.set_rotation(rotate)
    doc.save(str(path))
    doc.close()
    return str(path)


class TestPasteDetectionScope:
    def test_amount_pasted_on_a_scan_is_flagged(self, tmp_path):
        path = _amount_page(tmp_path, "scan.pdf", (0, 0, 595, 842), white_patch=True)
        assert [f.code for f in check_paste_artifacts(path)] == ["IMAGES_PASTE_NOISE_ANOMALY"]

    def test_vector_amount_next_to_a_photo_is_not_checked(self, tmp_path):
        path = _amount_page(tmp_path, "photo.pdf", (150, 200, 595, 450), white_patch=False)
        assert check_paste_artifacts(path) == []

    def test_regions_follow_page_rotation(self, tmp_path):
        path = _amount_page(tmp_path, "rot.pdf", (0, 0, 595, 842), white_patch=False, rotate=90)
        doc = fitz.open(path)
        page = doc[0]
        (x0, y0, x1, y1), = find_amount_regions(page, zoom=1.0)
        doc.close()
        # Rotated 90°: the page renders 842 wide, 595 tall, and a line of
        # text becomes a tall, narrow box near the right edge.
        assert x1 <= 842 and y1 <= 595
        assert (y1 - y0) > (x1 - x0)
