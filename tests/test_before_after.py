"""The before/after slider: the earlier version kept inside an edited PDF."""

from __future__ import annotations

import io

import fitz
import numpy as np
from PIL import Image

from src.before_after import changed_regions, find_recovered_version, render_version_page


def _original(tmp_path) -> str:
    """A one-page invoice saved once: a single version."""
    path = tmp_path / "invoice.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Facture 2026-0912")
    page.insert_text((72, 120), "Total TTC 1 200,00 EUR")
    doc.save(path)
    doc.close()
    return str(path)


def _edit_incrementally(path: str, edit) -> bytes:
    """Apply `edit(doc)` and append it as a new version, the way editors save."""
    doc = fitz.open(path)
    edit(doc)
    doc.save(path, incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP)
    doc.close()
    with open(path, "rb") as handle:
        return handle.read()


def _stamp_total(doc: fitz.Document) -> None:
    # Cover the old total and write a new one over it.
    page = doc[0]
    page.draw_rect(fitz.Rect(70, 105, 300, 125), color=(1, 1, 1), fill=(1, 1, 1))
    page.insert_text((72, 120), "Total TTC 2 200,00 EUR")


# --- changed_regions -------------------------------------------------------


def test_identical_renders_have_no_change():
    page = np.full((100, 100), 255, np.uint8)
    assert changed_regions(page, page.copy()) is None


def test_a_changed_square_is_one_region_in_page_fractions():
    before = np.full((100, 100), 255, np.uint8)
    after = before.copy()
    after[30:40, 20:30] = 0
    [(left, top, width, height)] = changed_regions(before, after)
    # The region is grown by the merge distance, so it starts at or just
    # before the square and covers it.
    assert 0.15 <= left <= 0.2 and 0.25 <= top <= 0.3
    assert left + width >= 0.3 and top + height >= 0.4


def test_antialiasing_noise_is_not_a_change():
    before = np.full((100, 100), 255, np.uint8)
    after = before.copy()
    after[50, 50] = 250  # far below the threshold
    assert changed_regions(before, after) is None


def test_a_resized_page_is_changed_as_a_whole():
    assert changed_regions(np.zeros((10, 10), np.uint8), np.zeros((12, 10), np.uint8)) == [(0.0, 0.0, 1.0, 1.0)]


# --- find_recovered_version --------------------------------------------------


def test_single_version_file_has_no_earlier_version(tmp_path):
    with open(_original(tmp_path), "rb") as handle:
        assert find_recovered_version(handle.read()) is None


def test_a_warning_left_by_an_earlier_file_does_not_hide_the_original(tmp_path):
    data = _edit_incrementally(_original(tmp_path), _stamp_total)
    for _ in range(3):  # MuPDF holds a repeated warning back until it is read
        fitz.mupdf.fz_warn("left by another file")
    assert find_recovered_version(data) is not None


def test_edited_total_is_recovered_with_its_region(tmp_path):
    path = _original(tmp_path)
    data = _edit_incrementally(path, _stamp_total)

    found = find_recovered_version(data)

    assert found is not None
    assert (found.version, found.version_count, found.pages) == (1, 2, [0])
    # The change sits on the total's line, about 120 pt down an 842 pt page.
    tops = [top for _left, top, _width, height in found.regions[0]]
    assert any(0.1 < top < 0.16 for top in tops)


def test_metadata_only_edit_shows_no_slider(tmp_path):
    path = _original(tmp_path)
    data = _edit_incrementally(path, lambda doc: doc.set_metadata({"producer": "Other tool"}))
    assert find_recovered_version(data) is None


def test_garbage_is_not_an_error():
    assert find_recovered_version(b"%PDF-1.7\n%%EOF\nnot a pdf\n%%EOF\n") is None


def test_original_and_submitted_render_differently(tmp_path):
    data = _edit_incrementally(_original(tmp_path), _stamp_total)
    found = find_recovered_version(data)

    original = Image.open(io.BytesIO(render_version_page(data, found.end, 0)))
    submitted = Image.open(io.BytesIO(render_version_page(data, None, 0)))

    assert original.size == submitted.size
    assert np.asarray(original).tobytes() != np.asarray(submitted).tobytes()


def test_a_cut_that_needs_repair_is_not_an_earlier_version():
    # A "%%EOF" comment inside a page's drawing commands: cutting there
    # leaves half a page that MuPDF must repair, not a version anyone saved
    # (in real files, an attached e-invoice XML does this). Rendered, it
    # differs from the full page, so without the repair check it would show
    # as "the total was added afterwards".
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Facture 2026-0912")
    xref = page.get_contents()[0]
    tail = b"\n%%EOF\nBT /helv 11 Tf 72 120 Td (Total TTC 2 200,00 EUR) Tj ET\n"
    doc.update_stream(xref, doc.xref_stream(xref) + tail, compress=False)
    data = doc.tobytes(deflate=False, expand=255)
    doc.close()

    assert find_recovered_version(data) is None
