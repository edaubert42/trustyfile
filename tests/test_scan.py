"""A scan holds pictures and nothing else; what was laid on it stays suspicious when saved."""

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.scan import is_only_pictures

A4 = fitz.Rect(0, 0, 595, 842)


def _picture(box=A4, text="Total 840,00") -> bytes:
    """A page of text drawn as a picture of the size of `box`."""
    with fitz.open() as doc:
        page = doc.new_page(width=box.width, height=box.height)
        for y in range(20, int(box.height), 40):
            page.insert_text((20, y), text, fontsize=11)
        return page.get_pixmap(dpi=100).tobytes("png")


def _whole(page):
    page.insert_image(A4, stream=_picture())


def _bands(page):
    for top in range(0, 842, 50):    # one more point than its height: the bands touch
        band = fitz.Rect(0, top, 595, min(top + 51, 842))
        page.insert_image(band, stream=_picture(band), keep_proportion=False)


def _white_box(page):
    _whole(page)
    page.draw_rect((300, 700, 400, 720), color=None, fill=(1, 1, 1))


def _new_text(page):
    _whole(page)
    page.insert_text((300, 700), "9 417,63")


def _pasted_picture(page, pages=_whole):
    pages(page)
    box = fitz.Rect(300, 690, 380, 710)
    page.insert_image(box, stream=_picture(box, "9 417,63"), keep_proportion=False)


def _pasted_on_bands(page):
    _pasted_picture(page, _bands)


def _pasted_in_the_margin(page):
    page.insert_image((0, 0, 595, 700), stream=_picture(), keep_proportion=False)
    page.insert_image((300, 750, 380, 770), stream=_picture(), keep_proportion=False)


def _pasted_far_off_the_page(page):
    _whole(page)
    page.insert_image((480, 0, 3480, 842), stream=_picture(), keep_proportion=False)


def _clip(page, path: bytes):
    """The whole scan, drawn through a clip."""
    _whole(page)
    doc, xref = page.parent, page.get_contents()[-1]
    doc.update_stream(xref, b"q " + path + b" n " + doc.xref_stream(xref) + b" Q")


def _clipped_to_the_page(page):
    _clip(page, b"0 0 595 842 re W")


def _hole(page):
    _clip(page, b"0 0 595 842 re 385 157 175 20 re W*")


def _bottom_cut(page):
    _clip(page, b"0 100 595 742 re W")


def _clipped_by_letters(page):
    page.insert_font("helv")
    _clip(page, b"BT /helv 900 Tf 7 Tr 0 100 Td (M) Tj ET")


def _too_many_pieces(page):
    for number in range(201):
        page.insert_image((0, number * 4, 595, number * 4 + 4), stream=_picture(fitz.Rect(0, 0, 50, 50)),
                          keep_proportion=False)


def _note(page):
    _whole(page)
    page.add_freetext_annot((300, 690, 380, 710), "9 417,63")


def _small_picture(page):
    page.insert_image((20, 20, 70, 90), stream=_picture())


def _write(path, *pages):
    with fitz.open() as doc:
        for draw in pages:
            draw(doc.new_page(width=595, height=842))
        doc.set_metadata({"producer": "ScanWorks", "creationDate": "D:20250110100000", "modDate": "D:20260610100000"})
        data = doc.tobytes(garbage=3)
    path.write_bytes(data)
    return str(path)


@pytest.mark.parametrize("pages, expected", [
    ([_whole], True), ([_bands], True), ([_whole, _whole], True),
    ([_white_box], False), ([_new_text], False), ([_pasted_picture], False), ([_pasted_on_bands], False),
    ([_pasted_far_off_the_page], False), ([_clipped_to_the_page], True), ([_hole], False),
    ([_bottom_cut], False), ([_clipped_by_letters], False), ([_too_many_pieces], False),
    ([_pasted_in_the_margin], False), ([_note], False), ([_small_picture], False),
    ([_whole, _white_box], False), ([_whole, lambda page: None], False)])
def test_pages_that_are_only_pictures(tmp_path, pages, expected):
    assert is_only_pictures(_write(tmp_path / "scan.pdf", *pages)) is expected


@pytest.mark.parametrize("angle", [90, 180, 270])
@pytest.mark.parametrize("draw, expected", [
    (_whole, True), (_bands, True), (_clipped_to_the_page, True),
    (_pasted_picture, False), (_pasted_on_bands, False), (_hole, False), (_bottom_cut, False)])
def test_a_turned_page(tmp_path, angle, draw, expected):
    def turned(page):
        draw(page)
        page.set_rotation(angle)
    assert is_only_pictures(_write(tmp_path / "scan.pdf", turned)) is expected


def test_a_broken_file_is_no_scan(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"no pdf")
    assert is_only_pictures(tmp_path / "broken.pdf") is False


@pytest.mark.parametrize("draw, band", [(_whole, "UNVERIFIABLE"), (_white_box, "SUSPICIOUS")])
def test_a_scan_saved_later(tmp_path, monkeypatch, draw, band):
    # PyMuPDF signs what it writes, a finding of its own: left out here
    monkeypatch.setattr("src.analyzer.analyze_provenance", lambda *a, **k: _nothing())
    result = TrustyFileAnalyzer(enable_external=False, enable_qr_scan=False).analyze(
        _write(tmp_path / "scan.pdf", draw))
    codes = {flag.code for module in result.modules for flag in module.flags}
    assert "META_DOCUMENT_MODIFIED" in codes
    assert result.band == band


def _nothing():
    from src.models import ModuleResult
    return ModuleResult(module="provenance", flags=[], score=100, confidence=1.0)
