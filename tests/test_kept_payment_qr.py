"""A payment QR code the file keeps and no page shows (src/modules/visual/kept_payment_qr.py)."""

import io
import time

import cv2
import fitz
import numpy as np
import pytest
from PIL import Image

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.visual.kept_payment_qr import check_kept_payment_qr
from src.modules.visual import analyze_visual
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

IBAN = "FR76 3000 6000 0112 3456 7890 189"
OTHER = "FR03 3000 4028 3700 0105 4321 944"
PAGE = f"Facture FA-2026-1042  Total TTC : 2 400,00 EUR  IBAN : {IBAN}"


def _pixels(iban=OTHER, amount="EUR2400.00", module=4, border=0, about="") -> np.ndarray:
    payload = f"BCD\n002\n1\nSCT\n\nATELIER NOVALIS SAS\n{iban}\n{amount}\n\n\n{about}"
    code = cv2.QRCodeEncoder_create().encode(payload)
    code = cv2.resize(code, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(code, *[border * module] * 4, cv2.BORDER_CONSTANT, value=255)


def _image(doc, pixels, space="/DeviceGray", bits=8, more="") -> int:
    xref = doc.get_new_xref()
    height, width = pixels.shape[:2]
    kind = f"/ColorSpace{space}" if space else "/ImageMask true"
    doc.update_object(xref, f"<</Type/XObject/Subtype/Image/Width {width}/Height {height}{kind}"
                            f"/BitsPerComponent {bits}{more}>>")
    doc.update_stream(xref, pixels.tobytes())
    return xref


def _file(tmp_path, *kept, shown=None, text=PAGE) -> str:
    """An invoice, the code it shows, and the images it keeps."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((40, 72), text, fontsize=9)
    if shown is not None:
        ok, png = cv2.imencode(".png", shown)
        page.insert_image(fitz.Rect(300, 200, 500, 400), stream=png.tobytes())
    for add in kept:
        add(doc)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _kept(**options):
    return lambda doc: _image(doc, _pixels(**options))


def _flags(path) -> list:
    return [flag for flag in analyze_visual(extract_pdf_data(path)).flags if "EPC" in flag.code]


def _alternate(doc):
    """The code of the page is right on screen, another one is printed."""
    printed = _image(doc, _pixels())
    screen = doc[0].get_images()[0][0]
    doc.xref_set_key(screen, "Alternates", f"[<</Image {printed} 0 R/DefaultForPrinting true>>]")


def _stencil(doc):
    code = _pixels()
    side = -(-code.shape[1] // 8) * 8
    padded = cv2.copyMakeBorder(code, 0, 0, 0, side - code.shape[1], cv2.BORDER_CONSTANT, value=255)
    bits = np.packbits(padded > 0, axis=1)
    xref = _image(doc, bits, space="", bits=1)
    doc.xref_set_key(xref, "Width", str(side))


def _jpeg_2000(doc):
    data = io.BytesIO()
    Image.fromarray(_pixels()).save(data, "JPEG2000")
    xref = _image(doc, _pixels())
    doc.update_stream(xref, data.getvalue(), compress=False)
    doc.xref_set_key(xref, "Filter", "/JPXDecode")


@pytest.mark.parametrize("add", [
    _kept(),
    _kept(module=1),
    _kept(module=12, border=4),
    lambda doc: _image(doc, np.repeat(_pixels()[:, :, None], 3, axis=2), "/DeviceRGB"),
    lambda doc: _image(doc, 255 - np.repeat(_pixels()[:, :, None], 4, axis=2) // 255 * 255, "/DeviceCMYK"),
    _stencil,
    lambda doc: _image(doc, 255 - _pixels()),
], ids=["gray", "one pixel a module", "large with a margin", "RGB", "CMYK", "stencil", "transparent background"])
def test_kept_code_pays_another_account(tmp_path, add):
    flag, = _flags(_file(tmp_path, add))
    assert (flag.code, flag.severity) == ("VISUAL_QR_EPC_KEPT_MISMATCH", "critical")
    assert flag.details == {"qr_iban": OTHER.replace(" ", ""), "iban": IBAN.replace(" ", "")}


def test_kept_code_asks_for_another_amount(tmp_path):
    flag, = _flags(_file(tmp_path, _kept(iban=IBAN, amount="EUR1200.00")))
    assert flag.details == {"qr_amount": 1200.0}


@pytest.mark.parametrize("about, found", [
    ("FA-2026-1042", [1200.0]), ("Facture FA-2026-1043", []), ("", []),
], ids=["same invoice", "another invoice", "not said"])
def test_other_amount_next_to_the_code_shown(tmp_path, about, found):
    """Invoices made in one go then split keep the codes of the others: not a contradiction."""
    path = _file(tmp_path, _kept(iban=IBAN, amount="EUR1200.00", about=about), shown=_pixels(iban=IBAN, border=4))
    assert [flag.details["qr_amount"] for flag in _flags(path)] == found


@pytest.mark.parametrize("about", [
    "Facture", "ATELIER NOVALIS SAS", "Facture 2026", "Loyer 12/2026", "Au 15/12/2026", "FA-2026-104",
])
def test_generic_message_does_not_name_the_invoice(tmp_path, about):
    """What every invoice of a batch says is no reference, nor is the start of a longer number."""
    path = _file(tmp_path, _kept(iban=IBAN, amount="EUR1200.00", about=about), shown=_pixels(iban=IBAN, border=4),
                 text=f"{PAGE}  ATELIER NOVALIS SAS\nLoyer 12/2026 Au 15/12/2026")
    assert _flags(path) == []


def test_account_comes_before_the_amount(tmp_path):
    path = _file(tmp_path, _kept(iban=IBAN, amount="EUR1200.00", about="FA-2026-1042"), _kept())
    assert [flag.details["qr_iban"] for flag in _flags(path)] == [OTHER.replace(" ", "")]


def test_code_replaced_on_the_page(tmp_path):
    """The code shown agrees with the page: only the one left behind tells."""
    path = _file(tmp_path, _kept(), shown=_pixels(iban=IBAN, border=4))
    assert [flag.details["qr_iban"] for flag in _flags(path)] == [OTHER.replace(" ", "")]


def test_other_code_for_the_printer(tmp_path):
    path = _file(tmp_path, _alternate, shown=_pixels(iban=IBAN, border=4))
    assert [flag.code for flag in _flags(path)] == ["VISUAL_QR_EPC_KEPT_MISMATCH"]


def test_shown_code_is_reported_once(tmp_path):
    path = _file(tmp_path, _kept(), shown=_pixels(border=4))
    assert [flag.code for flag in _flags(path)] == ["VISUAL_QR_EPC_IBAN_MISMATCH"]


@pytest.mark.parametrize("kept, text", [
    ([], PAGE),
    ([_kept(iban=IBAN)], PAGE),
    ([_kept(iban=IBAN, amount="")], PAGE),
    ([_kept(iban=IBAN, amount="EUR70.00"), _kept(iban=IBAN, amount="EUR80.00")], PAGE),
    ([lambda doc: _image(doc, np.full((200, 200), 128, np.uint8))], PAGE),
    ([lambda doc: _image(doc, _pixels(module=50))], PAGE),
    ([_jpeg_2000], PAGE),
    ([_kept()], "Facture sans compte ni montant"),
], ids=["no image", "same code", "amount left open", "codes of a batch", "logo", "too large", "JPEG 2000", "nothing printed"])
def test_silent(tmp_path, kept, text):
    assert _flags(_file(tmp_path, *kept, text=text)) == []


def test_long_document_is_not_read(tmp_path):
    """The codes shown are looked for on the first pages only."""
    path = _file(tmp_path, _kept(), lambda doc: [doc.new_page() for _ in range(20)])
    assert _flags(path) == []


def test_free_object_and_broken_image(tmp_path):
    """One object that cannot be read does not hide the others."""
    def broken(doc):
        xref = _image(doc, _pixels(), more="/Filter/DCTDecode")
        doc.get_new_xref()
        assert xref
    path = _file(tmp_path, broken, _kept())
    assert len(_flags(path)) == 1


def test_many_images_do_not_block(tmp_path):
    noise = np.random.default_rng(1).integers(0, 256, (2_000, 2_000), np.uint8)
    path = _file(tmp_path, *[lambda doc: _image(doc, noise)] * 3, *[lambda doc: _image(doc, noise[:300, :300])] * 200)
    start = time.perf_counter()
    check_kept_payment_qr(path, [], PAGE)
    assert time.perf_counter() - start < 10


def test_document_is_to_check(tmp_path):
    """A file written by PyMuPDF is never GENUINE: only the score can show the drop."""
    clean = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path))
    result = TrustyFileAnalyzer(enable_external=False).analyze(_file(tmp_path, _kept()))
    assert result.band == "REVIEW"
    assert result.trust_score < clean.trust_score


def test_sentences(tmp_path):
    account, = _flags(_file(tmp_path, _kept()))
    amount, = _flags(_file(tmp_path, _kept(iban=IBAN, amount="EUR1200.00")))
    for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
        assert account.details["qr_iban"] in templates[account.code](account)
        assert "200" in templates[amount.code](amount) and "EUR" in templates[amount.code](amount)
