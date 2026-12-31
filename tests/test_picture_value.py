"""OVERLAY_IMAGE_SHOWS_OTHER_VALUE: a picture of another value laid over an amount, a date or an IBAN (issue #465)."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.models import Flag
from src.modules.overlay import picture_value
from src.modules.overlay import analyze_overlay
from src.modules.overlay.picture_value import CODE, MAX_READ, replaced_value
from src.scoring.authenticity import outweighed_codes

AT = (300, 400)                 # where the value stands on the page
OLD_IBAN, NEW_IBAN = "FR76 3000 6000 0112 3456 7890 189", "FR14 2004 1010 0505 0001 3M02 606"


def _picture(text: str, sharp: float = 3) -> tuple[fitz.Pixmap, fitz.Rect]:
    """A picture of the text on white paper, and the place it takes at AT."""
    page = fitz.open().new_page()
    page.insert_text(AT, text, fontsize=11)
    box = fitz.Rect(AT[0] - 3, AT[1] - 12, AT[0] + 3 + fitz.get_text_length(text, "helv", 11), AT[1] + 4)
    return page.get_pixmap(matrix=fitz.Matrix(sharp, sharp), clip=box), box


def _invoice(path, hidden: str, shown: str, pages: int = 1, sharp: float = 3) -> str:
    """An invoice whose value `hidden` lies under a picture of `shown`."""
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page()
        for row in range(8):
            page.insert_text((60, 120 + 20 * row), f"Prestation de conseil numero {row}", fontsize=11)
        page.insert_text((60, AT[1]), "Montant de la facture", fontsize=11)
        page.insert_text(AT, hidden, fontsize=11)
        picture, box = _picture(shown, sharp)
        page.insert_image(box | _picture(hidden)[1], pixmap=picture, keep_proportion=False)
    doc.save(path)
    return str(path)


def _found(path: str) -> list[tuple[str, str]]:
    return [(flag.details["old_value"], flag.details["new_value"])
            for flag in analyze_overlay(extract_pdf_data(path)).flags if flag.code == CODE]


@pytest.mark.parametrize("hidden, shown", [
    ("1 200,00 EUR", "9 200,00 EUR"),
    ("200,00 EUR", "7 200,00 EUR"),               # a digit added in front
    ("04/03/2025", "04/03/2026"),                 # 5 and 6 look alike
    ("4 mars 2026", "4 avril 2026"),
    (OLD_IBAN, NEW_IBAN),
])
def test_another_value_is_named(tmp_path, hidden, shown):
    old, new = (text.removesuffix(" EUR") for text in (hidden, shown))
    assert _found(_invoice(tmp_path / "a.pdf", hidden, shown)) == [(old, new)]


@pytest.mark.parametrize("hidden, shown", [
    ("1 200,00 EUR", "1 200,00 EUR"),             # a picture of the same text
    ("1 200,00 EUR", "LOGO"),
    ("1 200,00 EUR", "PAYE LE 12/03/2026"),       # a stamp: its date replaces no amount
    ("04/03/2026", "PAYE LE 12/03/2026"),
    ("04/03/2026", "VU 12/03/2026"),
])
def test_a_logo_a_stamp_or_a_copy_replaces_nothing(tmp_path, hidden, shown):
    path = _invoice(tmp_path / "a.pdf", hidden, shown)
    assert _found(path) == []
    assert "OVERLAY_IMAGE_OVER_VALUE" in {flag.code for flag in analyze_overlay(extract_pdf_data(path)).flags}


@pytest.mark.parametrize("read, expected", [
    (["9 200,00", "9200,00", "3 200,00"], [("1 200,00", "9 200,00")]),     # one size out of three misreads
    (["9 200,00", "1 200,00", "9 200,00"], []),                            # one size finds the hidden value
    (["9 200,00", "3 200,00", "6 200,00"], []),                            # nothing certain
])
def test_the_three_sizes_must_agree(tmp_path, monkeypatch, read, expected):
    readings = iter(read)
    monkeypatch.setattr(picture_value.pytesseract, "image_to_string", lambda *_, **__: next(readings))
    assert _found(_invoice(tmp_path / "a.pdf", "1 200,00 EUR", "9 200,00 EUR")) == expected


def test_the_document_is_reported_as_changed(tmp_path):
    result = TrustyFileAnalyzer().analyze(_invoice(tmp_path / "a.pdf", "1 200,00 EUR", "9 200,00 EUR"))
    assert result.band == "SUSPICIOUS"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_a_turned_page_is_read_as_the_reader_sees_it(tmp_path, rotation):
    for shown, expected in (("1 200,00 EUR", []), ("9 200,00 EUR", [("1 200,00", "9 200,00")])):
        turned = fitz.open()
        page = turned.new_page(width=842, height=595) if rotation % 180 else turned.new_page()
        page.insert_text((300, 300), "1 200,00 EUR", fontsize=11, rotate=rotation)    # upright once turned
        box = next(fitz.Rect(b[:4]) for b in page.get_text("blocks") if "200" in b[4]) + (-2, -2, 2, 2)
        page.insert_image(box, pixmap=_picture(shown)[0], keep_proportion=False, rotate=rotation)
        page.set_rotation(rotation)
        path = tmp_path / f"{rotation}-turned.pdf"
        turned.save(path)
        assert _found(str(path)) == expected


def test_a_value_seen_through_a_round_stamp_was_not_replaced(tmp_path, monkeypatch):
    """The ring crosses a digit and it is read wrong, but the amount is still there to see."""
    monkeypatch.setattr(picture_value, "_read", lambda *_: "1 208,00 EUR")
    drawn = fitz.open().new_page()
    drawn.draw_circle((330, AT[1] - 4), 40, color=(1, 0, 0), width=1.5)
    box = fitz.Rect(285, AT[1] - 49, 375, AT[1] + 41)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(AT, "1 200,00 EUR", fontsize=11)
    page.insert_image(box, pixmap=drawn.get_pixmap(matrix=fitz.Matrix(3, 3), clip=box, alpha=True))
    doc.save(tmp_path / "a.pdf")
    assert _found(str(tmp_path / "a.pdf")) == []


@pytest.mark.parametrize(("shown", "expected"), [
    (("1 200,00 EUR", "3 500,00 EUR"), []),
    (("9 200,00 EUR", "8 500,00 EUR"), [("1 200,00", "9 200,00"), ("3 500,00", "8 500,00")]),
])
def test_each_picture_is_compared_with_its_whole_value(tmp_path, shown, expected):
    """Two rows whose pictures almost touch: reading the first one leaves the second value whole."""
    doc = fitz.open()
    page = doc.new_page()
    for row, (hidden, new) in enumerate(zip(("1 200,00 EUR", "3 500,00 EUR"), shown)):
        page.insert_text((300, 400 + 12 * row), hidden, fontsize=11)
        drawn = fitz.open().new_page()
        drawn.insert_text((300, 400), new, fontsize=11)
        box = fitz.Rect(298, 390, 376, 403)
        page.insert_image(box + (0, 12 * row, 0, 12 * row),
                          pixmap=drawn.get_pixmap(matrix=fitz.Matrix(3, 3), clip=box))
    doc.save(tmp_path / "a.pdf")
    assert _found(str(tmp_path / "a.pdf")) == expected


@pytest.mark.parametrize("rotate", [0, 90])
def test_a_blurry_picture_is_not_read(rotate):
    """Its pixels are counted along its own width, also when it is placed turned."""
    for sharp in (1, 3):
        page = fitz.open().new_page()
        box = fitz.Rect(100, 100, 180, 120) if not rotate else fitz.Rect(100, 100, 120, 180)
        page.insert_image(box, pixmap=fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 80 * sharp, 20 * sharp)),
                          rotate=rotate)
        placed = fitz.Rect(page.get_image_info()[0]["bbox"])
        assert picture_value._is_sharp(page, placed) == (sharp == 3)


def test_a_file_signed_by_its_issuer_is_not_accused():
    """The picture was there when the issuer signed."""
    flags = [Flag(severity="medium", code="STRUCT_SIGNATURE_ISSUER_VERIFIED", message=""),
             Flag(severity="critical", code=CODE, message="")]
    assert CODE in outweighed_codes(flags)


def test_a_long_document_is_not_read_whole(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(picture_value.pytesseract, "image_to_string", lambda *_, **__: calls.append(1) or "")
    _found(_invoice(tmp_path / "a.pdf", "1 200,00 EUR", "9 200,00 EUR", pages=MAX_READ + 3))
    assert len(calls) == MAX_READ


def test_when_tesseract_fails_what_was_found_is_kept(tmp_path, monkeypatch):
    readings = iter(["9 200,00"] * 3)
    monkeypatch.setattr(picture_value.pytesseract, "image_to_string", lambda *_, **__: next(readings))
    path = _invoice(tmp_path / "a.pdf", "1 200,00 EUR", "9 200,00 EUR", pages=3)
    codes = [flag.code for flag in analyze_overlay(extract_pdf_data(path)).flags]
    assert (codes.count(CODE), codes.count("OVERLAY_IMAGE_OVER_VALUE")) == (1, 2)


@pytest.mark.parametrize("hidden, shown, expected", [
    ("2 x 100,00 200,00", "2 x 100,00 900,00", ("200,00", "900,00")),     # a whole row
    ("04/03/2026", "4 mars 2026", None),
    ("12/03/2026", "12/03/202", None),                                    # its last digit was not read
    ("31/03/2026 05/04/2026", "05/04/2026 31/03/2026", None),              # the same two, in columns
    ("10,00 EUR 20,00 EUR", "20,00 EUR 90,00 EUR", ("10,00", "90,00")),
    ("04/03/2026", "64/03/2026", None),                                   # no such day
    ("03/04/2026", "March 4, 2026", None),                                # the month is written first
    (OLD_IBAN, OLD_IBAN.replace("189", "188"), None),                     # a digit was misread
    ("11,45 9,96 226,27", "11,45 226,27", None),
])
def test_replaced_value(hidden, shown, expected):
    assert replaced_value(hidden, shown) == expected
