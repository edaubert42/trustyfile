"""Which pictures of a page the error level analysis (ELA) reads."""

import cv2
import fitz
import numpy as np
import pytest

from src.modules import forensics

TEXT = ["Facture de prestation informatique", "Montant total à payer sous trente jours", "Merci de votre confiance, à bientôt"]
LOGO, HALF_PAGE, LOW = (40, 30, 140, 80), (40, 200, 555, 700), (40, 520, 555, 800)


def _picture() -> bytes:
    """A flat picture, saved several times, with a new zone pasted into it."""
    picture = np.full((400, 800, 3), 240, np.uint8)
    for _ in range(3):
        picture = cv2.imdecode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
    picture[100:160, 200:400] = np.random.default_rng(1).integers(0, 255, (60, 200, 3), np.uint8)
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def _findings(tmp_path, places, text=TEXT, hidden=False, rotation=0, listed_again=False) -> list[str]:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for place in places:
        page.insert_image(place, stream=_picture(), keep_proportion=False)
    page.insert_text((60, 730), text, render_mode=3 if hidden else 0)
    page.set_rotation(rotation)
    if listed_again:
        other = doc.new_page()
        other.insert_text((60, 730), text)
        doc.xref_set_key(other.xref, "Resources", doc.xref_get_key(doc[0].xref, "Resources")[1])
    path = tmp_path / "page.pdf"
    doc.save(path)
    return [flag.code for flag in forensics.analyze_forensics(str(path)).flags]


@pytest.mark.parametrize("case", [
    {"places": [LOGO]},
    {"places": [LOGO], "rotation": 90},
    {"places": [(40, -500, 555, 40)]},
    {"places": [LOGO], "listed_again": True},
], ids=["logo", "turned page", "mostly off the page", "listed by a page that does not draw it"])
def test_logo_of_a_page_of_text_is_left_alone(tmp_path, case):
    assert _findings(tmp_path, **case) == []


@pytest.mark.parametrize("case", [
    {"places": [HALF_PAGE]},
    {"places": [LOW], "rotation": 90},
    {"places": [LOW], "rotation": 270},
    {"places": [LOGO], "text": ["Annexe 1"]},
    {"places": [LOGO], "hidden": True},
    {"places": [(40, top, 555, top + 100) for top in (100, 200, 300, 400)]},
], ids=["fills the page", "turned page", "turned the other way", "no text", "text of an OCR", "scan cut into bands"])
def test_picture_that_may_hold_the_document_is_read(tmp_path, case):
    assert "FORENSICS_ELA_MINOR_EDIT" in _findings(tmp_path, **case)
