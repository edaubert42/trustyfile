"""OVERLAY_ANNOTATION_OVER_VALUE: a value typed over another one in a text box (issue #200).

Every name, number and date is invented.
"""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay.annotation_values import _same_value
from src.modules.overlay import analyze_overlay
from src.summary import get_flag_sentence

CODE = "OVERLAY_ANNOTATION_OVER_VALUE"
OLD_IBAN = "FR14 2004 1010 0505 0001 3M02 606"
NEW_IBAN = "GB29 NWBK 6016 1331 9268 19"
LINES = [
    "FACTURE N 2026-0412",
    "Atelier Exemple SAS",
    "Date : 14/10/2026",
    "Total HT : 1 000,00 EUR",
    "TVA 20 % : 200,00 EUR",
    "Total TTC : 1 200,00 EUR",
    f"IBAN : {OLD_IBAN}",
    "Signature le :",
]


def _invoice(tmp_path, over, typed, *, eraser=True, flags=fitz.PDF_ANNOT_IS_PRINT,
             rotation=0, shift=(0, 0), kind="FreeText"):
    """An invoice on which a reader typed `typed` where `over` is printed.

    Like Firefox: a white pen stroke (Ink), then a text box (FreeText), saved
    in a second revision.
    """
    path = tmp_path / "invoice.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(LINES):
        page.insert_text((60, 80 + 24 * i), line, fontsize=11)
    page.set_rotation(rotation)
    doc.save(path)
    doc.close()

    doc = fitz.open(path)
    page = doc[0]
    page.set_rotation(0)       # annotations are placed on the upright page
    spot = page.search_for(over)[0] + (*shift, *shift)
    if eraser:
        y = (spot.y0 + spot.y1) / 2
        ink = page.add_ink_annot([[(spot.x0, y), (spot.x1, y)]])
        ink.set_colors(stroke=(1, 1, 1))
        ink.set_border(width=spot.height)
        ink.update()
    if kind == "Highlight":
        annot = page.add_highlight_annot(spot)
        annot.set_info(content=typed)
        annot.update()
    else:
        box = fitz.Rect(spot.x0, spot.y0, spot.x0 + 260, spot.y1 + 2)
        annot = page.add_freetext_annot(box, typed, fontsize=11)
    annot.set_flags(flags)
    page.set_rotation(rotation)
    doc.saveIncr()
    doc.close()
    return str(path)


def _flags(path):
    return [f for f in analyze_overlay(extract_pdf_data(path)).flags if f.code == CODE]


@pytest.mark.parametrize("retyped", [
    "14.10.2026", "14 / 10 / 2026", "14-10-26", "2026-10-14", "10/14/2026",
    "14 October 2026", "14th of October 2026", "October 14, 2026", "Oct 14, 2026",
    "14 oct. 2026",
])
def test_the_same_date_written_differently_is_the_same(retyped):
    assert _same_value("<date>", "14/10/2026", retyped)
    assert _same_value("<date>", retyped, "14/10/2026")


@pytest.mark.parametrize("old, new", [
    ("Oct 14, 2026", "Oct 14, 2025"),
    ("October 14, 2026", "14/10/2025"),
    ("14.10.2026", "14.11.2026"),
    ("2026-10-14", "2026-10-15"),
    ("05/10/2026", "10/05/2026"),
    ("14 juin 2026", "14 juillet 2026"),
])
def test_another_date_is_not_the_same(old, new):
    assert not _same_value("<date>", old, new)


def test_a_minus_sign_is_read_however_it_is_typed():
    assert _same_value("<amount>", "−1 200,00", "-1200.00")
    assert not _same_value("<amount>", "−1 200,00", "1200.00")


@pytest.mark.parametrize("old, new", [
    (OLD_IBAN, NEW_IBAN),
    ("14/10/2026", "28/11/2026"),
    ("1 200,00", "7 200,00"),
], ids=["iban", "date", "amount"])
def test_both_values_are_named(tmp_path, old, new):
    [flag] = _flags(_invoice(tmp_path, old, new))
    assert (flag.details["old_value"], flag.details["new_value"]) == (old, new)
    assert flag.details["page"] == 0
    for lang in ("en", "fr"):
        sentence = get_flag_sentence(flag, lang)
        assert old in sentence and new in sentence


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_a_rotated_page_changes_nothing(tmp_path, rotation):
    [flag] = _flags(_invoice(tmp_path, OLD_IBAN, NEW_IBAN, rotation=rotation))
    assert (flag.details["old_value"], flag.details["new_value"]) == (OLD_IBAN, NEW_IBAN)


def test_a_box_seen_only_on_paper_is_named(tmp_path):
    flags = fitz.PDF_ANNOT_IS_PRINT | fitz.PDF_ANNOT_IS_NO_VIEW
    [flag] = _flags(_invoice(tmp_path, OLD_IBAN, NEW_IBAN, eraser=False, flags=flags))
    assert flag.details["new_value"] == NEW_IBAN


def test_the_verdict_is_a_changed_content(tmp_path):
    result = TrustyFileAnalyzer().analyze(_invoice(tmp_path, OLD_IBAN, NEW_IBAN))
    assert (result.band, result.modification_level) == ("SUSPICIOUS", "content_changed")


@pytest.mark.parametrize("over, typed, options", [
    ("Atelier Exemple", "Payee le 28/11/2026", {}),
    ("Signature le :", "28/11/2026", {"shift": (80, 0)}),
    (OLD_IBAN, OLD_IBAN.replace(" ", ""), {}),
    ("1 200,00", "1200,00 EUR", {}),
    ("14/10/2026", "14 octobre 2026", {}),
    ("14/10/2026", "7 200,00 EUR", {}),
    ("1 200,00", "7 200,00", {"shift": (0, 15)}),
    ("1 200,00", "7 200,00", {"flags": fitz.PDF_ANNOT_IS_HIDDEN}),
    ("1 200,00", "7 200,00", {"flags": fitz.PDF_ANNOT_IS_NO_VIEW}),
    ("1 200,00", "7 200,00 ?", {"eraser": False, "kind": "Highlight"}),
], ids=["note", "date in an empty field", "same iban", "same amount", "same date",
        "another kind of value", "next line", "hidden", "never shown", "comment on a highlight"])
def test_an_honest_box_gives_nothing(tmp_path, over, typed, options):
    assert _flags(_invoice(tmp_path, over, typed, **options)) == []
