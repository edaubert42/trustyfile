"""OVERLAY_DUPLICATED_TEXT: a line pasted again on top of itself.

Real case: an online editor pasted an invoice's date/amount block a second time
10 pt right and 10 pt down. False positive (2026-11-12): a genuine EDF invoice
repeats "Electricité Période unique" on two consecutive table rows, 8.2 pt
apart in a 7 pt font; the line boxes touch. Same thing on a genuine statement, the
second label starting a few points further right (issue #461).
"""
import fitz
import pytest

from src.modules.overlay.stacked_text import _signal_shadow_duplicate_text


def _page(lines):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for (x, y), text, size in lines:
        page.insert_text((x, y), text, fontname="helv", fontsize=size)
    return fitz.open("pdf", doc.tobytes())[0]


def test_line_pasted_diagonally_over_itself_is_flagged():
    page = _page([((72, 218), "Total TTC ........ 120,00 EUR", 11),
                  ((82, 228), "Total TTC ........ 120,00 EUR", 11)])
    assert [f.code for f in _signal_shadow_duplicate_text(page, 0)] == ["OVERLAY_DUPLICATED_TEXT"]


def test_same_label_on_the_next_table_row_is_not_a_paste():
    page = _page([((21, 415), "Electricité Période unique", 7),
                  ((21, 423.2), "Electricité Période unique", 7)])
    assert _signal_shadow_duplicate_text(page, 0) == []


def test_label_on_the_next_row_may_start_further_right():
    page = _page([((72, 415), "Virement permanent", 9),
                  ((75, 425.3), "Virement permanent", 9)])
    assert _signal_shadow_duplicate_text(page, 0) == []


@pytest.mark.parametrize("text, dx, dy", [
    ("Virement permanent", 3, 8),           # the letters of the two copies touch
    ("Total TTC : 120,00 EUR", 3, 10.3),    # a value, one row lower
    ("Date : 14/03/2026", 3, 10.3),
    ("Monsieur Armand Vellerin", 10, 10),   # words, but too far to the right
])
def test_line_pasted_a_little_lower_is_still_flagged(text, dx, dy):
    page = _page([((72, 415), text, 9), ((72 + dx, 415 + dy), text, 9)])
    assert [f.code for f in _signal_shadow_duplicate_text(page, 0)] == ["OVERLAY_DUPLICATED_TEXT"]


def test_vertical_line_pasted_over_itself_is_still_flagged():
    # Lower on the page is further along a vertical text: the two copies overlap.
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for point in ((200, 400), (203, 412)):
        page.insert_text(point, "Monsieur Armand Vellerin", fontname="helv", fontsize=9, rotate=90)
    assert [f.code for f in _signal_shadow_duplicate_text(page, 0)] == ["OVERLAY_DUPLICATED_TEXT"]
