"""Layout module: a value written apart from the rest of its page, on small pages made here."""

from types import SimpleNamespace

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.layout import analyze_layout
from src.summary import get_flag_sentence

IBAN = "IBAN : FR76 3000 4000 0312 3456 7890 143"
ROWS = [f"Ligne de prestation {i}" for i in range(14)]


def _kinds(doc: fitz.Document, tmp_path) -> list[str]:
    path = tmp_path / "page.pdf"
    doc.save(path)
    result = analyze_layout(SimpleNamespace(file_path=str(path)))
    assert result.confidence == 1.0
    return [flag.details["kind"] for flag in result.flags]


def _page(rows=ROWS, last=()) -> fitz.Document:
    """A page written from top to bottom, then the texts of `last` as (height, text)."""
    doc = fitz.open()
    page = doc.new_page()
    for i, row in enumerate(rows):
        page.insert_text((50, 60 + 20 * i), row, fontsize=10)
    for height, text in last:
        page.insert_text((50, height), text, fontsize=10)
    return doc


@pytest.mark.parametrize("last, kinds", [
    ([(190, IBAN)], ["order"]),                 # the account of the middle, written last
    ([(190, "Page 1")], []),                    # a page number may come out of turn
    ([(400, IBAN)], []),                        # the last line of the page, written last
    ([(190, "12 Stk 7 % 275,00")], []),         # a whole table row is not a value alone
    ([(40, IBAN)], []),                         # a header
])
def test_value_written_apart(tmp_path, last, kinds):
    assert _kinds(_page(last=last), tmp_path) == kinds


def test_amount_retyped_after_its_label(tmp_path):
    for left, text, kinds in ((250, "4 800,00 EUR", ["order"]), (300, "Net à payer : 942,00", []),
                              (250, "4800,00 EUR", ["order"])):    # no thousands separator
        doc = _page()                           # the second one: a box placed by a style sheet
        doc[0].insert_text((left, 200), text, fontsize=10)
        assert _kinds(doc, tmp_path) == kinds


def test_total_placed_by_a_style_sheet(tmp_path):
    """A browser draws last what the style sheet places."""
    doc = _page()
    doc[0].insert_text((250, 200), "4 800,00 EUR", fontsize=10)
    doc.set_metadata({"producer": "Skia/PDF m156"})
    assert _kinds(doc, tmp_path) == []


def test_iban_drawn_in_several_pieces(tmp_path):
    groups = IBAN.removeprefix("IBAN : ").split()
    for pieces, kinds in (([" ".join(groups[:2]), groups[2], " ".join(groups[3:])], ["pieces"]), (groups, [])):
        doc, left = _page(), 50.0
        for piece in ["IBAN :", *pieces]:
            doc[0].insert_text((left, 400), piece, fontsize=10)
            left += fitz.get_text_length(piece + " ", fontsize=10)
        assert _kinds(doc, tmp_path) == kinds


@pytest.mark.parametrize("ink, opacity, kinds", [
    (None, 1, []),
    ((0, 0, 0), 1, ["setting"]),                # the same black, asked for in another way
    ((0.02, 0.02, 0.03), 1, ["ink", "setting"]),           # black, for the eye
    ((0, 0, 0), 0.95, ["ink", "setting"]),
    ((0.8, 0.1, 0.1), 1, []),                   # red: chosen, it shows
])
def test_value_in_almost_the_same_black(tmp_path, ink, opacity, kinds):
    doc = _page()
    doc[0].insert_text((50, 400), "Net à payer", fontsize=10)
    doc[0].insert_text((150, 400), "1 080,00", fontsize=10, color=ink, fill_opacity=opacity)
    assert _kinds(doc, tmp_path) == kinds


@pytest.mark.parametrize("setting, text, kinds", [
    (b".05 Tc", b"1 080,00", ["setting"]),
    (b"/AbsoluteColorimetric ri", b"14/12/2026", ["setting"]),
    (b"3 Tc", b"1 080,00", []),                 # spaced out on purpose
    (b".05 Tc", b"Merci", []),                  # not a value
    (b"", b"1 080,00", []),
])
def test_value_with_its_own_setting(tmp_path, setting, text, kinds):
    doc = _page(["Ligne"])
    lines = b"".join(b"1 0 0 1 50 %d Tm (Ligne %d) Tj\n" % (700 - 20 * i, i) for i in range(15))
    doc.update_stream(doc[0].get_contents()[0], b"BT /helv 10 Tf " + lines + setting + b" 1 0 0 1 50 300 Tm (" + text + b") Tj ET")
    assert _kinds(doc, tmp_path) == kinds


@pytest.mark.parametrize("text, kinds", [
    ("Net à payer : 1 080,00", ["ink", "setting"]),     # "payer" does not say it was added
    ("Net à payer : 4800,00", ["ink", "setting"]),
    ("Payé le 14/12/2026", []),                         # a stamp says so
])
def test_label_and_value_in_one_text(tmp_path, text, kinds):
    doc = _page()
    doc[0].insert_text((50, 400), text, fontsize=10, color=(0.02, 0.02, 0.03))
    doc[0].insert_text((250, 400), "EUR", fontsize=10)
    assert _kinds(doc, tmp_path) == kinds


def test_dark_grey_total_of_a_designer(tmp_path):
    """The total in #222 on a page in black, written in its turn."""
    doc = _page()
    doc[0].insert_text((50, 400), "Net à payer", fontsize=10)
    doc[0].insert_text((150, 400), "1 080,00", fontsize=10, color=(0.13, 0.13, 0.13))
    for i in range(3):
        doc[0].insert_text((50, 420 + 20 * i), "Merci de votre confiance", fontsize=10)
    assert _kinds(doc, tmp_path) == []


def test_badge_of_a_web_page_is_drawn_last(tmp_path):
    doc = _page(["Ligne"])
    lines = b"".join(b"1 0 0 1 50 %d Tm (Ligne %d) Tj\n" % (700 - 20 * i, i) for i in range(15))
    doc.update_stream(doc[0].get_contents()[0], b"BT /helv 10 Tf " + lines + b"q 1 0 0 1 50 300 Tm (1 080,00) Tj Q ET")
    assert _kinds(doc, tmp_path) == ["setting"]
    doc.set_metadata({"producer": "WeasyPrint 62.3"})
    assert _kinds(doc, tmp_path) == []


@pytest.mark.parametrize("block, kinds", [
    (b"q 1 0 0 1 50 300 Tm (1 080,00) Tj Q", ["setting"]),          # one amount like the others, in a block of its own
    (b"1 0 0 1 50 300 Tm <3120303830> Tj 0 -9999 Td", []),          # "1 080": not a whole amount
    (b"1 0 0 1 50 300 Tm <312030> Tj <38302C3030> Tj", []),
    (b"1 0 0 1 50 300 Tm <31203038302C3030> Tj", ["setting"]),      # the only text written as codes
    (b"q /helv 16 Tf 1 0 0 1 50 300 Tm (1 080,00) Tj Q", []),       # the total, large: a block for its style
    (b"q 1 0 0 1 50 300 Tm (Paiement par virement sous 30 jours, 1 080,00) Tj Q", []),
    (b"q 1 0 0 1 50 300 Tm (Signature le 14/12/2026) Tj Q", []),
    (b"q 1 0 0 1 50 400 Tm (1 080,00) Tj Q", []),                   # a paragraph in a cell, written in its turn
    (b"0 0 0 rg 1 0 0 1 50 300 Tm (Atelier Vasseur, SARL au capital de 8 000,00 EUR, RCS Lyon) Tj", []),    # a letterhead
    (b"/x Tc 1 0 0 1 50 400 Tm (1 080,00) Tj", []),                 # an operand that is no number
])
def test_value_written_in_its_own_way(tmp_path, block, kinds):
    doc = _page(["Ligne"])
    lines = b"".join(b"1 0 0 1 50 %d Tm (Ligne %d) Tj\n" % (700 - 20 * i, i) for i in range(15))
    doc.update_stream(doc[0].get_contents()[0], b"BT /helv 10 Tf " + lines + block + b" ET")
    assert _kinds(doc, tmp_path) == kinds


def test_finding_asks_for_a_check_and_never_accuses(tmp_path):
    """The whole analysis: REVIEW, with the IBAN quoted in both languages."""
    path = tmp_path / "invoice.pdf"
    _page(last=[(190, IBAN)]).save(path)
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(path))
    flags = [flag for module in result.modules for flag in module.flags if flag.code == "LAYOUT_VALUE_APART"]
    assert result.band == "REVIEW" and len(flags) == 1
    for lang in ("en", "fr"):
        assert IBAN.removeprefix("IBAN : ") in get_flag_sentence(flags[0], lang)


def test_file_that_cannot_be_read(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf")
    result = analyze_layout(SimpleNamespace(file_path=str(path)))
    assert (result.flags, result.confidence) == ([], 0.0)
