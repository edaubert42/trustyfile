"""A PDF turned into a document, then exported again by OnlyOffice."""
import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.provenance.converted_pdf import CODE, check_converted_pdf
from src.scoring.doubts import UNVERIFIED_ORIGIN_CODES
from src.scoring.modification import edited_unknown_codes

ONLYOFFICE = "ONLYOFFICE/10.0.0.169"
LINES = ["FACTURE 2026-041", "Client : Atelier Morel", "Prestation de conseil", "Total TTC : 1 200,00 EUR",
         "Date : 12/03/2026", "Paiement sous trente jours"]


def invoice(tmp_path, spaces, producer=ONLYOFFICE, uneven=0, sizes=(11,), side=""):
    """One line of text for each space between letters, in points.

    "uneven" moves one letter out of three by as many points, "side" is written upwards in the margin.
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), " ")                                     # brings the font "helv"
    drawn = f"BT /helv 11 Tf 0 1 -1 0 30 100 Tm ({side}) Tj ET\n"
    for i, space in enumerate(spaces):
        words = LINES[i % len(LINES)]
        pieces = "".join(f"({words[n:n + 3]}) {-uneven * 1000 / 11} " for n in range(0, len(words), 3))
        drawn += f"BT /helv {sizes[i % len(sizes)]} Tf {space} Tc 60 {700 - 20 * i} Td [{pieces}] TJ ET\n"
    doc.update_stream(page.get_contents()[0], drawn.encode())
    doc.set_metadata({"producer": producer, "creator": producer})
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return str(path)


def test_each_line_has_its_own_space(tmp_path):
    path = invoice(tmp_path, [.12, -.31, .4, 0, .22, -.08])
    flag, = check_converted_pdf(path, ONLYOFFICE)
    assert flag.code == CODE and flag.details["spaces"] == 5
    assert edited_unknown_codes([flag], "unknown") == [CODE] and CODE in UNVERIFIED_ORIGIN_CODES
    assert CODE in {f.code for module in TrustyFileAnalyzer().analyze(path).modules for f in module.flags}


def test_smallest_space_on_every_line(tmp_path):
    assert check_converted_pdf(invoice(tmp_path, [-.05] * 6), ONLYOFFICE)


def test_letters_that_the_font_brings_closer(tmp_path):
    flag, = check_converted_pdf(invoice(tmp_path, [.12, -.31, .4, 0, .22, -.08], uneven=-1), ONLYOFFICE)
    assert flag.details["spaces"] == 5


@pytest.mark.parametrize("spaces, producer", [
    ([0] * 6, ONLYOFFICE),
    ([2, 0, 0, 0, 0, 0], ONLYOFFICE),                   # a title with wide letters
    ([1, 1, 1, 1, 2, 2], ONLYOFFICE),                   # a letterhead that uses two of them
    ([.5, 1, 2] + [0] * 7, ONLYOFFICE),                 # three, on a few lines of the page
    ([-.05] + [0] * 5, ONLYOFFICE),
    ([.12, -.31, .4, 0, .22, -.08], "Microsoft® Word 2021"),
])
def test_document_written_in_a_word_processor(tmp_path, spaces, producer):
    assert check_converted_pdf(invoice(tmp_path, spaces, producer), producer) == []


def test_letters_placed_one_by_one(tmp_path):
    """The spreadsheet of OnlyOffice: uneven letters are not a space between letters."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), " ")
    kerns = [30, -25, 8, -12, 27, 3, -19, 14, -6, 22]
    doc.update_stream(page.get_contents()[0], "".join(
        f"BT /helv 11 Tf 60 {700 - 20 * i} Td [" + "".join(f"({c}) {kerns[(n * 3 + i) % 10] - 4 * i} " for n, c in enumerate(words))
        + "] TJ ET\n" for i, words in enumerate(LINES)).encode())
    doc.save(tmp_path / "sheet.pdf")
    assert check_converted_pdf(str(tmp_path / "sheet.pdf"), ONLYOFFICE) == []


def test_sheet_with_one_space_for_each_size(tmp_path):
    """The spreadsheet of OnlyOffice again: a title, the lines and the notes of an invoice."""
    assert check_converted_pdf(invoice(tmp_path, [-.29, -.12, .24] * 2, sizes=(14, 11, 9)), ONLYOFFICE) == []


def test_number_written_upwards_in_the_margin(tmp_path):
    """Its letters are one above the other: that is not a third space."""
    path = invoice(tmp_path, [1, 1, 1, 2, 2, 2], side="0123456789")
    assert check_converted_pdf(path, ONLYOFFICE) == []


def test_unreadable_file(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    assert check_converted_pdf(str(tmp_path / "broken.pdf"), ONLYOFFICE) == []
