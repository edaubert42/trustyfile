"""
A page written by two programs (src/modules/structure/page_writers.py, issue #216).

The issuer's software writes /Filter before /Length in the pieces of its pages, PyMuPDF
the other way round: typing a line with PyMuPDF is enough to leave both on the page.
"""

import re
import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.page_writers import check_page_writers
from src.summary import FLAG_THEME_MAP, SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

CODE = "STRUCT_PAGE_TWO_WRITERS"
IBAN = "FR76 3000 6000 0112 3456 7890 189"
LINES = ["ATELIER NOVALIS SAS", "Facture N° FA-2026-1042", "Date : 15/10/2026", "Client : Horizon Conseil SARL",
         "Total TTC : 1 200,00 EUR", "Paiement par virement a 30 jours", "SAS au capital de 10 000 EUR"]


def _issued(pages=1, size=(595, 842), rotate=0, lines=LINES) -> bytes:
    """An invoice, its pieces written with /Filter first."""
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page(width=size[0], height=size[1])
        for i, line in enumerate(lines):
            page.insert_text((60, 90 + 90 * i), line, fontsize=11)
        page.set_rotation(rotate)
    data = _joined(doc)
    swapped, count = re.subn(rb"(/Length \d+)(/Filter/FlateDecode)", rb"\2\1", data)
    assert count >= pages
    return swapped


def _joined(doc) -> bytes:
    """Each page in one compressed piece."""
    for page in doc:
        page.clean_contents()
    return doc.tobytes(deflate=True)


def _typed(tmp_path, *texts, issued=None, name="typed.pdf", number=0, **save):
    """The invoice with texts typed over it: (point, text, options)."""
    with fitz.open("pdf", issued or _issued()) as doc:
        for point, text, *options in texts:
            doc[number].insert_text(point, text, **{"fontsize": 11, **(options[0] if options else {})})
        path = tmp_path / name
        doc.save(path, deflate=True, **save)
    return str(path)


def _found(path):
    return [flag.details["text"] for flag in check_page_writers(path)]


def test_typed_line(tmp_path):
    path = _typed(tmp_path, ((60, 495), f"IBAN : {IBAN}"))
    [flag] = check_page_writers(path)
    assert (flag.code, flag.severity) == (CODE, "critical")
    assert flag.details["text"] == f"IBAN : {IBAN}"
    assert flag.details["page_number"] == 1
    [instance] = flag.details["instances"]
    assert instance["page"] == 0 and fitz.Rect(instance["bbox"]).contains(fitz.Point(100, 492))


@pytest.mark.parametrize("save", [{"garbage": 4}, {"garbage": 3, "use_objstms": 1}], ids=["rewritten", "object streams"])
def test_trace_survives_a_new_save(tmp_path, save):
    assert _found(_typed(tmp_path, ((60, 495), IBAN), **save)) == [IBAN]


def test_letters_typed_one_by_one(tmp_path):
    texts = [((205 + 7 * i, 450), letter) for i, letter in enumerate("2400")]
    assert _found(_typed(tmp_path, *reversed(texts))) == ["2400"]


def test_page_after_the_first(tmp_path):
    [flag] = check_page_writers(_typed(tmp_path, ((60, 495), IBAN), issued=_issued(pages=3), number=2))
    assert flag.details["page_number"] == 3 and flag.details["instances"][0]["page"] == 2


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_turned_page(tmp_path, rotate):
    path = _typed(tmp_path, ((60, 585), IBAN), issued=_issued(rotate=rotate))
    assert _found(path) == [IBAN]


@pytest.mark.parametrize("point, text", [
    ((165, 270), "14/12/2026"),                      # just after "Date : ...", on its line
    ((400, 450), "9 200,00"),                        # an amount, far from its label
    ((60, 480), "Horizon Participations"),           # under the lines of the page
    ((230, 480), IBAN),                              # an account, wherever it is
    ((60, 480), "Net payé : 9 200,00 EUR"),          # a stamp word, with an amount
    ((400, 450), "9.200,00"),                        # an amount with dots
], ids=["same line", "amount", "margin column", "account", "amount paid", "dotted amount"])
def test_text_among_the_page(tmp_path, point, text):
    assert _found(_typed(tmp_path, (point, text))) == [text]


@pytest.mark.parametrize("y, size", [(90, 14), (90, 8), (630, 9), (630, 13)])
def test_first_and_last_lines_in_another_size(tmp_path, y, size):
    assert _found(_typed(tmp_path, ((300, y), "9 200,00", {"fontsize": size}))) == ["9 200,00"]


def test_column_of_amounts(tmp_path):
    """Amounts of different lengths end at the same place."""
    right = 500
    ends = lambda text: right - fitz.get_text_length(text, fontsize=11)
    with fitz.open("pdf", _issued()) as doc:
        for y, text in ((500, "5,00"), (515, "1 200,00")):
            doc[0].insert_text((ends(text), y), text, fontsize=11)
        issued = re.sub(rb"(/Length \d+)(/Filter/FlateDecode)", rb"\2\1", _joined(doc))
    assert _found(_typed(tmp_path, ((ends("41 200,00"), 530), "41 200,00"), issued=issued)) == ["41 200,00"]


def test_stamp_does_not_excuse_its_neighbours(tmp_path):
    path = _typed(tmp_path, ((60, 495), IBAN), ((300, 510), "PAYE LE 12/12/2026"), ((60, 520), "Page 1"))
    assert _found(path) == [IBAN]


@pytest.mark.parametrize("texts", [
    [((520, 825), "Page 1/1")],
    [((60, 20), "Envelope ID: 7F3A-22B1-9C04")],
    [((60, 700), "Document 2026-000123 archive")],
    [((300, 495), "PAYE LE 12/12/2026"), ((300, 510), "Cheque 4417")],
    [((300, 495), "VISA COMPTABLE"), ((300, 510), "Imputation 606300")],
    [((330, 575), "Signé électroniquement par"), ((330, 590), "Jean MARTIN, le 12/12/2026 à 14:03")],
    [((60, 575), "Signé électroniquement par Jean MARTIN")],
    [((520, 630), "1/1")],
    [((300, 495), "Reçu le 12/12/2026")],
    [((60, 495), "Bon pour accord"), ((60, 510), "Jean Martin")],
    [((60, 495), "PAYE LE 12.12.2026")],
    [((60, 495), "Reçu le 12.12.26")],
    [((60, 575), "Signé par Jean MARTIN le 2026.12.12")],
    [((300, 495), "CONFIDENTIEL", {"rotate": 90})],
    [((300, 495), "*")],
    [((60, 495), IBAN, {"render_mode": 3})],
    [((60, 495), IBAN, {"overlay": False})],
], ids=["page number", "envelope", "under the text", "stamp", "accounting", "signature",
        "signature under the lines", "number level with the footer", "received", "agreed", "paid, dotted date",
        "received, dotted date", "signed, dotted date", "tilted", "one sign",
        "invisible", "drawn before the page"])
def test_silent_additions(tmp_path, texts):
    assert _found(_typed(tmp_path, *texts)) == []


def test_silent_one_writer(tmp_path):
    issued = tmp_path / "issued.pdf"
    issued.write_bytes(_issued(pages=2))
    assert _found(str(issued)) == []


def test_silent_merged_files(tmp_path):
    """Two files put together: each page has one writer."""
    with fitz.open("pdf", _issued()) as doc, fitz.open() as other:
        other.new_page().insert_text((60, 300), "Conditions generales")
        doc.insert_pdf(other)
        path = tmp_path / "merged.pdf"
        doc.save(path, deflate=True)
    assert _found(str(path)) == []


def test_silent_scan_with_a_text_layer(tmp_path):
    with fitz.open("pdf", _issued()) as doc:
        scan = doc[0].get_pixmap(dpi=50)
    with fitz.open() as doc:
        doc.new_page().insert_image(fitz.Rect(0, 0, 595, 842), pixmap=scan)
        data = re.sub(rb"(/Length \d+)(/Filter/FlateDecode)", rb"\2\1", _joined(doc))
    assert _found(_typed(tmp_path, *[((60, 90 + 90 * i), line) for i, line in enumerate(LINES)], issued=data)) == []


def test_silent_letterhead_after_the_text(tmp_path):
    header = [((330, 40 + 12 * i), line) for i, line in enumerate(["ATELIER NOVALIS", "12 rue Haute", "21000 Dijon"])]
    assert _found(_typed(tmp_path, *header, ((60, 800), f"RCS Dijon - {IBAN}"))) == []


def test_many_small_texts_do_not_block(tmp_path):
    drawn = b"".join(b"BT /helv 6 Tf %d %d Td (12) Tj ET " % (20 + n % 50 * 11, 60 + n // 50 * 7) for n in range(4_000))
    with fitz.open("pdf", _issued(pages=40)) as doc:
        for page in doc:
            page.insert_text((60, 20), "Page")
            xref = page.get_contents()[-1]
            doc.update_stream(xref, drawn)
        path = tmp_path / "many.pdf"
        doc.save(path, deflate=True)
    start = time.perf_counter()
    check_page_writers(str(path))
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 broken"])
def test_unreadable_file(tmp_path, data):
    path = tmp_path / "broken.pdf"
    path.write_bytes(data)
    assert check_page_writers(str(path)) == []


def test_password(tmp_path):
    path = _typed(tmp_path, ((60, 495), IBAN), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="x")
    assert check_page_writers(path) == []


def test_document_is_to_be_checked(tmp_path):
    analyzer = TrustyFileAnalyzer()
    issued = tmp_path / "issued.pdf"
    issued.write_bytes(_issued())
    before, after = analyzer.analyze(str(issued)), analyzer.analyze(_typed(tmp_path, ((60, 495), IBAN)))
    assert CODE in [flag.code for module in after.modules for flag in module.flags]
    assert after.trust_score < before.trust_score and after.band == "REVIEW"


def test_sentences(tmp_path):
    [flag] = check_page_writers(_typed(tmp_path, ((60, 495), IBAN)))
    assert FLAG_THEME_MAP[CODE] == "tampering"
    for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
        assert IBAN in templates[CODE](flag) and "page 1" in templates[CODE](flag)
