"""A "COPIE" watermark or a blacked-out zone made in Acrobat explains the later save, nothing else does."""
from datetime import datetime, timedelta, timezone

import fitz
import pytest

from src.models import Flag, ModuleResult
from src.modules.structure.acrobat_marks import CODE, explain_last_save, find_harmless_marks
from src.scoring import create_analysis_result

SAVED = datetime(2026, 12, 26, 12, 0, 1, tzinfo=timezone.utc)
LATE = Flag("high", "META_DOCUMENT_MODIFIED", "modified 9 days after creation")
ACROBAT = Flag("high", "STRUCT_XMP_EDITOR_MISMATCH", "modified with Acrobat", {"detected_editor": "Adobe Acrobat"})

BLACK_BOX = b"0 g\n1 0 0 1 0 0 cm\n98 699 m\n240 699 l\n240 712 l\n98 712 l\n98 699 l\nf\n"


def _text(words: str) -> bytes:
    return b"BT\n0.5 g\n/F0 1 Tf\n96 0 0 96 0 -96 Tm\n(" + words.encode("cp1252") + b")Tj\nET\n"


def _add_form(doc, stream: bytes, keys: str, resources: str = "") -> int:
    font = doc.get_new_xref()
    doc.update_object(font, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>")
    form = doc.get_new_xref()
    doc.update_object(form, f"<</Type/XObject/Subtype/Form{keys}/Resources<</Font<</F0 {font} 0 R>>{resources}>>>>")
    doc.update_stream(form, stream)
    return form


def _watermark(doc, stream: bytes, laid: datetime = SAVED, resources: str = "") -> int:
    when = laid.strftime("D:%Y%m%d%H%M%SZ")
    return _add_form(doc, stream, "/BBox[0 -132 1500 6]/PieceInfo<</ADBE_CompoundType"
                     f"<</LastModified({when})/Private/Watermark>>>>", resources)


def _redaction(doc, stream: bytes) -> int:
    return _add_form(doc, stream, "/BBox[97.5 698.5 240.5 712.5]/Matrix[1 0 0 1 -97.5 -698.5]")


@pytest.fixture
def pdf(tmp_path):
    """Save an invoice whose pages each draw the forms returned by one of `makers`."""
    def build(*makers) -> str:
        doc = fitz.open()
        for make in makers:
            page = doc.new_page()
            page.insert_text((50, 80), "FACTURE F2026-1207 Total TTC 480,00 EUR")
            names = " ".join(f"/Fm{i} {form} 0 R" for i, form in enumerate(make(doc)))
            resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
            doc.xref_set_key(resources, "XObject", f"<<{names}>>")
        path = str(tmp_path / "marked.pdf")
        doc.save(path)
        doc.close()
        return path
    return build


@pytest.mark.parametrize("make, mark", [
    (lambda d: [_watermark(d, _text("COPIE"))], ("copy_mark", "COPIE")),
    (lambda d: [_watermark(d, _text("Duplicata"), SAVED - timedelta(minutes=10))], ("copy_mark", "Duplicata")),
    # the watermark form only draws another form, which holds the text
    (lambda d: [_watermark(d, b"q /Inner Do Q", resources="/XObject<</Inner "
                           f"{_add_form(d, _text('CONFIDENTIEL'), '/BBox[0 -132 1500 6]')} 0 R>>")],
     ("copy_mark", "CONFIDENTIEL")),
    (lambda d: [_redaction(d, BLACK_BOX)], ("blackout", "")),
])
def test_harmless_mark_is_found_with_its_first_page(pdf, make, mark):
    assert find_harmless_marks(pdf(lambda d: [], make, make), SAVED) == {mark: 1}


@pytest.mark.parametrize("make", [
    lambda d: [],
    lambda d: [_watermark(d, _text("PAYÉ LE 12/12/2026"))],
    lambda d: [_watermark(d, _text("COPIE 4 800,00"))],
    lambda d: [_watermark(d, b"1 g 0 0 200 20 re f\n" + _text("COPIE"))],               # a white box under the word
    lambda d: [_watermark(d, _text("COPIE"), SAVED - timedelta(days=2))],               # saved again since
    lambda d: [_redaction(d, b"1 g\n98 699 142 13 re\nf\n")],                           # white: it hides that it hides
    lambda d: [_redaction(d, BLACK_BOX + b"1 g BT /F0 11 Tf 100 702 Td (1 884,20)Tj ET")],  # with a replacement text
    lambda d: [_redaction(d, b"0.3 g\n98 699 142 13 re\nf\n")],                         # grey: not the tool's black
    lambda d: [_redaction(d, b"0 g 98 699 m 169 730 l 240 699 l h f")],                 # slanted sides: a logo
    lambda d: [_redaction(d, b"0 g 98 699 m 120 730 200 730 240 699 c h f")],           # curves: a logo
    lambda d: [_redaction(d, BLACK_BOX), _watermark(d, _text("FR76 3000 4028 3700"))],  # one harmless, one not
])
def test_any_other_mark_explains_nothing(pdf, make):
    flags = [LATE, ACROBAT]
    assert explain_last_save(flags, pdf(make), SAVED) == flags


def test_later_save_is_graded_low_and_the_mark_named(pdf):
    other = Flag("high", "STRUCT_ACROBAT_TEXT_EDIT", "text edited in Acrobat")
    foxit = Flag("high", "STRUCT_XMP_EDITOR_MISMATCH", "", {"detected_editor": "Foxit PDF Editor"})
    path = pdf(lambda d: [_watermark(d, _text("COPIE"))])
    out = explain_last_save([LATE, ACROBAT, other, foxit], path, SAVED)
    assert [(f.code, f.severity) for f in out] == [
        ("META_DOCUMENT_MODIFIED", "low"), ("STRUCT_XMP_EDITOR_MISMATCH", "low"),
        ("STRUCT_ACROBAT_TEXT_EDIT", "high"), ("STRUCT_XMP_EDITOR_MISMATCH", "high"), (CODE, "medium")]
    assert LATE.severity == "high"      # the flags received are not modified


def test_black_box_without_acrobat_explains_nothing(pdf):
    """The form has no name nor date: an issuer's black logo, saved later by any editor."""
    path = pdf(lambda d: [_redaction(d, BLACK_BOX)])
    foxit = Flag("high", "STRUCT_XMP_EDITOR_MISMATCH", "", {"detected_editor": "Foxit PDF Editor"})
    for flags in ([LATE], [LATE, foxit]):
        assert explain_last_save(flags, path, SAVED) == flags


def test_an_issuer_s_own_watermark_is_not_reported(pdf):
    """Nothing says the file was saved later: there is nothing to explain."""
    assert explain_last_save([], pdf(lambda d: [_watermark(d, _text("COPIE"))]), SAVED) == []


def test_unreadable_file_or_missing_date_explains_nothing(pdf, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 nothing")
    assert find_harmless_marks(str(broken), SAVED) == {}
    assert find_harmless_marks(pdf(lambda d: [_watermark(d, _text("COPIE"))]), None) == {}


@pytest.mark.parametrize("document_type", ["invoice", "bank_statement", "unknown"])
def test_marked_document_is_to_check(pdf, document_type):
    """Neither SUSPICIOUS (the save is explained) nor GENUINE (it is not the issuer's file any more)."""
    path = pdf(lambda d: [_redaction(d, BLACK_BOX)])

    def band(flags):
        return create_analysis_result("h", [ModuleResult("structure", flags, 50, 0.95)], 1, document_type).band
    assert band(explain_last_save([LATE, ACROBAT], path, SAVED)) == "REVIEW"
    other = Flag("medium", "FONTS_MIDLINE_CHANGE", "")      # beside another finding, a save not explained accuses
    assert band([*explain_last_save([LATE, ACROBAT], path, SAVED), other]) == "REVIEW"
    assert band([LATE, ACROBAT, other]) == ("REVIEW" if document_type == "unknown" else "SUSPICIOUS")
