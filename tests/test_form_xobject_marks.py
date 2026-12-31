"""Edit marks inside form XObjects (content_stream.content_streams and its users).

A form XObject is a small drawing stored apart from the page and painted by
name ("/Fm0 Do"). Editors often wrap the text they add or rewrite in one, so
the marks must be found there too, at any nesting level.
"""

import time

import fitz
import pytest

from src.modules.shared import content_stream
from src.modules.shared.content_stream import content_streams, page_form_xrefs
from src.modules.structure.acrobat_edit import find_acrobat_text_edits
from src.modules.structure.editor_marks import find_editor_marks
from src.modules.structure.acrobat_edit import check_acrobat_text_edit
from src.modules.structure.editor_marks import check_editor_marks

_ACROBAT = (b"BT /helv 11 Tf 72 640 Td (Client : DUPONT SARL) Tj ET\n"
            b"/TouchUp_TextEdit MP\n"
            b"BT /helv 11 Tf 72 620 Td (Total TTC 1 200,00 EUR) Tj ET\n"
            b"BT /helv 11 Tf 72 600 Td (Merci) Tj ET")
_WONDERSHARE = (b"/WS <</B 0/P 0>> BDC BT /helv 11 Tf 72 600 Td "
                b"(Remise 30 %) Tj ET EMC")
_EMPTY_TJ = b"BT /helv 18 Tf [-11513] TJ ET"


class _Pdf:
    """A small PDF whose form XObjects are written by hand.

    PyMuPDF has no "create a form" call, so each form is a new object given a
    dictionary and a stream. `link` writes the /Resources of a page or form.
    """

    def __init__(self, pages: int = 1) -> None:
        self.doc = fitz.open()
        for _ in range(pages):
            page = self.doc.new_page()
            # Creates the content stream and registers the font as /helv.
            page.insert_text((72, 72), "Facture FA-2026-0042", fontname="helv")
        self.font = self.doc[0].get_fonts()[0][0]

    def form(self, stream: bytes, subtype: str = "Form") -> int:
        xref = self.doc.get_new_xref()
        self.doc.update_object(
            xref, f"<</Type/XObject/Subtype/{subtype}/BBox[0 0 595 842]"
                  f"/Resources<</Font<</helv {self.font} 0 R>>>>>>")
        self.doc.update_stream(xref, stream)
        return xref

    def link(self, owner: int, *forms: int) -> None:
        """List `forms` as /Fm0, /Fm1... in the resources of a page or form."""
        entries = "".join(f"/Fm{i} {xref} 0 R" for i, xref in enumerate(forms))
        self.doc.xref_set_key(
            owner, "Resources",
            f"<</Font<</helv {self.font} 0 R>>/XObject<<{entries}>>>>")

    def draw_on_page(self, *forms: int, page: int = 0) -> None:
        self.link(self.doc[page].xref, *forms)
        contents = self.doc[page].get_contents()[0]
        calls = b"".join(b"\nq /Fm%d Do Q" % i for i in range(len(forms)))
        self.doc.update_stream(contents, self.doc.xref_stream(contents) + calls)

    def save(self, tmp_path) -> str:
        path = str(tmp_path / "forms.pdf")
        self.doc.save(path)
        self.doc.close()
        return path


def _nested(tmp_path, stream: bytes, depth: int) -> str:
    """One page drawing a chain of `depth` forms; the last one holds `stream`."""
    pdf = _Pdf()
    inner = pdf.form(stream)
    for _ in range(depth - 1):
        outer = pdf.form(b"q /Fm0 Do Q")
        pdf.link(outer, inner)
        inner = outer
    pdf.draw_on_page(inner)
    return pdf.save(tmp_path)


# --- each mark, directly in a form and in nested ones ------------------------

@pytest.mark.parametrize("depth", [1, 2, 4])
def test_acrobat_marker_in_a_form_is_flagged_with_its_lines(tmp_path, depth):
    flag, = check_acrobat_text_edit(_nested(tmp_path, _ACROBAT, depth))

    assert (flag.code, flag.severity) == ("STRUCT_ACROBAT_TEXT_EDIT", "high")
    assert flag.details["marker_count"] == 1
    assert [i["text"] for i in flag.details["instances"]] == [
        "Client : DUPONT SARL", "Total TTC 1 200,00 EUR"]


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_editor_marker_in_a_form_is_flagged_with_its_line(tmp_path, depth):
    path = _nested(tmp_path, _WONDERSHARE, depth)
    flag, = check_editor_marks(path)

    assert flag.code == "STRUCT_EDITOR_MARKER"
    assert flag.details["editors"] == {"Wondershare PDFelement": 1}
    instance, = flag.details["instances"]
    assert (instance["page"], instance["text"]) == (0, "Remise 30 %")
    with fitz.open(path) as doc:        # the box is where the text is drawn
        assert fitz.Rect(instance["bbox"]).intersects(doc[0].search_for("Remise 30 %")[0])


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_empty_text_operator_in_a_form_is_flagged(tmp_path, depth):
    flag, = check_editor_marks(_nested(tmp_path, _EMPTY_TJ, depth))

    assert flag.code == "STRUCT_EMPTY_TEXT_OPERATOR"
    assert flag.details["count"] == 1


def test_form_without_mark_reports_nothing(tmp_path):
    path = _nested(tmp_path, b"BT /helv 11 Tf 72 600 Td (Logo SARL) Tj ET", 2)

    assert check_acrobat_text_edit(path) == []
    assert check_editor_marks(path) == []


def test_resources_inherited_from_the_page_tree(tmp_path):
    """A page without /Resources uses those of its parent."""
    pdf = _Pdf()
    pdf.draw_on_page(pdf.form(_ACROBAT))
    page_xref = pdf.doc[0].xref
    parent = int(pdf.doc.xref_get_key(page_xref, "Parent")[1].split()[0])
    _, value = pdf.doc.xref_get_key(page_xref, "Resources")
    pdf.doc.xref_set_key(parent, "Resources", value)
    pdf.doc.xref_set_key(page_xref, "Resources", "null")

    assert find_acrobat_text_edits(pdf.save(tmp_path)).marker_count == 1


def test_form_shared_by_two_pages_counts_once_and_is_located_on_both(tmp_path):
    pdf = _Pdf(pages=2)
    stamp = pdf.form(_WONDERSHARE + b"\n" + _EMPTY_TJ)
    pdf.draw_on_page(stamp, page=0)
    pdf.draw_on_page(stamp, page=1)
    marks = find_editor_marks(pdf.save(tmp_path))

    assert marks.editors == {"Wondershare PDFelement": 1}
    assert marks.empty_text_operators == 1
    assert [(line.page, line.text) for line in marks.lines] == [
        (0, "Remise 30 %"), (1, "Remise 30 %")]


def test_xobject_list_stored_as_its_own_object(tmp_path):
    """/Resources /XObject may be a reference instead of a dictionary."""
    pdf = _Pdf()
    pdf.draw_on_page(pdf.form(_ACROBAT))
    page_xref = pdf.doc[0].xref
    listing = pdf.doc.get_new_xref()
    pdf.doc.update_object(listing, pdf.doc.xref_get_key(page_xref, "Resources/XObject")[1])
    pdf.doc.xref_set_key(page_xref, "Resources/XObject", f"{listing} 0 R")

    assert find_acrobat_text_edits(pdf.save(tmp_path)).marker_count == 1


# --- guards against malformed or hostile files -------------------------------

def test_forms_that_draw_each_other_are_read_once(tmp_path):
    pdf = _Pdf()
    first = pdf.form(_ACROBAT + b"\nq /Fm0 Do Q")
    second = pdf.form(_WONDERSHARE + b"\nq /Fm0 Do Q")
    pdf.link(first, second)
    pdf.link(second, first)
    pdf.draw_on_page(first)
    path = pdf.save(tmp_path)

    with fitz.open(path) as doc:
        assert page_form_xrefs(doc, doc[0]) == [first, second]
    assert find_acrobat_text_edits(path).marker_count == 1
    assert find_editor_marks(path).editors == {"Wondershare PDFelement": 1}


def test_form_after_a_cyclic_one_is_still_read(tmp_path):
    pdf = _Pdf()
    selfish = pdf.form(b"q /Fm0 Do Q")
    marked = pdf.form(_ACROBAT)
    pdf.link(selfish, selfish, marked)      # lists itself first
    pdf.draw_on_page(selfish)

    assert find_acrobat_text_edits(pdf.save(tmp_path)).marker_count == 1


def test_long_list_shared_by_every_form_is_read_once(tmp_path, monkeypatch):
    """Each form pointing at the same list must not cost its length again."""
    pdf = _Pdf()
    forms = [pdf.form(b"q Q") for _ in range(50)] + [pdf.form(_ACROBAT)]
    pdf.draw_on_page(*forms)
    shared = pdf.doc.get_new_xref()
    pdf.doc.update_object(
        shared, pdf.doc.xref_get_key(pdf.doc[0].xref, "Resources")[1])
    for owner in [pdf.doc[0].xref, *forms]:
        pdf.doc.xref_set_key(owner, "Resources", f"{shared} 0 R")
    path = pdf.save(tmp_path)

    checked: list[int] = []
    real_check = fitz.Document.xref_is_xobject
    monkeypatch.setattr(fitz.Document, "xref_is_xobject",
                        lambda doc, xref: checked.append(xref) or real_check(doc, xref))

    assert find_acrobat_text_edits(path).marker_count == 1
    assert sorted(checked) == sorted(forms)     # one look per form, not 51


def test_long_digit_run_in_a_list_does_not_hang_the_scan(tmp_path):
    """The list is file-controlled: searching it must stay linear."""
    pdf = _Pdf()
    form = pdf.form(_ACROBAT)
    pdf.draw_on_page(form)
    listing = pdf.doc.get_new_xref()
    digits = "1" * 200_000      # quadratic search: minutes; linear: milliseconds
    pdf.doc.update_object(listing, f"<</J({digits})/Fm0 {form} 0 R>>")
    pdf.doc.xref_set_key(pdf.doc[0].xref, "Resources/XObject", f"{listing} 0 R")
    path = pdf.save(tmp_path)

    with fitz.open(path) as doc:
        assert digits in doc.xref_object(listing, compressed=True)
        start = time.perf_counter()
        assert page_form_xrefs(doc, doc[0]) == [form]
        assert time.perf_counter() - start < 5


def test_nesting_is_followed_down_to_the_limit_only(tmp_path):
    limit = content_stream.MAX_FORM_DEPTH
    assert find_acrobat_text_edits(_nested(tmp_path, _ACROBAT, limit)).marker_count == 1
    assert find_acrobat_text_edits(_nested(tmp_path, _ACROBAT, limit + 1)).marker_count == 0


def test_oversized_form_is_not_scanned(tmp_path, monkeypatch):
    path = _nested(tmp_path, _ACROBAT + b"0 g " * 500, 1)
    monkeypatch.setattr(content_stream, "MAX_STREAM_BYTES", 1000)

    assert find_acrobat_text_edits(path).marker_count == 0


def test_images_are_never_read_as_content(tmp_path):
    pdf = _Pdf()
    pdf.draw_on_page(pdf.form(_ACROBAT, subtype="Image"))
    path = pdf.save(tmp_path)

    with fitz.open(path) as doc:
        assert page_form_xrefs(doc, doc[0]) == []
        assert len(list(content_streams(doc, doc[0]))) == 1     # the page alone
    assert find_acrobat_text_edits(path).marker_count == 0


def test_reference_to_a_missing_object_does_not_hide_the_next_form(tmp_path):
    pdf = _Pdf()
    pdf.draw_on_page(99999, pdf.form(_ACROBAT))

    assert find_acrobat_text_edits(pdf.save(tmp_path)).marker_count == 1


@pytest.mark.parametrize("name", [b"/TouchUp#5fTextEdit", b"/#54ouchUp_Text#45dit"])
def test_marker_written_with_escaped_letters(tmp_path, name):
    path = _nested(tmp_path, _ACROBAT.replace(b"/TouchUp_TextEdit", name), 1)
    assert find_acrobat_text_edits(path).marker_count == 1


def test_editor_marker_written_with_escaped_letters(tmp_path):
    path = _nested(tmp_path, _WONDERSHARE.replace(b"/WS", b"/#57S"), 1)
    assert find_editor_marks(path).editors


def test_blanks_do_not_push_a_marker_out_of_reach(tmp_path, monkeypatch):
    path = _nested(tmp_path, b" " * 5000 + _ACROBAT, 1)
    monkeypatch.setattr(content_stream, "MAX_STREAM_BYTES", 1000)
    assert find_acrobat_text_edits(path).marker_count == 1


def test_blanks_and_escaped_names_are_read_in_linear_time():
    start = time.perf_counter()
    content_stream._readable((b" " * 999 + b"q") * (content_stream.MAX_STREAM_BYTES // 1000 + 100))
    content_stream.plain_names(b"/a#41 " * 100_000)
    assert time.perf_counter() - start < 5
