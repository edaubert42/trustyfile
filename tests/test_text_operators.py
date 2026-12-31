"""What each font of a page writes, in drawing order (text_operators.py)."""
import re
import time

import fitz
import pytest

from src.modules.shared import text_operators
from src.modules.shared.text_operators import MAX_DRAWN_BYTES, page_fonts, resource_names, string_bytes, text_operations


def _with_forms(forms: dict[int, tuple[str, bytes]], first: str) -> tuple:
    """A page that draws /N. forms: number -> (its own form list, its content)."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "x")
    xrefs = {number: doc.get_new_xref() for number in forms}
    for number, (listed, content) in forms.items():
        listed = re.sub(r"@(\d+)", lambda m: f"{xrefs[int(m[1])]} 0 R", listed)
        doc.update_object(xrefs[number], f"<</Type/XObject/Subtype/Form/BBox[0 0 9 9]/Resources<<{listed}>>>>")
        doc.update_stream(xrefs[number], content)
    resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
    doc.xref_set_key(resources, "XObject", f"<</N {xrefs[0]} 0 R>>")
    contents = page.get_contents()[0]
    doc.update_stream(contents, doc.xref_stream(contents) + first.encode())
    return doc, page


@pytest.mark.parametrize("draw", [" /N Do", " /#4e Do"])
def test_form_whose_name_is_unusual_is_read(draw):
    doc, page = _with_forms({0: ("", b"BT /helv 9 Tf (9 200,00) Tj ET")}, draw)
    assert [operation.text for operation in text_operations(doc, page)] == [b"x", b"9 200,00"]


@pytest.mark.parametrize("name", ["N", "Other"])
def test_nested_form_that_pymupdf_does_not_list_is_read(name):
    """get_xobjects stops at a form it already met. /N is also a name of the page."""
    amount = b"BT /helv 9 Tf (9 200,00) Tj ET"
    doc, page = _with_forms({0: ("/XObject<</Met @0/Mid @1>>", b"/Mid Do"),
                             1: (f"/XObject<</{name} @2>>", f"/{name} Do".encode()), 2: ("", amount)}, " /N Do")
    assert name not in [listed for _x, listed, owner, _b in page.get_xobjects() if owner]
    assert [operation.text for operation in text_operations(doc, page)] == [b"x", b"9 200,00"]


def test_font_of_a_nested_form_that_pymupdf_does_not_list_is_found():
    doc, page = _with_forms({0: ("/XObject<</Met @0/Mid @1>>", b"/Mid Do"), 1: ("/Font<</F1 @2>>", b""), 2: ("", b"")}, "")
    font = page.get_xobjects()[0][0] + 2
    doc.update_object(font, "<</Type/Font/Subtype/Type0/BaseFont/ABCDEF#2BArial>>")
    assert font not in [listed[0] for listed in page.get_fonts(full=True)]
    assert page_fonts(doc, page)[font] == ("ABCDEF+Arial", "Type0")


@pytest.mark.parametrize("broken", ["/Font 9999 0 R", "/Font 0 0 R", "/Font<</F1 9999 0 R>>", "/XObject 9999 0 R"])
def test_a_broken_list_does_not_hide_the_rest_of_the_page(broken):
    doc, page = _with_forms({0: (broken, b"BT /helv 9 Tf (9 200,00) Tj ET")}, " /N Do")
    assert [operation.text for operation in text_operations(doc, page)] == [b"x", b"9 200,00"]
    assert [name for name, _kind in page_fonts(doc, page).values()] == ["Helvetica"]


def test_names_that_are_not_utf8_text():
    amount = b"BT /F\xcb 9 Tf (9 200,00) Tj ET"
    doc, page = _with_forms({0: ("/Font<</F#CB @1/G @2>>", amount), 1: ("", b""), 2: ("", b"")}, " /N Do")
    font = page.get_xobjects()[0][0] + 1
    doc.update_object(font, "<</Type/Font/Subtype/TrueType/BaseFont/ABCDEF+#CB#CE#CC#E5>>")
    doc.update_object(font + 1, "<</Type/Font/Subtype/TrueType/BaseFont/ABCDEF+#BA#DA#CC#E5>>")
    fonts = page_fonts(doc, page)
    assert fonts[font][0] == r"ABCDEF+\xcb\xce\xcc\xe5" != fonts[font + 1][0]          # two fonts, not two copies
    assert (font, b"9 200,00") in text_operations(doc, page)


def test_a_font_list_shared_by_many_forms_is_walked_once(monkeypatch):
    class Shared(dict):
        walks = 0

        def values(self):
            Shared.walks += 1
            return super().values()

    names = Shared({b"F1": 1})
    monkeypatch.setattr(text_operators, "resource_names", lambda *_: names)
    doc, page = _with_forms({n: ("", b"") for n in range(5)}, "")
    monkeypatch.setattr(text_operators, "page_form_xrefs", lambda *_: range(1, 6))
    page_fonts(doc, page)
    assert Shared.walks == 1


def test_text_of_a_form_drawn_again_and_again_is_bounded():
    text = b"BT /helv 9 Tf (" + b"1" * 100_000 + b") Tj ET"
    doc, page = _with_forms({0: ("/XObject<</N @0>>", (text + b" /N Do ") * 3)}, " /N Do" * 50)
    assert sum(len(operation.text) for operation in text_operations(doc, page)) < MAX_DRAWN_BYTES + 200_000


def test_forms_that_multiply_are_bounded():
    """Ten forms, each drawing the next one ten times: 10^10 texts."""
    forms = {n: (f"/XObject<</N @{n + 1}>>", b"/N Do " * 10) for n in range(9)}
    doc, page = _with_forms({**forms, 9: ("", b"q Q")}, " /N Do")
    start = time.monotonic()
    assert len(text_operations(doc, page)) == 1
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("resources, shared", [
    ("<</Font<</F1 5 0 R/F#32 6 0 R>>>>", None),
    ("<</Font @>>", "<</F1 5 0 R/F#32 6 0 R>>"),        # the list is an object of its own
    ("@", "<</Font<</F1 5 0 R/F#32 6 0 R>>>>"),         # the resources are
])
def test_resource_names_wherever_the_list_is(resources, shared):
    doc = fitz.open()
    doc.new_page()
    form, other = doc.get_new_xref(), doc.get_new_xref()
    doc.update_object(other, shared or "<<>>")
    doc.update_object(form, f"<</Resources {resources.replace('@', f'{other} 0 R')}>>")
    assert resource_names(doc, form, "Font", {}) == {b"F1": 5, b"F2": 6}
    assert resource_names(doc, form, "XObject", {}) == {}


def test_string_bytes():
    assert string_bytes(rb"(a\)\051\\)") == b"a))\\"
    assert string_bytes(b"(a\\\nb)") == b"ab"
    assert string_bytes(b"<00 41 4>") == b"\x00\x41\x40"


def test_font_is_restored_by_the_q_operator():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "x", fontname="helv")
    page.insert_text((60, 90), "y", fontname="tiro")
    doc.update_stream(page.get_contents()[0],
                      b"BT /helv 9 Tf (a) Tj q /tiro 9 Tf (b) Tj Q (c) Tj 3 Tr (hidden) Tj ET")
    page.set_contents(page.get_contents()[0])
    names = {xref: name for xref, _e, _t, _b, name, *_ in page.get_fonts()}
    assert [(names[o.font], o.text) for o in text_operations(doc, page)] == [
        ("helv", b"a"), ("tiro", b"b"), ("helv", b"c")]


def test_an_operator_may_be_in_the_next_stream_of_the_page():
    doc, page = _with_forms({0: ("", b"BT /helv 9 Tf (in) Tj ET")}, " /N Do BT /helv 9 Tf 1 0 0 1 9 9 Tm [(9 200")
    contents = page.get_contents()[0]
    doc.update_stream(contents, doc.xref_stream(contents) + b",00)")
    last = doc.get_new_xref()
    doc.update_object(last, "<<>>")
    doc.update_stream(last, b"] TJ ET", new=1)
    doc.xref_set_key(page.xref, "Contents", f"[{contents} 0 R {last} 0 R]")
    assert [operation.text for operation in text_operations(doc, page)] == [b"x", b"in", b"9 200,00"]
