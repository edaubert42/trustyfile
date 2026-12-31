"""Form fields that contradict the page (src/modules/structure/form_fields.py, issue #145)."""

import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.shared.content_stream import MAX_PAGES
from src.modules.structure.form_fields import check_form_fields, numbers, same_value
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR, get_flag_sentence

SUM = 'AFSimple_Calculate("SUM", new Array ("salary", "benefits"));'


def _widget(page, kind, name, rect, value, **options):
    widget = fitz.Widget()
    widget.field_type, widget.field_name, widget.rect = kind, name, fitz.Rect(rect)
    widget.field_value = value
    for key, option in options.items():
        setattr(widget, key, option)
    page.add_widget(widget)


def _form(tmp_path, change=None, salary="16000", total="18400", **total_options):
    """A resources form: three amounts, the last one computed, and two boxes.

    change(doc, xrefs) edits the finished form; xrefs maps a field name to its
    object number.
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), "Declaration of resources, to fill in on screen and send back signed")
    text, box = fitz.PDF_WIDGET_TYPE_TEXT, fitz.PDF_WIDGET_TYPE_CHECKBOX
    _widget(page, text, "salary", (260, 100, 460, 118), salary)
    _widget(page, text, "benefits", (260, 130, 460, 148), "2400")
    _widget(page, text, "total", (260, 160, 460, 178), total, **{"script_calc": SUM, **total_options})
    _widget(page, box, "yes", (60, 200, 72, 212), False)
    _widget(page, box, "no", (140, 200, 152, 212), True)
    path = tmp_path / "form.pdf"
    doc.set_metadata({"producer": "Acme Forms 3"})      # with no name, the origin is to check
    doc.save(path)
    doc.close()
    if change:
        with fitz.open(path) as doc:
            change(doc, {w.field_name: w.xref for w in doc[0].widgets()})
            doc.saveIncr()
    return str(path)


def _set(name, key, value):
    return lambda doc, xrefs: doc.xref_set_key(xrefs[name], key, value)


def _codes(path):
    return [f.code for f in check_form_fields(path)]


def test_consistent_form_is_silent(tmp_path):
    assert _codes(_form(tmp_path)) == []


def test_value_shown_is_not_the_value_stored(tmp_path):
    path = _form(tmp_path, _set("benefits", "V", "(9900)"), total="25900")
    flag, = check_form_fields(path)
    assert (flag.code, flag.severity) == ("STRUCT_FORM_VALUE_MISMATCH", "critical")
    instance, = flag.details["instances"]
    assert (instance["name"], instance["shown"], instance["stored"]) == ("benefits", "2400", "9900")
    assert instance["page"] == 0 and instance["bbox"] == pytest.approx((260, 130, 460, 148))


def test_box_ticked_on_the_page_only(tmp_path):
    flag, = check_form_fields(_form(tmp_path, _set("no", "V", "/Off")))
    assert flag.code == "STRUCT_FORM_BOX_MISMATCH"
    assert [i["name"] for i in flag.details["instances"]] == ["no"]


def test_box_stored_as_ticked_but_drawn_empty_is_left_alone(tmp_path):
    """A script that fills /V and forgets /AS: a common bug, no answer is shown."""
    assert _codes(_form(tmp_path, _set("yes", "V", "/Yes"))) == []


def test_boxes_sharing_a_name_are_left_alone(tmp_path):
    """macOS Preview keeps the previous choice of a group drawn (pdf.js issue15096)."""
    def change(doc, xrefs):
        doc.xref_set_key(xrefs["no"], "V", "/Off")
        doc.xref_set_key(xrefs["yes"], "T", "(no)")
    assert _codes(_form(tmp_path, change)) == []


def test_total_is_not_the_sum(tmp_path):
    flag, = check_form_fields(_form(tmp_path, salary="6000"))
    assert flag.code == "STRUCT_FORM_TOTAL_MISMATCH"
    instance, = flag.details["instances"]
    assert (instance["shown"], instance["stored"]) == ("18400", "8400")


@pytest.mark.parametrize("salary, total", [
    ("", ""),                       # nothing computed yet
    ("", "2400"),                   # an empty field counts as zero
    ("16000.004", "18400"),         # rounding
    ("16,000", "99999"),            # 16000 or 16.000: unclear, not checked
    ("see annex", "99999"),         # not a number
])
def test_total_that_is_right_or_unclear_is_silent(tmp_path, salary, total):
    assert _codes(_form(tmp_path, salary=salary, total=total)) == []


def test_total_with_a_missing_field_is_not_checked(tmp_path):
    assert _codes(_form(tmp_path, _set("salary", "T", "(other)"), total="99999")) == []


def test_total_with_an_ambiguous_field_is_not_checked(tmp_path):
    """Two fields named "benefits" with two values (pdf.js issue15092)."""
    def change(doc, xrefs):
        doc.xref_set_key(xrefs["yes"], "T", "(benefits)")
        doc.xref_set_key(xrefs["yes"], "FT", "/Tx")
        doc.xref_set_key(xrefs["yes"], "V", "(7)")
    assert _codes(_form(tmp_path, change)) == []


@pytest.mark.parametrize("script", [
    SUM + " event.value = event.value * 1.2;",
    "var rate = 2; " + SUM,
])
def test_total_with_a_script_doing_more_is_not_checked(tmp_path, script):
    assert _codes(_form(tmp_path, total="99999", script_calc=script)) == []


@pytest.mark.parametrize("listed", [
    'new Array ("salary (net)", "benefits [2]")',
    '["salary (net)", "benefits [2]"]',
    '"salary (net), benefits [2]"',
])
def test_total_reads_names_with_brackets(tmp_path, listed):
    script = f'AFSimple_Calculate("SUM", {listed});'

    def rename(doc, xrefs):
        doc.xref_set_key(xrefs["salary"], "T", fitz.get_pdf_str("salary (net)"))
        doc.xref_set_key(xrefs["benefits"], "T", fitz.get_pdf_str("benefits [2]"))
    assert _codes(_form(tmp_path, rename, script_calc=script)) == []
    assert _codes(_form(tmp_path, rename, total="99999", script_calc=script)) == [
        "STRUCT_FORM_TOTAL_MISMATCH"]


def _group(tmp_path, total, hidden=False, extra_pages=0):
    """A total of the group "line": "line.0" on page 1, "line.1" on the last page."""
    doc = fitz.open()
    for _ in range(1 + extra_pages):
        doc.new_page()
    text = fitz.PDF_WIDGET_TYPE_TEXT
    _widget(doc[0], text, "line.0", (260, 100, 460, 118), "100")
    _widget(doc[-1], text, "line.1", (260, 130, 460, 148), "20")
    _widget(doc[0], text, "total", (260, 160, 460, 178), total,
            script_calc='AFSimple_Calculate("SUM", new Array ("line"));')
    if hidden:
        page = doc[-1]
        member, = [w.xref for w in page.widgets() if w.field_name == "line.1"]
        doc.xref_set_key(member, "F", "2")
    path = tmp_path / "group.pdf"
    doc.save(path)
    doc.close()
    return str(path)


def test_hidden_member_of_a_group_counts_in_the_total(tmp_path):
    assert _codes(_group(tmp_path, "120", hidden=True)) == []
    assert _codes(_group(tmp_path, "999", hidden=True)) == ["STRUCT_FORM_TOTAL_MISMATCH"]


def test_group_is_not_summed_when_pages_are_not_read(tmp_path):
    assert _codes(_group(tmp_path, "120")) == []
    assert _codes(_group(tmp_path, "120", extra_pages=MAX_PAGES)) == []


def test_value_longer_than_the_field_accepts(tmp_path):
    flag, = check_form_fields(_form(tmp_path, _set("benefits", "MaxLen", "3")))
    assert flag.code == "STRUCT_FORM_VALUE_TOO_LONG"
    instance, = flag.details["instances"]
    assert (instance["shown"], instance["stored"]) == ("2400", "3")
    assert _codes(_form(tmp_path, _set("benefits", "MaxLen", "4"))) == []


def test_text_printed_under_a_field_is_not_its_value(tmp_path):
    """Read together, the printed "1" and the field's "600" would make 1600."""
    def change(doc, xrefs):
        doc[0].insert_text((330, 113), "1")
    assert _codes(_form(tmp_path, change, salary="600", total="3000")) == []


def test_long_text_is_not_compared(tmp_path):
    """The box of a long paragraph can show any part of it."""
    paragraph = "(" + "one more reason to grant this request " * 8 + ")"
    assert _codes(_form(tmp_path, _set("benefits", "V", paragraph))) == []


def test_need_appearances_and_hidden_fields_are_skipped(tmp_path):
    def redraw(doc, xrefs):
        doc.xref_set_key(xrefs["benefits"], "V", "(9900)")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm/NeedAppearances", "true")
    assert _codes(_form(tmp_path, redraw, total="25900")) == []

    def hide(doc, xrefs):
        doc.xref_set_key(xrefs["no"], "V", "/Off")
        doc.xref_set_key(xrefs["no"], "F", "2")
    assert _codes(_form(tmp_path, hide)) == []


def test_overlapping_fields_are_skipped(tmp_path):
    def change(doc, xrefs):
        doc.xref_set_key(xrefs["benefits"], "V", "(9900)")
        doc.xref_set_key(xrefs["salary"], "Rect", doc.xref_get_key(xrefs["benefits"], "Rect")[1])
    assert _codes(_form(tmp_path, change, total="25900")) == []


@pytest.mark.parametrize("stored, shown, formatted, same", [
    ("6000", "16000", False, False),                 # one contains the other: still two amounts
    ("6000", "16 000,00 €", True, False),            # a format does not excuse another amount
    ("-1234.5", "1 234,50 €", True, True),           # negative shown in red, no minus sign
    ("-1234.5", "1 234,50 €", False, False),
    ("1234.5", "-1 234,50 €", True, False),
    ("-600", "1 600", True, False),
    ("Romain Girard", "Thomas Girard", False, False),
    ("1234.5", "1 234,50 €", True, True),
    ("1234.567", "1,235", True, True),               # rounded display
    ("0.2", "20 %", True, True),
    ("2026-10-05", "5 oct. 2026", True, True),       # reformatted date
    ("05/10/2026", "2026-10-05", False, True),       # same digits, other order
    ("12 rue des Lilas, 75011 Paris", "12 rue des Lilas, 750", False, True),    # cut by the box
    ("Hélène Lefèvre", "H l ne Lef vre", False, True),   # accents the font does not name
    ("Андрій", "킐킽킴톀톖킹", False, True),
    ("16000", "", False, True),
])
def test_same_value(stored, shown, formatted, same):
    assert same_value(stored, shown, formatted) is same


@pytest.mark.parametrize("text, count", [("-1 234,50", 1), ("1.234.567", 1), ("1.234", 2), ("12/10", 0), ("FA-2026", 0)])
def test_numbers(text, count):
    assert len(numbers(text)) == count


def test_not_a_form_or_not_a_pdf(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((60, 60), "plain page")
    doc.save(tmp_path / "plain.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    assert _codes(str(tmp_path / "plain.pdf")) == _codes(str(tmp_path / "broken.pdf")) == []


def test_verdict_and_sentences(tmp_path):
    """The contradiction leaves GENUINE and both languages quote the two values."""
    analyzer = TrustyFileAnalyzer(enable_external=False)
    assert analyzer.analyze(_form(tmp_path)).band == "GENUINE"
    path = _form(tmp_path, lambda doc, xrefs: [
        _set("salary", "V", "(6000)")(doc, xrefs), _set("no", "V", "/Off")(doc, xrefs),
        _set("benefits", "MaxLen", "3")(doc, xrefs)])
    assert analyzer.analyze(path).band != "GENUINE"
    flags = check_form_fields(path)
    assert len(flags) == 4
    for flag in flags:
        for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
            assert flag.details["instances"][0]["name"] in templates[flag.code](flag)
    assert "« 16000 », mais le fichier enregistre « 6000 »" in SENTENCE_TEMPLATES_FR[flags[0].code](flags[0])


# --- A choice or a value drawn by something else than the field --------------

@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("mark, reported", [
    ("cross", True), ("letter", True),
    ("frame", False),               # the page draws the outline of the box
    ("word", False),                # a label printed next to it
    ("hatch", False), ("white", False), ("covered", False), ("ocr", False),
])
def test_tick_painted_on_the_page_over_an_empty_box(tmp_path, mark, reported, rotation):
    def paint(doc, xrefs):
        page, box = doc[0], fitz.Rect(60, 200, 72, 212)
        if mark == "cross":
            page.draw_line(box.tl + (1, 1), box.br - (1, 1))
            page.draw_line(box.tr + (-1, 1), box.bl + (1, -1))
        elif mark == "letter":
            page.insert_text((62.5, 210), "X", fontsize=10)
        elif mark == "hatch":
            page.draw_line((61, 206), (66, 201))
            page.draw_line((66, 211), (71, 206))
        elif mark in ("white", "covered", "ocr"):
            page.insert_text((62.5, 210), "X", fontsize=10, color=(1, 1, 1) if mark == "white" else (0, 0, 0),
                             render_mode=3 if mark == "ocr" else 0)
            if mark == "covered":
                page.draw_rect(box, color=None, fill=(1, 1, 1))
        elif mark == "frame":
            page.draw_rect(box)
        else:
            page.insert_text((75, 210), "x Yes", fontsize=10)
        page.set_rotation(rotation)
    assert _codes(_form(tmp_path, paint)) == (["STRUCT_FORM_BOX_MISMATCH"] if reported else [])


@pytest.mark.parametrize("grouped", [False, True])
def test_painted_tick_over_a_box_stored_as_ticked(tmp_path, grouped):
    """Only the appearance state is "Off": the file does not store an empty box."""
    def paint(doc, xrefs):
        page, box = doc[0], fitz.Rect(60, 200, 72, 212)
        page.draw_line(box.tl + (1, 1), box.br - (1, 1))
        page.draw_line(box.tr + (-1, 1), box.bl + (1, -1))
        doc.xref_set_key(xrefs["yes"], "AS", "/Off")
        if grouped:
            parent = doc.get_new_xref()
            doc.update_object(parent, f"<</FT/Btn/T(choice)/V/Yes/Kids[{xrefs['yes']} 0 R]>>")
            for key in ("V", "T"):
                doc.xref_set_key(xrefs["yes"], key, "null")
            doc.xref_set_key(xrefs["yes"], "Parent", f"{parent} 0 R")
        else:
            doc.xref_set_key(xrefs["yes"], "V", "/Yes")
    assert _codes(_form(tmp_path, paint)) == []


@pytest.mark.parametrize("stored, drawn, reported", [
    ("/Yes", ("/Off", "/No"), True),
    ("/No", ("/Off", "/No"), False),
    ("/Yes", ("/Yes", "/No"), False),       # macOS Preview keeps the previous choice drawn
    ("/Yes", ("/Off", "/Off"), False),      # nothing is drawn: no answer is shown
])
def test_group_of_buttons_that_draws_another_choice(tmp_path, stored, drawn, reported):
    def group(doc, xrefs):
        parent = doc.get_new_xref()
        kids = [xrefs["yes"], xrefs["no"]]
        doc.update_object(parent, f"<</FT/Btn/Ff 32768/T(choice)/V{stored}/Kids[{kids[0]} 0 R {kids[1]} 0 R]>>")
        for xref, state, name in zip(kids, drawn, ("Yes", "No")):
            look = doc.xref_get_key(xref, "AP/N/Yes")[1]
            doc.xref_set_key(xref, "AP", f"<</N<</{name} {look}/Off {look}>>>>")
            doc.xref_set_key(xref, "AS", state)
            for key in ("V", "T"):
                doc.xref_set_key(xref, key, "null")
            doc.xref_set_key(xref, "Parent", f"{parent} 0 R")
    path = _form(tmp_path, group)
    assert ("STRUCT_FORM_VALUE_MISMATCH" in _codes(path)) == reported
    if reported:
        assert 'shows "No" on the page, but the file stores "Yes"' in get_flag_sentence(check_form_fields(str(path))[0], "en")


@pytest.mark.parametrize("script, reported", [
    ("event.value = '99 000,00 EUR';", True),
    ("event.value = '16 000,00';", False),                              # what is stored
    ("event.value = 'XXXX XXXX 0123';", False), ("event.value = 'Voir annexe';", False),
    ('AFNumber_Format(2, 0, 0, 0, " EUR", false);', False),
    ("if (event.value == '') event.value = 'to be filled in';", False),
    ('event.value = "N° " + event.value + " / 2026";', False),           # not one fixed text
    ("event.value = 'N° ' + event.value + ' / 2026';", False),
])
def test_script_that_shows_a_fixed_text(tmp_path, script, reported):
    doc = fitz.open()
    _widget(doc.new_page(), fitz.PDF_WIDGET_TYPE_TEXT, "salary", (60, 100, 260, 118), "16000",
            script_format=script)
    doc.save(tmp_path / "script.pdf")
    assert _codes(tmp_path / "script.pdf") == (["STRUCT_FORM_VALUE_MISMATCH"] if reported else [])


@pytest.mark.parametrize("total, reported", [("38400000", False), ("48400000", True)])
def test_product_is_checked_like_a_sum(tmp_path, total, reported):
    """16000 x 2400"""
    path = _form(tmp_path, total=total, script_calc=SUM.replace("SUM", "PRD"))
    assert _codes(path) == (["STRUCT_FORM_TOTAL_MISMATCH"] if reported else [])


def test_product_of_a_row_left_empty(tmp_path):
    doc = fitz.open(_form(tmp_path, total="0", script_calc=SUM.replace("SUM", "PRD")))
    widget = next(w for w in doc[0].widgets() if w.field_name in SUM)
    doc.xref_set_key(widget.xref, "V", "()")
    doc.save(tmp_path / "empty.pdf")
    assert "STRUCT_FORM_TOTAL_MISMATCH" not in _codes(tmp_path / "empty.pdf")


def test_many_boxes_on_a_page_full_of_strokes(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    shape = page.new_shape()
    for i in range(6000):
        shape.draw_line((i % 500, 400 + i // 20), (i % 500 + 3, 403 + i // 20))
    shape.finish()
    shape.commit()
    for i in range(150):
        _widget(page, fitz.PDF_WIDGET_TYPE_CHECKBOX, f"b{i}", (20 + i % 30 * 18, 20 + i // 30 * 18,
                                                               32 + i % 30 * 18, 32 + i // 30 * 18), False)
    doc.save(tmp_path / "many.pdf")
    start = time.perf_counter()
    assert _codes(tmp_path / "many.pdf") == []
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("stored, shown, same", [
    ("Durand", "Mme Durand", True), ("69003", "69003 Lyon", True), ("05/03/2026", "5/3/26", True),
    ("Impayé", "Payé", False), ("FR76 0112 3456", "FR76 3456 0112", True), ("0112 3456", "0112 3465", False),
    ("05/10/2026", "2026-10-05", True), ("05/10/2026", "15/10/2026", False),
])
def test_same_value_in_another_form(stored, shown, same):
    assert same_value(stored, shown) == same
