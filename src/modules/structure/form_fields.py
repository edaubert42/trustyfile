"""
Form fields that contradict the page (issue #145).

A PDF form field holds its answer twice:

    /V          the stored value, what software reads when it imports the form
    /AP, /AS    the appearance, what a person sees on the page

A viewer writes both at once. A tool or a script that edits only one leaves a
document that says two things, with nothing visible to a reader:

    the page shows   16000        the file stores   6000
    the page shows   [x] No       the file stores   No = not ticked

A form can also compute a field itself (a total), with a small script that
names the fields to add up. A person typing in a viewer gets the right total
every time, so a wrong one means a field was written from outside.

What a finding proves: the two copies disagree. It does NOT say which one is
true, nor who changed it: a badly written import script does this too. The
flags are therefore soft and ask for a check, they never prove a fraud.

A comparison that is not certain is skipped, never guessed:
  - nothing is drawn, or nothing is stored;
  - the file asks the viewer to redraw the fields (/NeedAppearances): what it
    draws now is not what the reader sees;
  - two fields overlap: the drawn text cannot be attributed to one of them;
  - the form reformats the value (a date, "1234.5" shown as "1 234,50 EUR"):
    numbers are compared as numbers, other formats are left alone;
  - a text cut by its box: one text contains the other;
  - accented letters, which many form fonts draw without naming them.

The guards come from public forms (test files of pdf.js, PDFBox, pypdf,
pdf-lib and pdfcpu, 2026-12-21). Computed totals are rare there, and the
honest documents of our own corpus hold only one form.
"""

import logging
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from math import prod

import fitz  # PyMuPDF
import numpy as np

from src.models import Flag
from src.modules.shared.content_stream import MAX_PAGES
from src.render_safety import safe_zoom

logger = logging.getLogger(__name__)

# Two cents, like the other arithmetic checks (payslip, e-invoice).
TOLERANCE = Decimal("0.02")

# Longer texts are paragraphs: their box can cut them in the middle, where
# neither text contains the other (public file AcroFormsBasicFields.pdf).
MAX_TEXT = 200

_HIDDEN = 2 | 32            # annotation flags Hidden and NoView
_PASSWORD = 1 << 13         # text field drawn as ****

# AFSimple_Calculate("SUM", new Array("a", "b")): the call Acrobat writes when
# the author picks "Value is the sum of the following fields". Also seen with
# ["a", "b"] and with one string "a, b".
# The call must be the WHOLE script: a line after it may change the total (add a
# tax, round). Names are read as quoted strings, so they may hold ")" or "]".
_STRINGS = r'"[^"\\]*"(?:\s*,\s*"[^"\\]*")*'
_SUM_SCRIPT = re.compile(
    r'\s*AFSimple_Calculate\s*\(\s*"(SUM|PRD)"\s*,\s*'
    rf'(?:new\s+Array\s*\(\s*({_STRINGS})\s*\)|\[\s*({_STRINGS})\s*\]|({_STRINGS}))'
    r'\s*\)[\s;]*')
_QUOTED = re.compile(r'"([^"]*)"')
_DATE = re.compile(r"\d{1,4}([/.-])\d{1,2}\1\d{1,4}")
# event.value = '4 200,00 EUR';  as the whole format script
# The quotes hold one literal: '"N° " + event.value' builds a text, it does not set one.
_FIXED_TEXT = re.compile(r"""\s*event\.value\s*=\s*(?:"([^"\\]*)"|'([^'\\]*)')\s*;?\s*""")
_TICKS = frozenset("xX✓✔✗✘☒☑")

# "16000", "1 234,50", "1.234,50 EUR", "$1,234.50", "20 %"
_NUMBER = re.compile(r"[-+]?(\d{1,3}(?:([ .,'])\d{3})(?:\2\d{3})*|\d+)(?:([.,])(\d+))?")
_UNITS = re.compile(r"eur|usd|gbp|chf|[€$£%]", re.I)


@dataclass(frozen=True)
class FormConflict:
    """One field that says two things.

    Attributes:
        page: 0-based page number, like every "instances" entry.
        bbox: Where the field is on the page.
        name: Name of the field in the form.
        shown: What the page shows (empty for a box: it is ticked).
        stored: What it should be to agree: the stored value, the sum of the
            fields for a total, the longest length accepted for a long value.
    """
    page: int
    bbox: tuple[float, float, float, float]
    name: str
    shown: str
    stored: str


@dataclass(frozen=True)
class _Field:
    """What is needed from a PyMuPDF widget, which dies with its page."""
    xref: int
    page: int
    rect: fitz.Rect
    kind: str
    name: str
    value: str
    flags: int
    max_len: int
    script_sum: str
    format_script: str
    formatted: bool
    visible: bool


def _plain(text: str) -> str:
    """The unaccented letters and digits of a text, lower case.

    Accented letters are dropped, not converted: many form fonts do not say
    which characters they draw beyond plain ASCII, so "Hélène" can come back
    from the page as "H l ne" (13 honest public forms do this).

    Example:
        >>> _plain("Hélène  LEFÈVRE") == _plain("H l ne LEF VRE")
        True
    """
    return "".join(c for c in text.lower() if c.isascii() and c.isalnum())


def numbers(text: str) -> set[Decimal]:
    """Every way to read `text` as ONE number, empty when it is not a number.

    "1,234" is 1234 in English and 1.234 in French: both are returned, and
    the caller decides (two texts agree as soon as one reading is shared).

    Examples:
        >>> numbers("1 234,50 EUR")
        {Decimal('1234.50')}
        >>> sorted(numbers("1,234"))
        [Decimal('1.234'), Decimal('1234')]
        >>> numbers("05/10/2026")
        set()
    """
    bare = _UNITS.sub("", re.sub(r"\s", " ", text)).strip()
    match = _NUMBER.fullmatch(bare)
    if not match:
        return set()
    units, separator, _, cents = match.groups()
    sign = "-" if bare.startswith("-") else ""
    readings = {Decimal(sign + re.sub(r"\D", "", units) + (f".{cents}" if cents else ""))}
    if separator and separator in ".," and not cents and units.count(separator) == 1:
        readings.add(Decimal(sign + units.replace(separator, ".")))
    return readings


def same_value(stored: str, shown: str, formatted: bool = False) -> bool:
    """True unless the two texts certainly say different things.

    Args:
        stored: The field's /V.
        shown: The text drawn in the field's box.
        formatted: The form reformats what is typed (it has a format script).

    Examples:
        >>> same_value("1234.5", "1 234,50 €")      # same number
        True
        >>> same_value("6000", "16000")
        False
        >>> same_value("2026-10-05", "5 oct. 2026", formatted=True)
        True
        >>> same_value("12 rue des Lilas, 75011 Paris", "12 rue des Lilas, 750")
        True
        >>> same_value("Impayé", "Payé")
        False
    """
    a, b = _plain(stored), _plain(shown)
    if not a or not b or a == b:
        return True
    left, right = numbers(stored), numbers(shown)
    if left and right:
        # A format may show a negative number in red, without its minus sign.
        if formatted:
            left |= {-x for x in left if x < 0}
        # A display may round (1234.567 -> 1 234,57) or show 0.2 as "20 %".
        scale = 100 if "%" in shown and "%" not in stored else 1
        return any(abs(x * scale - y) <= max(TOLERANCE, _half_unit(y)) for x in left for y in right)
    if formatted or a.startswith(b) or b.startswith(a) or min(len(a), len(b)) >= 10 and (a in b or b in a):
        return True
    if _DATE.fullmatch(stored.strip()) and _DATE.fullmatch(shown.strip()):      # 05/10/2026, 2026-10-05, 5/10/26
        day, other = (sorted(int(n) % 100 for n in re.findall(r"\d+", text)) for text in (stored, shown))
        return day == other
    # The same words in another order, or with more around them ("Mme Durand", "69003
    # Lyon"). The words of a number keep their digits: "0112 3456" is not "0112 3465".
    words, others = ({_plain(w) for w in text.split()} - {""} for text in (stored, shown))
    return words <= others or others <= words or (sorted(a) == sorted(b) and not re.search(r"\d", a))


def _half_unit(shown: Decimal) -> Decimal:
    """Half of the last decimal shown: "1 235" may stand for 1234.5."""
    return Decimal(5).scaleb(shown.as_tuple().exponent - 1)


def _read_fields(doc: fitz.Document) -> list[_Field]:
    """Every field of the first MAX_PAGES pages.

    Hidden fields are kept, marked not visible: a viewer adds them into totals.
    """
    found = []
    for page in doc.pages(0, min(len(doc), MAX_PAGES)):
        for w in page.widgets() or []:
            flags = doc.xref_get_key(w.xref, "F")[1]
            hidden = (int(flags) if flags.isdigit() else 0) & _HIDDEN
            value = w.field_value if isinstance(w.field_value, str) else ""
            found.append(_Field(
                xref=w.xref, page=page.number, rect=fitz.Rect(w.rect), kind=w.field_type_string,
                name=w.field_name or "", value=value.strip(), flags=w.field_flags or 0,
                max_len=w.text_maxlen or 0, script_sum=w.script_calc or "",
                format_script=w.script_format or "", formatted=bool(w.script_format),
                visible=not (hidden or w.rect.is_empty)))
    return found


def _drawn_words(doc: fitz.Document, number: int) -> list[tuple]:
    """The words drawn by the fields of a page, without the page's own text.

    The page content is emptied first (in memory only): a label printed under
    a field would otherwise be read as the field's text.
    """
    doc.xref_set_key(doc[number].xref, "Contents", "null")
    return doc.reload_page(doc[number]).get_text("words")


def _text_conflicts(doc: fitz.Document, fields: list[_Field]) -> list[FormConflict]:
    """Text fields whose drawn text is not their stored value."""
    conflicts = []
    for number in sorted({f.page for f in fields if f.kind == "Text" and f.value}):
        here = [f for f in fields if f.page == number]
        words = _drawn_words(doc, number)
        for f in here:
            if f.kind != "Text" or not f.value or len(f.value) > MAX_TEXT or f.flags & _PASSWORD:
                continue
            inside = f.rect + (1, 1, -1, -1)
            if any(other is not f and inside.intersects(other.rect) for other in here):
                continue
            shown = " ".join(w[4] for w in words
                             if fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) in f.rect)
            if not same_value(f.value, shown, f.formatted):
                conflicts.append(FormConflict(number, tuple(f.rect), f.name, shown, f.value))
    return conflicts


def _box_conflicts(doc: fitz.Document, fields: list[_Field]) -> list[FormConflict]:
    """Boxes ticked on the page that the file stores as not ticked.

    The opposite (stored as ticked, drawn empty) is left alone: a script that
    fills /V and forgets /AS is a common bug, and the reader sees no answer.
    Radio buttons, and boxes sharing one name, are left alone too: macOS
    Preview keeps the previous choice drawn (public file pdf.js issue15096).
    """
    names = Counter(f.name for f in fields)
    conflicts = []
    for f in fields:
        if f.kind != "CheckBox" or names[f.name] > 1:
            continue
        kind, drawn = doc.xref_get_key(f.xref, "AS")
        stored_kind, stored = doc.xref_get_key(f.xref, "V")
        if kind == stored_kind == "name" and drawn != "/Off" and stored == "/Off":
            conflicts.append(FormConflict(f.page, tuple(f.rect), f.name, "", ""))
    return conflicts


def _painted_ticks(doc: fitz.Document, fields: list[_Field]) -> list[FormConflict]:
    """Boxes stored as not ticked, with a tick painted on the page inside them.

    The form draws an empty box, the page itself draws the tick: two strokes
    slanted in opposite directions, or one of the characters used as a tick. It
    must be seen: not the invisible text of an OCR, nor white on white.
    """
    empty = defaultdict(list)
    for f in fields:
        if f.kind == "CheckBox" and doc.xref_get_key(f.xref, "AS")[1] == "/Off" and not _stored_ticked(doc, f):
            empty[f.page].append(f)
    conflicts = []
    for number, boxes in empty.items():
        page = doc[number]
        strokes = np.array([(*item[1], *item[2]) for path in page.get_drawings()
                            for item in path["items"] if item[0] == "l"]).reshape(-1, 4)
        letters = [(chr(char[0]), fitz.Rect(char[3])) for span in page.get_texttrace()
                   if span["type"] != 3 for char in span["chars"]]
        for f in boxes:
            typed = "".join(letter for letter, box in letters if (box.tl + box.br) / 2 in f.rect).strip()
            if ((typed and typed in _TICKS) or _crossed(strokes, f.rect)) and _has_ink(page, f.rect):
                conflicts.append(FormConflict(number, tuple(f.rect), f.name, "", ""))
    return conflicts


def _stored_ticked(doc: fitz.Document, f: _Field) -> bool:
    """True when /V ticks this box, whatever its appearance state /AS says.

    In a group, /V is on the parent and names the one box it ticks: the box
    that has a drawing for that state.

    Example:
        a lone box with "/V /Yes /AS /Off" -> True
    """
    grouped = doc.xref_get_key(f.xref, "Parent")[0] == "xref"
    kind, stored = doc.xref_get_key(f.xref, "V")
    if kind == "null" and grouped:
        kind, stored = doc.xref_get_key(f.xref, "Parent/V")
    if kind != "name" or stored == "/Off":
        return False
    return not grouped or doc.xref_get_key(f.xref, f"AP/N/{stored[1:]}")[0] != "null"


def _crossed(strokes: np.ndarray, box: fitz.Rect) -> bool:
    """True when a stroke going up and one going down (rows x0, y0, x1, y1) lie inside the box.

    Two diagonals of a hatched box are parallel: they are not a tick.
    """
    x, y = strokes[:, [0, 2]], strokes[:, [1, 3]]
    inside = ((x > box.x0 - 2) & (x < box.x1 + 2) & (y > box.y0 - 2) & (y < box.y1 + 2)).all(axis=1)
    dx, dy = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]
    slanted = inside & (np.minimum(abs(dx), abs(dy)) > box.width / 5)
    return bool((slanted & (dx * dy > 0)).any() and (slanted & (dx * dy < 0)).any())


def _has_ink(page: fitz.Page, box: fitz.Rect) -> bool:
    """True when the inside of the box, as displayed, is not of one colour."""
    inner = (box + (box.width / 5, box.height / 5, -box.width / 5, -box.height / 5)) * page.rotation_matrix
    zoom = safe_zoom(page, 150)
    pixels = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=inner, colorspace=fitz.csGRAY).samples
    return bool(pixels) and max(pixels) - min(pixels) > 60


def _radio_conflicts(doc: fitz.Document, fields: list[_Field]) -> list[FormConflict]:
    """Groups of buttons (a "Yes" and a "No") that draw one choice and store another.

    macOS Preview keeps the previous choice drawn next to the new one (public
    file pdf.js issue15096): only a group drawing a single choice, which is not
    the stored one, is reported.
    """
    groups = defaultdict(list)
    for f in fields:
        kind, parent = doc.xref_get_key(f.xref, "Parent")
        if f.kind in ("RadioButton", "CheckBox") and kind == "xref":
            groups[int(parent.split()[0])].append(f)
    conflicts = []
    for parent, buttons in groups.items():
        kind, stored = doc.xref_get_key(parent, "V")
        drawn = [(f, doc.xref_get_key(f.xref, "AS")[1]) for f in buttons]
        ticked = [(f, state) for f, state in drawn if state.startswith("/") and state != "/Off"]
        if kind == "name" and stored != "/Off" and len(ticked) == 1 and ticked[0][1] != stored:
            f, state = ticked[0]
            conflicts.append(FormConflict(f.page, tuple(f.rect), f.name, state[1:], stored[1:]))
    return conflicts


def _script_conflicts(fields: list[_Field]) -> list[FormConflict]:
    """Fields whose script displays a fixed text in place of what is stored.

    Example:
        stored "1 200,00", script "event.value = '4 200,00';" -> shown "4 200,00"
    """
    conflicts = []
    for f in fields:
        fixed = _FIXED_TEXT.fullmatch(f.format_script)
        shown = (fixed[1] or fixed[2] or "").strip() if fixed and f.kind == "Text" else ""
        # "XXXX XXXX 0123" hides an account number, "see annex" stands for an amount
        hidden = re.search(r"([xX*•])\1\1", shown) or (re.search(r"\d", f.value) and not re.search(r"\d", shown))
        if f.value and shown and not hidden and not same_value(f.value, shown):
            conflicts.append(FormConflict(f.page, tuple(f.rect), f.name, shown, f.value))
    return conflicts


def _one_number(text: str) -> Decimal | None:
    """The number this text holds, None when it can be read in two ways."""
    readings = numbers(text)
    return readings.pop() if len(readings) == 1 else None


def _total_conflicts(fields: list[_Field], truncated: bool = False) -> list[FormConflict]:
    """Totals the form computes itself that are not the sum of their fields.

    Skipped when a field of the sum is missing from the pages read, holds
    something other than one clear number, or appears twice with two values
    (public file pdf.js issue15092). Empty fields count as zero, as in
    a viewer, but a sum of empty fields only is not checked.

    Args:
        fields: All the fields read, hidden ones included.
        truncated: Some pages were not read, so a group may miss members.
    """
    values: dict[str, set[str]] = defaultdict(set)
    for f in fields:
        values[f.name].add(f.value)
    conflicts = []
    for f in fields:
        script = _SUM_SCRIPT.fullmatch(f.script_sum)
        total = _one_number(f.value)
        if not f.visible or not script or total is None:
            continue
        listed = next(group for group in script.groups()[1:] if group)
        names = [n.strip() for quoted in _QUOTED.findall(listed) for n in quoted.split(",")]
        if truncated and any(n not in values for n in names):    # a group, or missing
            continue
        # A name can stand for a group: "line" adds "line.1", "line.2"...
        parts = [[v for k, v in values.items() if k == n or k.startswith(n + ".")] for n in names]
        terms = [v for part in parts for v in part]
        amounts = [_one_number(value) for v in terms for value in v if value]
        if not all(parts) or any(len(v) > 1 for v in terms) or not amounts or None in amounts:
            continue
        if script[1] == "PRD" and not all(value for v in terms for value in v):
            continue                                    # a row of the form left empty
        expected = sum(amounts) if script[1] == "SUM" else prod(amounts)
        if abs(expected - total) > TOLERANCE:
            conflicts.append(FormConflict(f.page, tuple(f.rect), f.name, f.value, str(expected)))
    return conflicts


def _too_long(fields: list[_Field]) -> list[FormConflict]:
    """Text values longer than the field accepts (/MaxLen)."""
    return [FormConflict(f.page, tuple(f.rect), f.name, f.value[:MAX_TEXT], str(f.max_len))
            for f in fields if f.kind == "Text" and 0 < f.max_len < len(f.value)]


def _flag(code: str, message: str, conflicts: list[FormConflict]) -> list[Flag]:
    """One critical flag listing its fields, or none.

    Critical but SOFT, like PAYSLIP_NET_MISMATCH: alone it lands in REVIEW
    ("check this"), never in a fraud band.
    """
    if not conflicts:
        return []
    return [Flag(severity="critical", code=code, message=message,
                 details={"instances": [asdict(c) for c in conflicts]})]


def check_form_fields(pdf_path: str) -> list[Flag]:
    """Flag the form fields of a PDF that contradict themselves.

      STRUCT_FORM_VALUE_MISMATCH  the page shows a value, the file stores another
      STRUCT_FORM_BOX_MISMATCH    a box is ticked on the page, stored as not ticked
      STRUCT_FORM_TOTAL_MISMATCH  a total the form computes is not its sum
      STRUCT_FORM_VALUE_TOO_LONG  a value longer than a viewer lets anyone type

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Zero to four critical flags. None for a PDF without a form, nor for a
        file that cannot be read (never raises).

    Example:
        A form whose "salary" box shows 16000 and stores 6000 ->
        [Flag(critical, STRUCT_FORM_VALUE_MISMATCH, details={"instances": [
            {"page": 0, "bbox": (260, 191, 460, 209), "name": "salary",
             "shown": "16000", "stored": "6000"}]})]
    """
    try:
        with fitz.open(pdf_path) as doc:
            if not doc.is_form_pdf:
                return []
            fields = _read_fields(doc)
            visible = [f for f in fields if f.visible]
            truncated = len(doc) > MAX_PAGES
            # "NeedAppearances": the viewer draws the fields again. A program that fills
            # a form that way leaves the old drawings, which nobody sees.
            redrawn = doc.xref_get_key(doc.pdf_catalog(), "AcroForm/NeedAppearances")[1] == "true"
            boxes = _box_conflicts(doc, visible) + _painted_ticks(doc, visible)
            values = _script_conflicts(visible)
            if not redrawn:
                values += _radio_conflicts(doc, visible)
                values += _text_conflicts(doc, visible)     # last: it empties the pages
    except Exception as exc:
        logger.warning("form fields: could not read %s: %s", pdf_path, exc)
        return []
    return [
        *_flag("STRUCT_FORM_VALUE_MISMATCH",
               "Form fields show a value on the page and store another one", values),
        *_flag("STRUCT_FORM_BOX_MISMATCH",
               "Boxes are ticked on the page and stored as not ticked", boxes),
        *_flag("STRUCT_FORM_TOTAL_MISMATCH",
               "A total computed by the form is not the sum of its fields", _total_conflicts(fields, truncated)),
        *_flag("STRUCT_FORM_VALUE_TOO_LONG",
               "Form fields hold a value longer than they accept", _too_long(visible)),
    ]
