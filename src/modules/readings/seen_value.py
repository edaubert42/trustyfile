"""An amount or an IBAN that the page shows and its text does not hold.

A total can be hidden and drawn again in many ways: picture, shapes, letters
cut in halves... Looking for each way never ends. Reading the drawn page, as a
person does, finds them all.

Only the rows with a total, a net pay, a balance or an IBAN are read, put one
under the other in one picture: one call to Tesseract, less than a second. A
second and a third one only when a value is missing from the text.
"""

import os
import re
import unicodedata
from textwrap import wrap

import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image

from src.models import Flag
from src.modules.shared.iban import visible_ibans
from src.modules.shared.run_checks import finding
from src.render_safety import safe_zoom

CODE = "READINGS_DIFFER"

# One thread for each Tesseract: with one per processor, two analyses at a time
# wait for each other, and a row takes 4 s instead of 1. pytesseract hands it over.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

MAX_PAGES_READ = 2
MAX_ROWS = 12
MIN_WORDS = 20                  # a page with less text is a scan, or a drawing
MIN_DIGITS = 4                  # "5,00" is too short to tell a change from a mistake
MARGIN = 3                      # points above and below a row
MAX_ROW_HEIGHT = 40             # points: above, it is a title or a watermark
GAP = 24                        # white pixels between two rows
CONTRAST = 40                   # grey levels between a line and the paper
TIMEOUT = 5                     # seconds, for each call to Tesseract
READ_AT = 300                   # dots per inch
CONFIRMED_AT = (200, 600)       # what is drawn reads the same at any size, a mistake of Tesseract does not

MONEY = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[ .,']\d{3})+|\d+)[.,]\d{2}(?![\d.,%]| ?%)")
_LABEL = re.compile(r"\b(?:total|net|ttc|solde|montant|iban|salaire|brut|loyer|somme|balance|amount|due"
                    r"|betrag|summe|gesamt\w*|importe|totale)\b", re.I)
# What Tesseract takes for each other: seen -> written
_LOOK_ALIKE = {"0": "689O", "1": "7I", "2": "7Z", "3": "589", "5": "3689S", "6": "0589", "7": "12",
               "8": "035689B", "9": "03568", "O": "0", "I": "1", "S": "5", "B": "8", "Z": "2"}
# A font that does not say which characters it draws, or that uses numbers of its own for them
_NO_LETTER = re.compile("[\x00-\x08\x0e-\x1f\ufffd\ue000-\uf8ff]")


def plain(text: str) -> str:
    """Digits and capitals only; the wide digits of an Asian font are plain digits.

    Example:
        >>> plain("Net : 1 200,00 €")
        'NET120000'
    """
    return re.sub(r"[^0-9A-Z]", "", unicodedata.normalize("NFKC", text).upper())


def _rows(page: fitz.Page) -> list[fitz.Rect]:
    """The bands of the page, over its full width, that hold one of the labels.

    Not the ones whose text cannot be compared: a font without usable text, a stamp.
    """
    bands: list[fitz.Rect] = []
    words = page.get_text("words")
    for _, y0, _, y1, word, *_ in sorted(words, key=lambda word: word[1]):
        if _LABEL.search(word) and y1 - y0 < MAX_ROW_HEIGHT and not (bands and (y0 + y1) / 2 <= bands[-1].y1):
            bands.append(fitz.Rect(page.rect.x0, y0 - MARGIN, page.rect.x1, y1 + MARGIN) & page.rect)
    # "Reçu 1 200,00": a stamp is an annotation, the structure module reads those
    left_out = [note.rect for note in page.annots(types=[fitz.PDF_ANNOT_STAMP])]
    left_out += [fitz.Rect(word[:4]) for word in words if _NO_LETTER.search(word[4])]
    return [band for band in bands if not any(band.intersects(area) for area in left_out)][-MAX_ROWS:]  # totals come last


def _without_borders(row: np.ndarray, margin: int) -> np.ndarray:
    """The picture of a row without the vertical lines of its table, which Tesseract reads as a 1.

    A border crosses the whole height of the text. A digit does not: it stops
    where the tail of a "p" begins.

    Args:
        row: Grey levels, one line of the array for one line of pixels.
        margin: Pixels above and below the text.
    """
    paper, text = np.median(row), row[margin:-margin].astype(int)
    row[:, (np.ptp(text, axis=0) < CONTRAST) & (abs(text[0] - paper) > CONTRAST)] = paper
    return row


def _read(page: fitz.Page, bands: list[fitz.Rect], dpi: int) -> str:
    """The rows as Tesseract reads them, drawn one under the other."""
    zoom = safe_zoom(page, dpi)
    strips = []
    for band in bands:
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=band, colorspace=fitz.csGRAY)
        row = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width).copy()
        strips.append(Image.fromarray(_without_borders(row, max(1, round(MARGIN * zoom)))))
    sheet = Image.new("L", (max(strip.width for strip in strips), sum(strip.height + GAP for strip in strips)), 255)
    top = 0
    for strip in strips:
        sheet.paste(strip, (0, top))
        top += strip.height + GAP
    return pytesseract.image_to_string(sheet, lang="fra", config="--psm 6", timeout=TIMEOUT)


def _known(page: fitz.Page, bands: list[fitz.Rect]) -> str:
    """All the page says without being looked at: its text, its form fields, its comments.

    With what Tesseract may honestly make of the text: two columns read as one
    amount, the apostrophe of a Swiss amount (29’715.00) read as a 7.
    """
    text, words = page.get_text(), page.get_text("words")
    glued = []                                  # "7" pieces, then "141,00" in the next column: 7 141,00
    for band in bands:
        row = [word for word in sorted(words) if band.y0 <= (word[1] + word[3]) / 2 <= band.y1]
        for left, right in zip(row, row[1:]):
            apart = right[0] - left[2] > 0.35 * (left[3] - left[1])      # wider than the space inside an amount
            if apart and re.fullmatch(r"\d{1,3}", left[4]) and re.match(r"\d{3}[.,]\d{2}(?!\d)", right[4]):
                glued.append(left[4] + right[4])
    swiss = re.sub("[’']", "7", " ".join(re.findall(r"\S*\d[’']\d{3}\S*", text)))
    fields = [str(field.field_value or "") for field in page.widgets()]
    notes = [str(note.info.get("content") or "") for note in page.annots()]
    joined = "".join(word[4] for word in words)     # an amount written digit by digit
    return " ".join(map(plain, (joined, text, swiss, *glued, *fields, *notes)))


def _values(line: str) -> dict[str, str]:
    """Amounts and valid IBANs of a line: without separators -> as shown to the user.

    Example:
        >>> _values("Total TTC 7 400,00")
        {'740000': '7 400,00'}
    """
    found = {plain(match[0]): match[0] for match in MONEY.finditer(line)}
    found.update({iban: " ".join(wrap(iban, 4)) for iban in visible_ibans(line)})
    return {key: value for key, value in found.items() if len(key) >= MIN_DIGITS}


def _written(seen: str, known: str) -> bool:
    """True when the text holds this value, but for digits Tesseract takes for each other.

    Example:
        >>> _written("81800", "TOTAL 81500")
        True
    """
    return re.search("".join(f"[{char}{_LOOK_ALIKE.get(char, '')}]" for char in seen), known) is not None


def _only_seen(rows: str, known: str) -> tuple[dict[str, str], bool]:
    """The values of the rows where none is in the text, and whether another row has one that is.

    A row with one known value is right: the other one belongs to a chart or
    to an advertisement printed beside it.
    """
    missing, some_known = {}, False
    for line in rows.splitlines():
        values = _values(line) if _LABEL.search(line) else {}
        if any(_written(key, known) for key in values):
            some_known = True
        else:
            missing.update(values)
    return missing, some_known


def _is_a_scan(page: fitz.Page) -> bool:
    """True when most of the text is not what the reader sees: a machine wrote it, with its own mistakes.

    Not seen: invisible text, or text that a picture is drawn over afterwards.
    Most of it, not all: a scan may carry a visible line added afterwards.
    """
    pictures = [(number, fitz.Rect(box)) for number, (kind, box) in enumerate(page.get_bboxlog())
                if kind == "fill-image"]
    hidden = total = 0
    for span in page.get_texttrace():
        total += len(span["chars"])
        if span["type"] == 3 or any(number > span["seqno"] and box.contains(fitz.Rect(span["bbox"]))
                                    for number, box in pictures):
            hidden += len(span["chars"])
    return 2 * hidden > total


def check_seen_value(doc: fitz.Document) -> Flag | None:
    """An amount or an IBAN that the page shows and its text does not hold.

    Read at three sizes before saying anything. Silent when no value of the
    text is recognised either: the page cannot be read that way. In a scan,
    whose text is another machine's reading, only a valid IBAN against another
    valid one counts: that is no reading mistake.

    Example:
        "Total TTC" in the text, a picture of "7 400,00" beside it
        -> Flag(kind="seen", found="7 400,00")
    """
    for page in doc.pages(0, min(len(doc), MAX_PAGES_READ)):
        text = page.get_text()
        bands = [] if page.rotation or len(text.split()) < MIN_WORDS else _rows(page)
        if not bands:
            continue
        known = _known(page, bands)
        missing, some_known = _only_seen(_read(page, bands, READ_AT), known)
        if _is_a_scan(page):
            missing = {key: value for key, value in missing.items() if key[0].isalpha() and visible_ibans(text)}
        if not missing or not some_known:
            continue
        for dpi in CONFIRMED_AT:
            again, _ = _only_seen(_read(page, bands, dpi), known)
            missing = {key: value for key, value in missing.items() if key in again}
        if missing:
            return finding(CODE, "seen", missing[min(missing)], page.number)
    return None


CHECKS = (check_seen_value,)
