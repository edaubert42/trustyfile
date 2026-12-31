"""Letters that a font of the file keeps, and that no text uses any more.

Word, Chrome or LibreOffice put in the file only the letters the document uses. A name
changed afterwards in this same font is written with the letters found there: the eye sees
nothing. But the letters that only the old name used stay: "Karim" became "Marie", the K is
still in the font.

Pages taken out of a file leave their letters too: it asks for a check, it does not accuse.
"""

import re

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.content_stream import MAX_PAGES
from src.modules.fonts.font_swaps import MAX_CMAP_BYTES, declared_characters
from src.modules.shared.run_checks import finding
from src.modules.shared.text_operators import character_codes, page_fonts, text_operations

CODE = "LAYOUT_VALUE_APART"
# The programs that keep only the letters used, whatever the document. Of 1,079 honest bills and
# orders of the web they made and nobody saved again, 1 keeps unused letters. Adobe's and iText often do: not here.
_KEEPS_USED_LETTERS_ONLY = re.compile(
    r"^(?:Microsoft|Skia/PDF|LibreOffice|OpenOffice|Qt |GPL Ghostscript|Canva|wkhtmltopdf|Select\.Pdf|Powered By Crystal)"
    r"|Quartz PDFContext", re.I)
MAX_FONTS = 100             # of the file
MAX_TEXTS = 50_000          # of the file: beyond, reading them takes seconds
FEW = 3                     # letters, or this share of the font: more, and it was not cut to the letters used
FEW_SHARE = 0.25
MAX_QUOTED = 10


def _declared(doc: fitz.Document, fonts: dict[int, str]) -> dict[int, tuple[object, dict[int, str]]] | None:
    """Font -> what tells two fonts with one list of letters, and this list: {code: letter}.

    Without a /ToUnicode table, Word gives a width to the letters used and 0 to the others.
    None when the lists are too long: they are a few KB in an honest file.
    """
    found: dict[int, tuple[object, dict[int, str]]] = {}
    tables: dict[str, dict[int, str]] = {}
    bytes_left = MAX_CMAP_BYTES
    for font, kind in fonts.items():
        table_kind, table = doc.xref_get_key(font, "ToUnicode")
        if table_kind == "xref":
            if table not in tables:
                cmap = doc.xref_stream(int(table.split()[0])) or b""
                bytes_left -= len(cmap)
                if bytes_left < 0:
                    return None
                tables[table] = declared_characters(cmap)
            found[font] = table, tables[table]
            continue
        widths_kind, widths = doc.xref_get_key(font, "Widths")
        first = doc.xref_get_key(font, "FirstChar")[1]
        if kind != "TrueType" or doc.xref_get_key(font, "Encoding")[0] != "name" or not first.isdecimal():
            continue
        if widths_kind == "xref":
            widths = doc.xref_object(int(widths.split()[0]), compressed=True)
        bytes_left -= len(widths)
        if bytes_left < 0:
            return None
        # ASCII only: the other codes are not the same letter in every encoding
        found[font] = font, {code: chr(code) for code, width in enumerate(widths.strip("[] ").split(), int(first))
                             if 32 < code < 127 and width.strip("0.")}
    return found


def check_leftover_letters(doc: fitz.Document) -> Flag | None:
    """kind "letters": characters that the fonts of the file hold and no text writes.

    A hidden text counts as a text. A document with a form field or an annotation (a link
    is not one) is not read: they write with the same fonts. Nor is a page that shows more
    text than text_operations reads, or a file one font of which is there whole.

    shortcut: a text drawn inside a drawing of a Type3 font is not seen, nobody writes so.

    Example:
        "Karim Exemple" changed to "Marie Exemple" with the letters of the file -> "K"
    """
    if not _KEEPS_USED_LETTERS_ONLY.search((doc.metadata or {}).get("producer") or "") or len(doc) > MAX_PAGES:
        return None
    kinds: dict[int, str] = {}
    for page in doc:
        if page.first_annot or page.first_widget:
            return None
        kinds |= {font: kind for font, (_name, kind) in page_fonts(doc, page).items()}
        if len(kinds) > MAX_FONTS:
            return None
    declared_by = _declared(doc, kinds)
    if not declared_by or not any(declared for _source, declared in declared_by.values()):
        return None                                 # before reading the pages: that is the long part

    used: dict[int, set[int]] = {}
    texts_left = MAX_TEXTS
    for page in doc:
        texts = text_operations(doc, page, hidden=True)
        texts_left -= len(texts)
        if texts_left < 0:
            return None
        read = 0
        for font, text in texts:
            codes = character_codes(doc, font, text)
            if text and not codes:
                return None                         # an encoding we do not read
            used.setdefault(font, set()).update(codes)
            read += len(codes)
        # A pattern, a mask, a very long stream... shows text that was not read
        if sum(char[1] >= 0 for span in page.get_texttrace() for char in span["chars"]) > read:
            return None

    letters: dict[object, tuple[dict[int, str], set[int]]] = {}
    for font in used.keys() & declared_by.keys():
        source, declared = declared_by[font]
        letters.setdefault(source, (declared, set()))[1].update(used[font])
    left: set[str] = set()
    for declared, codes in letters.values():
        letters_held = {code: letter for code, letter in declared.items() if letter.isprintable() and not letter.isspace()}
        written = {letters_held[code] for code in codes if code in letters_held}
        if not written:
            continue                                # a font for the spaces: whole or not, it says nothing
        unused = set(letters_held.values()) - written
        if len(unused) > max(FEW, FEW_SHARE * len(declared)):
            return None
        left |= unused
    return finding(CODE, "letters", ", ".join(sorted(left)[:MAX_QUOTED])) if left else None


CHECKS = (check_leftover_letters,)
