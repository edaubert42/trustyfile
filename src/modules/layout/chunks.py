"""The pieces of text of a page, in the order the page draws them."""

import re
from dataclasses import dataclass

import fitz  # PyMuPDF

# An IBAN, or an amount with its cents that is not a rate ("20,00 %")
IBAN = r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"
VALUE = re.compile(rf"{IBAN}|(?<![\d.,])(?:\d{{1,3}}(?:[ .,\u00a0\u202f]\d{{3}})*|\d{{4,}})[.,]\d{{2}}(?![\d%])")

# Added after the document was made, and it says so
SAID = re.compile(r"\b(?:signe|signé|signature|recu|reçu|pay[eé]e?s?\b|acquitt[eé]e?s?\b|tampon|signed|received|paid)", re.I)

_WEB_ENGINES = re.compile(r"weasyprint|skia|chrome|prince|qt \d|pdfreactor|flying saucer|openhtmltopdf", re.I)

MAX_PAGES = 5
MAX_CHUNKS = 3_000


@dataclass(frozen=True)
class Chunk:
    """One piece of text drawn in one go.

    Attributes:
        text: What it says.
        left, right: Where it starts and ends, in points.
        base: Height of its baseline, from the top of the page.
        size: Font size.
        font: Font name.
    """
    text: str
    left: float
    right: float
    base: float
    size: float
    font: str


def from_a_web_page(doc: fitz.Document) -> bool:
    """True when a browser or a program of that kind made the file.

    They draw what a style sheet places (a badge, a total, a rotated text)
    after the rest of the page: there, coming last means nothing.

    Example:
        Producer "Skia/PDF m156" -> True
    """
    return bool(_WEB_ENGINES.search(f"{doc.metadata.get('producer')} {doc.metadata.get('creator')}"))


def upright_pages(doc: fitz.Document) -> list[fitz.Page]:
    """The first pages, without those shown turned: their lines run another way."""
    return [page for page in doc.pages(0, min(len(doc), MAX_PAGES)) if not page.rotation]


def read_chunks(page: fitz.Page) -> list[Chunk]:
    """The visible horizontal texts of a page, in drawing order.

    Example:
        [Chunk("Total TTC :", 380.0, 453.9, 408.0, 12.0, "Arial"), Chunk("1 200,00 EUR", ...)]
    """
    chunks = []
    for span in page.get_texttrace()[:MAX_CHUNKS]:
        text = "".join(chr(char[0]) for char in span["chars"])
        if span["type"] == 3 or abs(span["dir"][0] - 1) > 0.01 or not text.strip():
            continue
        x, y = span["chars"][0][2]
        chunks.append(Chunk(text.strip(), x, span["bbox"][2], y, span["size"], span["font"]))
    return chunks
