"""A value the page draws apart from the text around it."""

import re
from collections import defaultdict

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.layout.chunks import IBAN, VALUE, Chunk, from_a_web_page, read_chunks, upright_pages
from src.modules.shared.run_checks import finding

CODE = "LAYOUT_VALUE_APART"
MIN_CHUNKS = 12       # fewer texts: no order to speak of
LINE_BACK = 12.0      # pt; a text may start a little above the previous one (columns)


def _downwards(chunks: list[Chunk]) -> bool:
    """True when the page is written from top to bottom."""
    return all(after.base >= before.base - LINE_BACK for before, after in zip(chunks, chunks[1:]))


def _replaces_a_value(chunk: Chunk, others: list[Chunk]) -> bool:
    """True when a value drawn out of turn sits where the page had one.

    A box placed by its style sheet ("Net à payer : 942,00" at the top) or a
    legal line at the foot is drawn out of turn too, with its label. What an
    editor retypes is an IBAN, an amount to the right of its label, or one line
    of a paragraph, and the page goes on above and below.

    Examples:
        "4 800,00 EUR", drawn last, to the right of "TOTAL TTC :" -> True
        "Atelier Exemple SAS au capital de 10 000,00 EUR", drawn first, last line -> False
    """
    above = [c for c in others if c.base < chunk.base - 2]
    below = [c for c in others if c.base > chunk.base + 2]
    if not above or not below:
        return False
    if re.search(IBAN, chunk.text):
        return True
    if not re.search(r"[A-Za-z]{4}", chunk.text):
        return any(abs(c.base - chunk.base) <= 2 and c.left < chunk.left and re.search(r"[A-Za-z]{3}", c.text) for c in others)
    return all(any(abs(c.left - chunk.left) <= 1 and abs(c.base - chunk.base) < 2 * chunk.size and abs(c.size - chunk.size) < 0.1
                   for c in side) for side in (above, below))


def check_order(doc: fitz.Document) -> Flag | None:
    """kind "order": a page written from top to bottom, but for one value.

    An editor that cannot change a text in place deletes it and writes the new
    one at the end of the page (or before everything else). Only an amount or
    an IBAN alone counts: many programs write a logo, a page number or a whole
    table row out of turn.

    Example:
        30 texts going down the page, and "IBAN : FR76 ..." of the middle written last
    """
    if from_a_web_page(doc):
        return None
    for page in upright_pages(doc):
        chunks = read_chunks(page)
        if len(chunks) < MIN_CHUNKS or _downwards(chunks):
            continue
        for chunk, others in ((chunks[-1], chunks[:-1]), (chunks[0], chunks[1:])):
            value = VALUE.search(chunk.text)
            other_numbers = re.findall(r"\d+(?:[.,]\d+)*", VALUE.sub("", chunk.text))
            if value and len(other_numbers) <= 1 and _downwards(others) and _replaces_a_value(chunk, others):
                return finding(CODE, "order", value[0], page.number)
    return None


def _joined(piece: list[Chunk]) -> str:
    """The text of a line drawn in several pieces, with the blanks the reader sees."""
    text = piece[0].text
    for before, after in zip(piece, piece[1:]):
        text += (" " if after.left - before.right > 0.15 * after.size else "") + after.text
    return text


def check_pieces(doc: fitz.Document) -> Flag | None:
    """kind "pieces": each line is drawn in one go, but for the IBAN, in several.

    One piece per group of four is a way to print an IBAN: only uneven pieces count.

    Example:
        29 lines in one piece, and "IBAN : " + "FR76 3000 " + "4028 " + "3700 ..."
    """
    for page in upright_pages(doc):
        lines = defaultdict(list)
        for chunk in read_chunks(page):
            lines[round(chunk.base)].append(chunk)
        counts, cut_iban = [], None
        for line in lines.values():
            pieces = [[]]
            for chunk in sorted(line, key=lambda c: c.left):
                last = pieces[-1][-1] if pieces[-1] else None
                if last and (chunk.left - last.right > 0.35 * chunk.size or chunk.font != last.font):
                    pieces.append([])          # another column, or a word in bold
                pieces[-1].append(chunk)
            for piece in pieces:
                counts.append(len(piece))
                found = re.search(IBAN, _joined(piece))
                if found and len(piece) >= 3 and any(len(re.sub(r"\D", "", chunk.text)) > 4 for chunk in piece):
                    cut_iban = found[0]
        if cut_iban and len(counts) >= MIN_CHUNKS and counts.count(1) >= 0.9 * len(counts):
            return finding(CODE, "pieces", cut_iban, page.number)
    return None


CHECKS = (check_order, check_pieces)
