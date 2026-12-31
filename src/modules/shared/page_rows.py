"""The rows of a page as a reader sees them, and the amounts they hold.

Payslips, statements and invoices are tables: a label in one column, its amount
in another. PyMuPDF gives each cell apart; here the row is put back together.
"""
import logging
import re
import unicodedata
from typing import NamedTuple

import fitz

from src.modules.shared.span_conflict import norm

logger = logging.getLogger(__name__)

# French-format money amount: "2 400,00", "2.400,00", "2'400,00", "168,00", "-168,00".
# Thousands groups need exactly three digits, so two amounts separated by
# spaces ("2 612,35   112,33") are read as two values, not one.
# A comma may follow: "base 2 612,35, taux 7,00 %".
# Four groups at most: a hostile row " 000 000 000..." is slow to search without a bound.
_AMOUNT_RE = re.compile(
    r"(?<![\d.,])(-?)(\d{1,3}(?:[   .'’]\d{3}){1,4}|\d+),(\d{2})(?!,?\d)"
)

# A percentage ("7,00 %", "4.3%"). Removed from a line before reading amounts,
# otherwise "7,00 %" would be read as 7.00 euros.
PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")

ROW_Y_TOL = 3.0  # pt; how far apart two words' vertical centres may be and still share a row


def visual_rows(words: list[tuple]) -> list[dict]:
    """Group a page's words into visual rows by vertical position.

    Why not PyMuPDF's own (block_no, line_no)? Because retyped text is a NEW
    text object: PyMuPDF puts it in a new block, so "Total TTC : 4 200,00 EUR"
    is split into an old block ("Total TTC :") and a new one ("4 200,00 EUR")
    even though a reader sees one line. Grouping by y keeps it one row in both
    revisions, which is what makes the two revisions comparable.

    Args:
        words: `page.get_text("words")` tuples (x0, y0, x1, y1, text, ...).

    Returns:
        Rows top to bottom, each `{"cy": float, "words": [...], "toks": [...]}`;
        words sorted left to right, `toks` their norm()-ed texts. Rows whose
        words all normalise to "" (stray punctuation) are dropped.

    Example:
        Words "Total"(y=290) "TTC"(y=290) "4"(y=289.5) "IBAN"(y=320) give two
        rows: ["total", "ttc", "4"] and ["iban"].
    """
    rows: list[dict] = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0])):
        cy = (w[1] + w[3]) / 2.0
        if rows and abs(cy - rows[-1]["cy"]) <= ROW_Y_TOL:
            rows[-1]["words"].append(w)       # same row (anchored on its first word)
        else:
            rows.append({"cy": cy, "words": [w]})
    for row in rows:
        row["words"].sort(key=lambda w: w[0])
        row["toks"] = [norm(w[4]) for w in row["words"]]
    return [r for r in rows if any(r["toks"])]


def normalize(text: str) -> str:
    """Lower-case and strip accents, so labels match whatever the font encoded.

    Example:
        >>> normalize("Net à payer avant impôt")
        'net a payer avant impot'
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_accents.replace("’", "'")


def line_amounts(line: str) -> list[float]:
    """Money amounts on one line, percentages excluded.

    Example:
        >>> line_amounts("Impôt prélevé à la source  2 612,35  4,30 %  112,33")
        [2612.35, 112.33]
    """
    without_percent = PERCENT_RE.sub(" ", line)
    amounts = []
    for match in _AMOUNT_RE.finditer(without_percent):
        sign, units, cents = match.groups()
        digits = re.sub(r"[   .'’]", "", units)
        value = float(f"{digits}.{cents}")
        amounts.append(-value if sign else value)
    return amounts


def line_percents(line: str) -> list[float]:
    """Percentages on one line, as numbers ("4,30 %" -> 4.3)."""
    return [float(m.group(1).replace(",", ".")) for m in PERCENT_RE.finditer(line)]


class Cell(NamedTuple):
    """What one column prints on a row, and where: `left` and `right` in points."""
    text: str
    left: float
    right: float


def _cells(words: list[tuple]) -> list[list[tuple]]:
    """The words of a row grouped by column: a gap wider than a space starts a new cell."""
    cells = [[words[0]]]
    for previous, word in zip(words, words[1:]):
        # An ordinary space is ~0.25-0.3 em; a column gap is wider.
        if word[0] - previous[2] > 0.5 * max(word[3] - word[1], 1.0):
            cells.append([])
        cells[-1].append(word)
    return cells


def _cumul_column(cells: list[list[tuple]]) -> tuple[float, float] | None:
    """Where the columns "Mois" and "Cumul annuel" start, when the row is such a header."""
    if len(cells) < 2:
        return None
    month, year = (normalize(" ".join(word[4] for word in cell)) for cell in cells[-2:])
    return (cells[-2][0][0], cells[-1][0][0]) if month == "mois" and year in ("cumul", "cumul annuel") else None


def _without_cumul(cells: list[list[tuple]], columns: tuple[float, float]) -> list[list[tuple]]:
    """The row without its amount of the year so far.

    Only when both columns are filled: an amount below "Mois", another one below
    "Cumul". A row with a single amount, or with a base and an amount, is whole.
    """
    month, year = columns
    texts = [" ".join(word[4] for word in cell) for cell in cells[-2:]]
    amounts = [line_amounts(text) or line_amounts(text.replace(".", ",")) for text in texts]    # "1 234.56" too
    ends = [cell[-1][2] for cell in cells[-2:]]
    if len(cells) > 2 and all(amounts) and month < ends[0] <= year < ends[1]:
        return cells[:-1]
    return cells


def page_cells(page: fitz.Page, month_only: bool = False) -> list[list[Cell]]:
    """The cells of each visual row of one page, top to bottom (see visual_pages)."""
    rows, columns = [], None
    # Bold imitated by printing a word twice at the same place: "Net Net payé payé".
    words = list({word[:5]: word for word in page.get_text("words")}.values())
    for row in visual_rows(words):
        cells = _cells(row["words"])
        if month_only:
            columns = _cumul_column(cells) or columns
            cells = _without_cumul(cells, columns) if columns else cells
        rows.append([Cell(" ".join(word[4] for word in cell), cell[0][0], cell[-1][2]) for cell in cells])
    return rows


def row_text(cells: list[Cell]) -> str:
    """A row as one string, three spaces between its columns."""
    return "   ".join(cell.text for cell in cells)


def page_lines(page: fitz.Page, month_only: bool = False) -> list[str]:
    """The visual rows of one page, top to bottom (see visual_pages)."""
    return [row_text(cells) for cells in page_cells(page, month_only)]


def visual_lines(file_path: str, month_only: bool = False) -> list[str] | None:
    """The visual rows of the whole file, page after page (see visual_pages)."""
    pages = visual_pages(file_path, month_only)
    return None if pages is None else [line for page in pages for line in page]


def visual_pages(file_path: str, month_only: bool = False) -> list[list[str]] | None:
    """The PDF's text as a reader sees it: for each page, one string per visual row.

    Payroll software lays a payslip out as a table: label in one column,
    base / rate / amount in others. PyMuPDF's plain text emits each cell on
    its own line, so "Net payé" and its amount end up on different lines
    and nothing could be checked. Grouping words by vertical position puts
    the row back together.

    Words separated by a column gap are joined with three spaces, words
    separated by an ordinary space with one: the thousands separator in
    _AMOUNT_RE accepts a single space only, so two columns ("35" | "100,00")
    can never be glued into one amount ("35 100,00").

    Args:
        file_path: Path to the PDF.
        month_only: Leave out the column of the year so far, below a header
            "Rubrique | Mois | Cumul annuel" ("Net payé   2 217,14   6 651,42").

    Returns:
        The rows of each page, top to bottom, or None if the file cannot
        be opened (the caller then falls back to the plain text).

    Example:
        Cells "Net payé en euros" (x=40) and "2 217,14" (x=480) on the same
        baseline give the row "Net payé en euros   2 217,14".
    """
    try:
        doc = fitz.open(file_path)
    except Exception:
        return None
    try:
        return [page_lines(page, month_only) for page in doc]
    except Exception as exc:
        logger.debug("page rows: visual rows failed: %s", exc)
        return None
    finally:
        doc.close()
