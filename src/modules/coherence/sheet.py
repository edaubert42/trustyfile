"""What every coherence check reads: the text of the document, ready to compare."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

import fitz  # PyMuPDF

from src.modules.payslip import _normalize, page_lines

MAX_PAGES = 50
NEW_PAGE = "\f"                 # no row can be this one: splitlines cuts there
MAX_ROW = 1000                  # characters: no printed row is longer, a hostile file is slow to search


@dataclass(frozen=True)
class Sheet:
    """A document as the checks read it: lower case, without accents.

    Attributes:
        pages: The visual rows of each page, one per line. Columns are
            separated by three spaces: a label and its value are on one row.
    """
    pages: tuple[str, ...]

    @property
    def rows(self) -> list[str]:
        """The rows of the document, a NEW_PAGE before those of each page.

        Example:
            >>> Sheet(("loyer   650,00\\ncharges   85,00", "total   735,00")).rows
            ['\\x0c', 'loyer   650,00', 'charges   85,00', '\\x0c', 'total   735,00']
        """
        return [row for page in self.pages for row in (NEW_PAGE, *page.splitlines())]

    @property
    def flat(self) -> str:
        """All the text on one line, single spaces: a number cut in two is whole again."""
        return " ".join(" ".join(self.pages).split())

    def page_of(self, number: str) -> int | None:
        """The first page that prints this number, whatever its spaces.

        Example:
            >>> Sheet(("facture", "iban fr76 3000")).page_of("FR763000")
            1
        """
        wanted = "".join(number.lower().split())
        return next((i for i, page in enumerate(self.pages) if wanted in "".join(page.split())), None)


def read_sheet(doc: fitz.Document) -> Sheet:
    """Build the Sheet of an open document."""
    return Sheet(tuple("\n".join(_normalize(row[:MAX_ROW]) for row in page_lines(page))
                       for page in doc.pages(0, min(len(doc), MAX_PAGES))))


def sums(amounts: Iterable[int]) -> set[int]:
    """What some of the amounts, added or taken off, can make: 3 choices for each, keep them few.

    Example:
        >>> sorted(sums([500, 20]))
        [-520, -500, -480, -20, 0, 20, 480, 500, 520]
    """
    made = {0}
    for amount in amounts:
        made |= {done + move for done in made for move in (amount, -amount)}
    return made


def placeholder(number: str) -> bool:
    """The number of a template, not a real one: "000 000 000", "30 12 456 789 012", "DE987654321".

    Examples:
        >>> placeholder("DE 123 456 789"), placeholder("DE133456701"), placeholder("276 551 902")
        (True, True, False)
    """
    digits = re.sub(r"\D", "", number)
    return len(set(digits)) <= 2 or any(digits[i:i + 5] in "01234567890 09876543210" for i in range(len(digits) - 4))
