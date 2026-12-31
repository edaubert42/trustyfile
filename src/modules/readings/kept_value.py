"""A value the file keeps in a layer switched off, and that the page prints otherwise.

Whoever replaces an amount by hiding the old one leaves it in the file. There
are many ways to hide a layer (its state, a rule, a language, print only): the
file is read again with every layer switched on, and compared with the page.

Not read here: the blocks (form XObjects) that no page draws. A comment that
was deleted, or a page taken out of a longer file, leaves some, honestly.
"""

import re

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.iban import validate_iban_checksum
from src.modules.layout.chunks import IBAN
from src.modules.readings.seen_value import CODE, MONEY, plain
from src.modules.shared.run_checks import finding

MAX_PAGES = 20
MAX_LINE = 300          # characters read in a line
MAX_OTHER_VALUES = 3    # a layer with more of them is another edition: a price list, a plan with its dimensions
SHORT = 12              # words: a layer that holds a value and hardly more

_VALUE = re.compile(f"{IBAN}|{MONEY.pattern}")


def _values(lines: list[str]) -> list[tuple[str, str]]:
    """Each value with its label: the words of its line, else the line before.

    Example:
        >>> _values(["Versé sur le compte :", "80,00", "Total TTC 90,00"])
        [('80,00', 'versésurlecompte'), ('90,00', 'totalttc')]
    """
    found, above = [], ""
    for line in (line[:MAX_LINE] for line in lines):
        label = re.sub(r"[\W\d_]", "", _VALUE.sub("", line)).lower() or above
        found += [(match[0], label) for match in _VALUE.finditer(line)]
        above = label
    return found


def _other_value(hidden: list[str], shown: list[str]) -> str | None:
    """A value of the hidden lines, that the page prints otherwise.

    An amount counts under a label the page has too, or when the layer holds
    hardly more than it: that is the old amount itself.

    Examples:
        >>> _other_value(["Total TTC 80,00"], ["Facture", "Total TTC 90,00"])
        '80,00'
        >>> _other_value(["Tarif revendeur", "Chaise 1,00", "Table 2,00", "Banc 3,00", "Lit 4,00"], ["Chaise 9,00"]) is None
        True
    """
    printed = _values(shown)
    known = {plain(value) for value, _ in printed}
    labels = {label for _, label in printed if len(label) > 3}
    others = [(value, label) for value, label in _values(hidden) if plain(value) not in known]
    if not printed or len({value for value, _ in others}) > MAX_OTHER_VALUES:
        return None
    short = sum(len(line.split()) for line in hidden) <= SHORT
    return next((value for value, label in others if short or label in labels
                 or value[0].isalpha() and validate_iban_checksum(plain(value))), None)     # one amount in 97 passes too


def _lines(doc: fitz.Document) -> list[str]:
    return [line for page in doc for line in page.get_text().splitlines()]


def check_kept_value(doc: fitz.Document) -> Flag | None:
    """A layer switched off holds another value than the page.

    Example:
        "Net à payer 900,00" on the page, "Net à payer 700,00" in a hidden layer
        -> Flag(kind="kept", found="700,00")
    """
    if len(doc) > MAX_PAGES or doc.needs_pass or doc.xref_get_key(doc.pdf_catalog(), "OCProperties")[0] == "null":
        return None
    with fitz.open(doc.name) as copy:
        copy.xref_set_key(copy.pdf_catalog(), "OCProperties", "null")       # without this list, every layer is drawn
        with fitz.open("pdf", copy.tobytes()) as whole:
            shown, everything = _lines(doc), _lines(whole)
    on_the_page = set(shown)
    hidden = [line for line in everything if line not in on_the_page]
    value = _other_value(hidden, shown)
    return finding(CODE, "kept", value) if value else None


CHECKS = (check_kept_value,)
