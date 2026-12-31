"""
Layout module: a value written apart from the rest of its page.

A program lays a whole page out in one go. What is typed or changed afterwards
does not follow: the new IBAN is written last, the black of the total is not
quite the same, one amount has a letter spacing of its own, one name a font the
file does not hold. Or what it replaced leaves its letters behind.

A finding is not proof of a forgery: it caps the band at REVIEW
(scoring.CONTRADICTION_CODES), never lower.
"""

from src.models import ModuleResult
from src.modules.layout import drawing_order, ink, leftover_letters, typeface
from src.modules.shared.run_checks import run_checks

_CHECKS = (*drawing_order.CHECKS, *ink.CHECKS, *typeface.CHECKS, *leftover_letters.CHECKS)


def analyze_layout(pdf_data) -> ModuleResult:
    """Run every layout check on a PDF file. Never raises.

    Example:
        A page written from top to bottom whose IBAN, in the middle, is drawn last
        -> ModuleResult("layout", flags=[LAYOUT_VALUE_APART], score=70)
    """
    return run_checks("layout", _CHECKS, pdf_data)
