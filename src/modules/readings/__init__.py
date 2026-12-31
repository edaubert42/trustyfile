"""
Readings module: the page shows one value and the file holds another.

Whoever changes an amount has to hide the old one and draw the new one. There
are endless ways to do it (a picture, shapes, letters cut in halves, a layer
switched off), and two ways to read a page: as a person, with the eyes, and as
a program, in the file. When both do not find the same amount or IBAN, the
value did not come with the document.

A finding is not proof of a forgery: it caps the band at REVIEW
(scoring.CONTRADICTION_CODES), never lower.
"""

from src.models import ModuleResult
from src.modules.readings import kept_value, seen_value
from src.modules.shared.run_checks import run_checks

_CHECKS = (*kept_value.CHECKS, *seen_value.CHECKS)


def analyze_readings(pdf_data) -> ModuleResult:
    """Run both checks on a PDF file. Never raises.

    Example:
        A total pasted as a picture, "7 400,00", in a page of text without it
        -> ModuleResult("readings", flags=[READINGS_DIFFER], score=70)
    """
    return run_checks("readings", _CHECKS, pdf_data)
