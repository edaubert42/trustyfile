"""
Coherence module: the document contradicts itself.

A number carries its own proof, the account is printed as an IBAN and as a RIB,
the BIC names the bank, a list makes its total, a price times a quantity makes
an amount, nothing on the page is younger than the page, and its dates are in the
calendar. Whoever changes one
of them forgets the others. These checks need no trace of the edit in the file:
they also work after a full rewrite, or on a page typed again from nothing.

A finding is not proof of a forgery, the issuer may have made the mistake: it
caps the band at REVIEW (scoring.CONTRADICTION_CODES), never lower.
"""

from src.models import ModuleResult
from src.modules.coherence import (
    balances, bank_details, calendar_days, card_statement, identifiers, legal_dates, lists, products,
)
from src.modules.coherence.sheet import read_sheet
from src.modules.shared.run_checks import run_checks

_CHECKS = (*bank_details.CHECKS, *identifiers.CHECKS, *lists.CHECKS, *balances.CHECKS, *card_statement.CHECKS,
           *products.CHECKS, *legal_dates.CHECKS, *calendar_days.CHECKS)


def analyze_coherence(pdf_data) -> ModuleResult:
    """Run every coherence check on a PDF file. Never raises.

    Example:
        An IBAN at BNP Paribas next to "BIC : AGRIFRPP", the code of another bank
        -> ModuleResult("coherence", flags=[COHERENCE_BANK_DETAILS], score=70)
    """
    return run_checks("coherence", _CHECKS, pdf_data, read=read_sheet)
