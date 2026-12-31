"""
The papers known by a heading, a layout or a number, since they print the words of others.
"""

import re

# A line that names the paper and its number: "FACTURE N° FA-2026-7", "Invoice no. 12"
_INVOICE_HEADING = re.compile(r"^[^\S\n]*(?:facture|invoice|rechnung|factura)\s*(?:n[°ºo]\.?|no\.?|nr\.?|#)\s*:?\s*[\w/-]*\d",
                              re.I | re.M)
# A line that is the heading of a paper too short to hold three keywords
_ATTESTATION_HEADING = re.compile(
    r"^[^\S\n]*(?:quittance de loyer|attestation d['’]assurance)[^.\n]{0,40}$",
    re.I | re.M)
# A bank statement has two of these: its name on a line of its own, debits and credits side by side,
# the balance before and after them. Its fees with VAT, its IBAN and the registration of the bank are
# the words of an invoice, and often more of them.
_STATEMENT_HEADING = re.compile(r"^[^\S\n]*(?:votre |vos )?(?:releves?|extraits?)\s+(?:-\s+)?(?:(?:mensuel|bancaire|detaille|n[°ºo]\s*\d+)\s+)?"
                                r"(?:de |des |du |d')?(?:vos |votre )?(?:comptes?|operations|mouvements)\b", re.M)
_DEBIT_AND_CREDIT = re.compile(r"\bdebit(?:\s+\S+){0,2}\s+credit\b(?!\s+card)")
_BALANCE = re.compile(r"\b(?:ancien|nouveau)\s+solde\b|\bsolde\s+(?:crediteur|debiteur|precedent|initial|final|au\s+\d)"
                      r"|\b(?:opening|closing|beginning|ending)\s+balance\b")
# An attestation has a line of its own that names it, wherever the address pushes it, and someone who
# states something ("certifie", not "entreprise certifiée"). The SIRET, the VAT number and the amounts
# at its foot are those of an invoice.
_ATTESTATION_LINE = re.compile(r"^[^\S\n]*attestation\b[^.\n]{0,60}$", re.M)
_STATES = re.compile(r"\b(?:atteste|certifie|soussigné)", re.I)
# With _INVOICE_HEADING, enough words of an invoice to stop comparing with the other types
INVOICE_FOR_SURE = 7


def _is_statement(first_page: str, text: str) -> bool:
    """True when a document is laid out like the statement of an account (texts from `_plain`).

    Examples:
        >>> page = "releve de compte\\nsolde precedent 120,00\\ntva 20%\\nnouveau solde 87,50"
        >>> _is_statement(page, page)
        True
        >>> page = "facture n° 7\\nsolde precedent 120,00\\ntotal ttc 87,50"
        >>> _is_statement(page, page)
        False
    """
    signals = (_STATEMENT_HEADING.search(first_page), _DEBIT_AND_CREDIT.search(text), len(_BALANCE.findall(text)) > 1)
    return sum(map(bool, signals)) > 1


# VAT, HT, amounts in euros, a SIRET and a company form describe any
# commercial paper. A price grid carries all of them and became an invoice
# (TotalEnergies tariff sheet, 2026-11-12). What an invoice has and a price
# grid does not is its own identity: the word naming it, or a document
# number. Without one, "invoice" falls back to "unknown".
#
# Measured on the labelled corpus: every one of the ~170 invoices contains
# one of the words. The reference form catches the restaurant invoice that
# never says "facture" ("FC A21012026").
_INVOICE_WORD = re.compile(
    r"(?<!\w)(?:factur[ea]|invoice|rechnung|receipt|reçu|recibo|quittung"
    r"|ticket de caisse|note d'honoraires|devis|quote|bon de commande"
    r"|purchase order|avoir\s*(?:n°|no\b|num)"
    r"|bill of lading|connaissement|lettre de voiture)"
)
# A short invoice prefix followed by a number: "FC A21012026", "FA-2025-0084",
# "INV-10442", "Bill 2026-118", "Fac. n° 12345"
_INVOICE_REFERENCE = re.compile(
    r"(?<!\w)(?:fc|fa|fac|inv|bill)\s*(?:n°|no\.?|nr\.?|#)?\s*[:.]?\s*"
    r"[a-z]{0,3}[-/.]?\d[\d\-/.]{2,}"
)


def _has_invoice_identity(text: str) -> bool:
    """True when the text names itself as an invoice or carries an invoice number.

    Args:
        text: Lowercased full text of the document.

    Examples:
        >>> _has_invoice_identity("fc a21012026 repas de groupe tva 10%")
        True
        >>> _has_invoice_identity("grille tarifaire prix ht tva 20% abonnement")
        False
    """
    return bool(_INVOICE_WORD.search(text) or _INVOICE_REFERENCE.search(text))
