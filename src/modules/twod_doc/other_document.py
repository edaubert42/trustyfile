"""
A 2D-Doc issued for another kind of document than the page it is on.

The header of a 2D-Doc names the kind of document it was issued for. A forged
tax notice carried the code of an energy bill: a real code, copied to look
official. Only a page that names itself at its top is compared, and only with
the kinds that no issuer mixes.
"""

from src.document_type import named_type
from src.document_type.titles import TITLES
from src.models import Flag

CODE = "TWOD_DOC_OTHER_DOCUMENT"

# Type in the header (names: src/data/twod_doc_fields.json) -> kind of page it is
# issued for. The types left out say nothing against a page: "00" is any proof of
# address, "03" a supplier's bank details on its invoice, "B4" a translation.
ISSUED_FOR: dict[str, str] = {
    "01": "invoice", "09": "invoice",
    "02": "tax_document", "04": "tax_document", "18": "tax_document",
    "24": "tax_document", "27": "tax_document", "28": "tax_document",
    "06": "payslip",
    "11": "bank_statement",
}

# Some bills are called "relevé de compte", some statements are worth an invoice.
_MIXED = {"invoice", "bank_statement"}


def check_other_document(code_types: list[str], page: str) -> list[Flag]:
    """TWOD_DOC_OTHER_DOCUMENT when a code of the page belongs to another kind of document.

    Silent when the page also names the kind of the code: two documents printed
    on one sheet.

    Args:
        code_types: Types in the headers of the 2D-Docs read on the page.
        page: Text of that page.

    Example:
        >>> notice = "Avis d'impôt 2025 Impôt sur le revenu Revenu fiscal de référence"
        >>> [f.details["kind"] for f in check_other_document(["01"], notice)]
        ['invoice']
        >>> check_other_document(["04"], notice)
        []
    """
    page_kind = named_type(page)
    issued_for = {code_type: ISSUED_FOR[code_type] for code_type in code_types if code_type in ISSUED_FOR}
    if page_kind not in ISSUED_FOR.values() or page_kind in issued_for.values():
        return []
    text = " ".join(page.split()).lower().replace("’", "'")
    for code_type, kind in issued_for.items():
        if {page_kind, kind} == _MIXED or any(title in text for title in TITLES[kind]):
            continue
        return [Flag(
            severity="high",        # soft: alone it asks for a check (scoring.CONTRADICTION_CODES)
            code=CODE,
            message=f"The 2D-Doc barcode was issued for another kind of document ({kind}) than the page ({page_kind})",
            details={"kind": kind, "page_kind": page_kind, "code_type": code_type},
        )]
    return []
