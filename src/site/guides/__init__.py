"""
The guides, as plain data: one module per guide, holding both languages.

`GUIDES[lang]` keeps the order of `_PAGES`.
"""

from src.site.content import Guide
from src.site.guides import (
    bank_statement,
    fake_iban,
    how_it_works,
    id_card,
    kbis,
    modified_pdf,
    pay_slip,
    payment_proof,
    proof_of_address,
    rental_application,
    supplier_fraud,
    tampered_invoice,
    tax_notice,
    two_d_doc,
    urssaf,
)

# The order of the pages on the hub and in the sitemap.
_PAGES = (
    rental_application,
    tampered_invoice,
    proof_of_address,
    modified_pdf,
    two_d_doc,
    pay_slip,
    bank_statement,
    payment_proof,
    id_card,
    fake_iban,
    supplier_fraud,
    kbis,
    tax_notice,
    urssaf,
    how_it_works,
)

GUIDES: dict[str, list[Guide]] = {
    "fr": [page.FR for page in _PAGES],
    "en": [page.EN for page in _PAGES],
}
