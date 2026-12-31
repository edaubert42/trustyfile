"""
The guides, as plain data: one module per guide, holding both languages
(those for businesses in `business/`).

`GUIDES[lang]` keeps the order of `_PAGES`.
"""

from src.site.content import Guide
from src.site.guides import (
    bank_statement,
    employment_contract,
    how_it_works,
    id_card,
    modified_pdf,
    pay_slip,
    payment_proof,
    pdf_signature,
    proof_of_address,
    rent_receipt,
    rental_application,
    tax_notice,
    two_d_doc,
)
from src.site.guides.business import (
    factur_x,
    fake_iban,
    insurance_certificate,
    kbis,
    supplier_fraud,
    tampered_invoice,
    urssaf,
)

# The order of the pages on the hub and in the sitemap.
_PAGES = (
    rental_application,
    tampered_invoice,
    factur_x,
    proof_of_address,
    rent_receipt,
    employment_contract,
    modified_pdf,
    two_d_doc,
    pdf_signature,
    pay_slip,
    bank_statement,
    payment_proof,
    id_card,
    fake_iban,
    supplier_fraud,
    kbis,
    tax_notice,
    urssaf,
    insurance_certificate,
    how_it_works,
)

GUIDES: dict[str, list[Guide]] = {
    "fr": [page.FR for page in _PAGES],
    "en": [page.EN for page in _PAGES],
}
