"""
The checker tools, as plain data: one module per tool, holding both languages.

`TOOLS[lang]` keeps the order of `_PAGES`.
"""

from src.site.content import Tool
from src.site.tools import (
    iban,
    mrz,
    pdf_metadata,
    rib_key,
    sepa_ics,
    siren,
    siret,
    social_security_number,
    tax_number,
    vat_number,
)

# The order of the pages on the hub and in the sitemap.
_PAGES = (
    iban,
    rib_key,
    sepa_ics,
    siret,
    siren,
    vat_number,
    tax_number,
    social_security_number,
    mrz,
    pdf_metadata,
)

TOOLS: dict[str, list[Tool]] = {
    "fr": [page.FR for page in _PAGES],
    "en": [page.EN for page in _PAGES],
}
