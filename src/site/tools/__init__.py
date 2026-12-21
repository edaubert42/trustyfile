"""
The checker tools, as plain data: one module per tool, holding both languages.

`TOOLS[lang]` keeps the order of `_PAGES`.
"""

from src.site.content import Tool
from src.site.tools import (
    iban,
    mrz,
    rib_key,
    siren,
    siret,
    social_security_number,
    vat_number,
)

# The order of the pages on the hub and in the sitemap.
_PAGES = (
    iban,
    rib_key,
    siret,
    siren,
    vat_number,
    social_security_number,
    mrz,
)

TOOLS: dict[str, list[Tool]] = {
    "fr": [page.FR for page in _PAGES],
    "en": [page.EN for page in _PAGES],
}
