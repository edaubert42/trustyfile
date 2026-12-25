"""The document types and fields of the ANTS specification (src/data/twod_doc_fields.json)."""


import json
from pathlib import Path

from src.modules.twod_doc.model import TwoDocHeader


# What the ANTS specification says of each document type and each field: names in
# French (the official ones) and English, longest length, format and theme of a field.
_SPECIFICATION = json.loads(
    (Path(__file__).resolve().parent.parent.parent / "data" / "twod_doc_fields.json").read_text(encoding="utf-8"))
DOCUMENT_TYPES: dict[str, dict[str, str]] = _SPECIFICATION["types"]
FIELDS: dict[str, dict] = _SPECIFICATION["fields"]


def document_type_name(header: TwoDocHeader, lang: str = "fr") -> str:
    """
    The name of the type of document a 2D-Doc belongs to.

    Types are numbered per perimeter. Only perimeter "01" is described in our
    table; versions 01 and 02 of the format have no other.

    Example:
        >>> document_type_name(parse_header("DC04FR0000011E471E470601FR"), "en")
        'Payslip'
        >>> document_type_name(parse_header("DC04FR0000011E471E47ZZ01FR"))
        'Document de type ZZ'
    """
    code = header.document_type
    known = DOCUMENT_TYPES.get(code) if header.perimeter in (None, "01") else None
    return known[lang] if known else {"fr": "Document de type {}", "en": "Document of type {}"}[lang].format(code)
