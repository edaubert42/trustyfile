"""
A signature removed or emptied: what it leaves in the file (issue #199).

A signature locks a document. Whoever edits a signed PDF has to get rid of it,
and an editor that only drops the signature leaves its surroundings behind:

    /SigFlags 3      the form still says "this file is signed", with no field to sign
    /DSS             the certificates kept to check a signature later on
    /Perms /DocMDP   what the signer allowed to change
    /ByteRange       a signature value that no field uses any more

Another way is to keep the signature and empty it: no signed range, or zeros in
the place of the value. A reader then shows "signature unreadable", not "modified".

Not proof: a tool that rewrites a file (compression, merge) can lose its
signature honestly, and a document sent before it was signed holds an empty one.

An encrypted file and a signature held by an attached PDF are not looked at.
"""

import logging
import re

import fitz

from src.models import Flag

logger = logging.getLogger(__name__)

_SIGNATURE_FIELD_RE = re.compile(r"/FT\s*/Sig\b")
# Bounded: a signature is one run of thousands of digits, read again from each one.
_REF_RE = re.compile(r"(?<!\d)(\d{1,8}) \d{1,5} R\b")
_RANGE_RE = re.compile(r"/ByteRange\s*\[([\d\s]*)\]")
# A signature value is DER: a sequence (30), or a string of bytes (04) for the oldest kind.
_VALUE_RE = re.compile(r"/Contents\s*<\s*(?:30|04)")


def _is_emptied(value: str) -> bool:
    """The signature signs nothing, or its value is not one.

    Args:
        value: source of the signature dictionary.

    Example:
        >>> _is_emptied("<</Type/Sig/ByteRange[0 840 960 240]/Contents<308006>>>")
        False
        >>> _is_emptied("<</Type/Sig/ByteRange[0 840 960 240]/Contents<000000>>>")
        True
    """
    signed = _RANGE_RE.search(value)
    return not signed or not any(int(n) for n in signed[1].split()) or not _VALUE_RE.search(value)


def find_removed_signature(doc: fitz.Document) -> str | None:
    """What shows that the file was signed and no longer is, or None.

    Returns:
        "emptied", or what is left of a removed signature: "value",
        "certificates", "permissions" or "form".
    """
    objects = [""]
    for xref in range(1, doc.xref_length()):
        try:
            objects.append(doc.xref_object(xref, compressed=True))
        except Exception:  # a broken object says nothing
            objects.append("")

    fields = [xref for xref, body in enumerate(objects) if _SIGNATURE_FIELD_RE.search(body)]
    filled = []
    for xref in fields:
        kind, value = doc.xref_get_key(xref, "V")
        if kind == "xref":
            value = objects[int(value.split()[0])]
        if kind != "null":
            filled.append(value)
    if any(_is_emptied(value) for value in filled):
        return "emptied"
    if filled:
        return None

    # The trailer leads to the catalog, which can hold a signature itself.
    sources = [*objects, doc.xref_object(-1, compressed=True)]
    used = {int(number) for body in sources for number in _REF_RE.findall(body)}
    values = [xref for xref, body in enumerate(objects) if _RANGE_RE.search(body)]
    if any(xref in used for xref in values):
        return None  # a signature this module does not know how to read
    if values:
        return "value"
    catalog = doc.pdf_catalog()
    if doc.xref_get_key(catalog, "DSS")[0] != "null":
        return "certificates"
    if doc.xref_get_key(catalog, "Perms/DocMDP")[0] != "null":
        return "permissions"
    # A form with a field still to be signed may carry the same flags.
    if not fields and doc.xref_get_key(catalog, "AcroForm/SigFlags")[1] not in ("null", "0"):
        return "form"
    return None


def check_removed_signature(pdf_path: str) -> list[Flag]:
    """STRUCT_SIGNATURE_REMOVED, critical, when a signature was removed or emptied.

    The caller checks that no signature of the file could be verified.
    """
    try:
        with fitz.open(pdf_path) as doc:
            trace = None if doc.needs_pass or not doc.is_pdf else find_removed_signature(doc)
    except Exception as error:
        logger.error(f"Error looking for a removed signature: {error}")
        return []
    if trace is None:
        return []
    return [Flag(
        severity="critical",
        code="STRUCT_SIGNATURE_REMOVED",
        message="The digital signature was emptied" if trace == "emptied"
                else "The digital signature was removed, and the file still holds traces of it",
        details={"trace": trace},
    )]
