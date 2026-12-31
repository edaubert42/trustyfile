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

A file that needs a password to open and a signature held by an attached PDF are not
looked at.
"""

import logging
import re

import fitz

from src.models import Flag
from src.modules.shared.pdf_objects import reachable, read_objects, references

logger = logging.getLogger(__name__)

_SIGNATURE_FIELD_RE = re.compile(r"/FT\s*/Sig\b")
_RANGE_RE = re.compile(r"/ByteRange\s*\[([\d\s]*)\]")
# A signature value is DER: a sequence (30), or a string of bytes (04) for the oldest kind.
_VALUE_RE = re.compile(r"/Contents\s*<\s*(?:30|04)")
# Adobe signs a form so that its free reader can fill it in: nobody signed the document.
_USAGE_RIGHTS_RE = re.compile(r"/TransformMethod\s*/UR|/UR3?\s*<<")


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


def _is_signature_field(doc: fitz.Document, objects: list[str], xref: int) -> bool:
    """A field of type /Sig, said by itself or, for one holding a value, by a parent.

    Example:
        "<</Parent 7 0 R/V 9 0 R>>", object 7 being "<</FT/Sig/Kids[...]>>" -> True
    """
    if _SIGNATURE_FIELD_RE.search(objects[xref]):
        return True
    if "/V" not in objects[xref]:
        return False
    for _ in range(32):  # bounded: a file can make its parents go round
        if "/FT" in objects[xref]:
            return bool(_SIGNATURE_FIELD_RE.search(objects[xref]))
        kind, parent = doc.xref_get_key(xref, "Parent")
        if kind != "xref" or int(parent.split()[0]) >= len(objects):
            return False
        xref = int(parent.split()[0])
    return False


def _holds_value(doc: fitz.Document, objects: list[str], xref: int, values: set[int]) -> bool:
    """The object has a signature as its /V: a field uses it, whatever its type says.

    /Perms also leads to a signature, but it is no field: it does not count.
    """
    if "/V" not in objects[xref]:
        return False
    kind, value = doc.xref_get_key(xref, "V")
    if kind == "xref":
        return int(value.split()[0]) in values
    return bool(_RANGE_RE.search(value))


def find_removed_signature(doc: fitz.Document) -> str | None:
    """What shows that a signature was removed, or is empty, or None.

    Returns:
        "emptied" (erased, or not signed yet: the file does not say which), or
        what is left of a removed signature: "value", "certificates",
        "permissions" or "form".
    """
    objects = read_objects(doc)
    reached = reachable(objects, doc.xref_object(-1, compressed=True))

    fields = [xref for xref in reached if _is_signature_field(doc, objects, xref)]
    filled = {}  # each value once: many fields can share a large one
    for xref in fields:
        kind, value = doc.xref_get_key(xref, "V")
        if kind == "xref":
            number = int(value.split()[0])
            filled[number] = objects[number] if number < len(objects) else ""
        elif kind != "null":
            filled[xref] = value
    if any(_is_emptied(value) for value in filled.values()):
        return "emptied"
    values = {xref for xref, body in enumerate(objects) if _RANGE_RE.search(body)}
    if filled or any(_holds_value(doc, objects, xref, values) for xref in reached):
        return None
    if any(not _gives_usage_rights(objects, xref) for xref in values):
        return "value"
    if values & reached:  # usage rights in use
        return None

    catalog = doc.pdf_catalog()
    if doc.xref_get_key(catalog, "DSS")[0] != "null":
        return "certificates"
    if doc.xref_get_key(catalog, "Perms/DocMDP")[0] != "null":
        return "permissions"
    # 1: there is a field to sign. 3: and a signature that a full save would break.
    kind, flags = doc.xref_get_key(catalog, "AcroForm/SigFlags")
    if kind == "xref":
        flags = objects[int(flags.split()[0])]
    return "form" if flags.strip() == "3" and not fields else None


def _gives_usage_rights(objects: list[str], xref: int) -> bool:
    """The signature only lets a free reader fill the form in."""
    parts = [objects[xref], *(objects[n] for n in references(objects[xref]) if n < len(objects))]
    return any(_USAGE_RIGHTS_RE.search(part) for part in parts)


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
        message="The digital signature is empty: it signs nothing" if trace == "emptied"
                else "The digital signature was removed, and the file still holds traces of it",
        details={"trace": trace},
    )]
