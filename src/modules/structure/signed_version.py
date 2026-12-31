"""Does a signed PDF still hold the document that was signed?

Servers save a signed file again, or add what checks the signature years later: pyHanko
reports each change it does not know, and half of the public files it reports still hold
the same document. A change after signing is a proof of modification, so it must be one.

A PDF is a graph of objects (catalog -> pages -> page -> text, fonts, images, notes). We
walk the graph of the signed version and the one of the file side by side: they must be
equal but for a few entries that hold no content. Comparing pictures of the pages is not
enough: a note shown on paper only, a script or an attached invoice are not in a picture.
The text about the file (XMP, /Info) is not compared: it is not the document.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

MAX_STEPS = 200_000         # for all the signatures of a file: a hostile one holds thousands of objects

# What checks a signature later, the version of the format, the text about the file.
_NO_CONTENT = {"/Catalog": {"/DSS", "/Extensions", "/Metadata", "/Version"}, "/Pages": {"/ITXT"}}
_STORAGE = {"/Length", "/Filter", "/DecodeParms"}       # how the data of a stream is packed
_BOXES = {"/MediaBox", "/CropBox"}                      # "595" is saved again as "595.00001"
_LISTS = {"/Annots", "/Fields"}                         # where a new signature adds its box


def holds_what_was_signed(reader, signed_revision: int, pdf_path: str, steps: Iterator) -> bool:
    """True when nothing of the document changed since a signature.

    Unsure (damaged file, too many objects), the answer is no.

    Args:
        reader: The pyHanko reader of the file.
        signed_revision: The revision the signature covers.
        pdf_path: The same file.
        steps: One item per object we may still compare, shared by the signatures of the file.
    """
    try:
        with fitz.open(pdf_path) as doc:
            if doc.page_count and doc.is_repaired:      # each viewer repairs its own way: which page is shown?
                return False
        return _same(reader.get_historical_root(signed_revision), reader.root, steps)
    except Exception as exc:
        logger.info("signed version not compared: %s", exc)
        return False


def viewers_read_another_file(signed_revision: int, pdf_path: str, steps: Iterator) -> bool:
    """True when what follows a signature is not read the same way by pyHanko and by viewers.

    Of a key written twice in a dictionary, pyHanko keeps the first value and viewers show
    the last: everything pyHanko compares is then the signed page, not the one on screen.

    Example:
        a page written again with /Contents 4 0 R ... /Contents 12 0 R -> True
        a trailer with /Root 1 0 R ... /Root 14 0 R -> True

    Args:
        signed_revision: The revision the signature covers. What it holds was signed.
        pdf_path: The signed file.
        steps: One item per object we may still read, shared by the signatures of the file.
    """
    from pyhanko.pdf_utils.reader import PdfFileReader

    with open(pdf_path, "rb") as fh, fitz.open(pdf_path) as doc:
        reader = PdfFileReader(fh, strict=False)       # a new one: objects already read are cached
        if reader.root_ref.idnum != doc.pdf_catalog():
            return True
        reader.strict = True        # only now: many honest files are not strict in their xref tables
        for revision in range(signed_revision + 1, reader.xrefs.total_revisions):
            for ref in reader.xrefs.explicit_refs_in_revision(revision):
                if next(steps, None) is None:
                    return True
                try:
                    reader.get_object(ref)
                except Exception as exc:      # strict mode also refuses harmless things
                    if "Multiple definitions in dictionary" in str(exc):
                        return True
    return False


def _same(signed, final, steps: Iterator) -> bool:
    """Walk two graphs of PDF objects side by side.

    Example:
        page with /MediaBox [0 0 595 842] and /MediaBox [0 0 595.00001 842] -> True
        page whose /Contents says "1 200,00" and "9 200,00" -> False
    """
    from pyhanko.pdf_utils import generic

    todo = [("", signed, final)]
    seen = set()
    for _ in steps:
        if not todo:
            return True
        key, old, new = todo.pop()
        if isinstance(old, generic.IndirectObject) and isinstance(new, generic.IndirectObject):
            pair = (old.idnum, old.generation, new.idnum, new.generation, key in _LISTS)
            if pair in seen:
                continue
            seen.add(pair)
        old, new = old.get_object(), new.get_object()

        if isinstance(old, generic.DictionaryObject):
            if type(old) is not type(new):
                return False
            free = _NO_CONTENT.get(old.get("/Type"), set())
            if isinstance(old, generic.StreamObject):
                free = free | _STORAGE
                stored = [(side.encoded_data, side.get("/Filter"), side.get("/DecodeParms")) for side in (old, new)]
                if stored[0] != stored[1] and old.data != new.data:
                    return False
            if key == "/AcroForm" and "/DR" not in new:     # fonts for the fields, dropped once nobody types in them
                free = {"/DR"}
            for name in (set(old) | set(new)) - free:
                default = generic.ArrayObject() if name in _LISTS else generic.NumberObject(0) if name == "/Rotate" else None
                pair = [side.raw_get(name) if name in side else default for side in (old, new)]
                if None in pair:
                    return False
                todo.append((name, *pair))
        elif isinstance(old, generic.ArrayObject):
            if not isinstance(new, generic.ArrayObject) or len(new) < len(old):
                return False
            added = [new.raw_get(i).get_object() for i in range(len(old), len(new))]
            if added and not (key in _LISTS and all(map(_is_hidden_signature, added))):
                return False
            todo += [(key, old.raw_get(i), new.raw_get(i)) for i in range(len(old))]
        elif key in _BOXES and isinstance(old, (int, float, generic.FloatObject)):
            if abs(float(old) - float(new)) > 0.01:
                return False
        elif old != new or isinstance(old, generic.NameObject) != isinstance(new, generic.NameObject):   # /Form == "/Form"
            return False
    return False


def _is_hidden_signature(box) -> bool:
    """True for the box of a signature that takes no place on the page, and runs nothing."""
    left, bottom, right, top = (float(side) for side in box["/Rect"])
    return (box.get("/FT") == "/Sig" and box.get("/Subtype") == "/Widget"
            and (left == right or bottom == top) and not {"/A", "/AA", "/Kids"} & set(box))
