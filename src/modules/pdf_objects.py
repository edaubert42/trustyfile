"""
The objects of a PDF: reading them all, and following their references.

Shared by the checks that look for what a file still holds and no reader shows.
"""

import re

import fitz

# Bounded: a signature is one run of thousands of digits, read again from each one.
_REF_RE = re.compile(r"(?<!\d)(\d{1,8}) \d{1,5} R\b")


def read_objects(doc: fitz.Document) -> list[str]:
    """The source of every object, at its number ("" when it cannot be read)."""
    found = [""]
    for xref in range(1, doc.xref_length()):
        try:
            found.append(doc.xref_object(xref, compressed=True))
        except Exception:  # a broken object is not a leftover
            found.append("")
    return found


def references(source: str) -> list[int]:
    """The object numbers `source` refers to.

    Example:
        >>> references("<</Root 1 0 R/Info 12 0 R/Size 40>>")
        [1, 12]
    """
    return [int(number) for number in _REF_RE.findall(source)]


def reachable(objects: list[str], source: str) -> set[int]:
    """Object numbers a reader can reach from `source` (the trailer, a page...)."""
    seen: set[int] = set()
    todo = references(source)
    while todo:
        xref = todo.pop()
        if xref not in seen and 0 < xref < len(objects):
            seen.add(xref)
            todo += references(objects[xref])
    return seen
