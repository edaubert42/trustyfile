"""
The objects of a PDF: reading them all, following their references, and where each
version of the file ends.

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


def attachment_info(doc: fitz.Document, index: int) -> dict:
    """What the PDF says of an attached file: its "name", "filename", "size"...

    PyMuPDF raises on a checksum that holds a zero byte, one file in sixteen by
    pure chance: an attached program was then missed. Its name is still readable.

    Example:
        >>> attachment_info(doc, 0)["filename"]      # doctest: +SKIP
        'factur-x.xml'
    """
    try:
        return doc.embfile_info(index)
    except Exception:
        name = doc.embfile_names()[index]
        return {"name": name, "filename": name}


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


# A linearized ("Fast Web View") PDF starts with a linearization dictionary,
# e.g. "<< /Linearized 1 /L 38090 /H [...] /O 5 /E 31000 /N 1 /T 37800 >>".
# The spec puts it in the very first object, so the first 2 KB always hold it.
_LINEARIZED_RE = re.compile(rb"/Linearized\s+[\d.]+")


def is_linearized(raw_bytes: bytes) -> bool:
    """True when the file is linearized ("Fast Web View").

    Example:
        >>> is_linearized(b"%PDF-1.7\n1 0 obj\n<< /Linearized 1 /L 38090 >>")
        True
        >>> is_linearized(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>")
        False
    """
    return bool(_LINEARIZED_RE.search(raw_bytes[:2048]))


def find_eof_positions(raw_bytes: bytes) -> list[int]:
    """
    Find the byte position of every %%EOF marker that closes a PDF version.

    Each %%EOF marks the end of a PDF version. A clean PDF has 1 %%EOF.
    Each incremental update (edit) adds another %%EOF.

    Linearized files are the exception: they carry an extra %%EOF near the
    START of the file, closing the first-page section that lets a browser
    show page 1 before the download ends. That marker is not a version —
    truncating there gives a fragment, not a prior document — so it is
    dropped. Before 2026-11-04 it was counted, and every genuine linearized
    PDF (Acrobat "Fast Web View", many bank and utility documents) was
    reported as "modified once after creation", with a phantom version in
    the history. A linearized file edited afterwards still shows its real
    revisions: linearize + one incremental save = 2 positions.

    We return the position AFTER the %%EOF + newline, so that:
        raw_bytes[:positions[0]] = version 1 (original)
        raw_bytes[:positions[1]] = version 2 (first edit)
        etc.

    Args:
        raw_bytes: The raw bytes of the PDF file

    Returns:
        List of byte positions, one per version.
        Example: [1234, 5678, 9012] means 3 versions.

    Example:
        >>> content = b'%PDF-1.4 ... %%EOF\\n ... edit ... %%EOF\\n'
        >>> positions = find_eof_positions(content)
        >>> len(positions)  # 2 versions
        2
        >>> original = content[:positions[0]]  # First version
    """
    positions = []
    # The %%EOF marker — we search for it as bytes
    marker = b'%%EOF'

    # Start searching from the beginning
    start = 0
    while True:
        # find() returns -1 if not found
        pos = raw_bytes.find(marker, start)
        if pos == -1:
            break  # No more %%EOF markers

        # We want the position AFTER the marker + any trailing newline
        # so that slicing raw_bytes[:end_pos] gives a complete version
        end_pos = pos + len(marker)

        # Skip trailing whitespace/newlines after %%EOF
        # (PDF spec allows \n, \r\n, or \r after %%EOF)
        while end_pos < len(raw_bytes) and raw_bytes[end_pos:end_pos + 1] in (b'\n', b'\r'):
            end_pos += 1

        positions.append(end_pos)

        # Continue searching after this marker
        start = end_pos

    if len(positions) >= 2 and is_linearized(raw_bytes):
        positions = positions[1:]  # the first-page section's marker, not a version

    return positions
