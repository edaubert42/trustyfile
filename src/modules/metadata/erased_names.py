"""
The name of the software, erased or replaced, that an earlier version still holds.

A tool that changes the metadata (exiftool, some web pages) often leaves the
file as it is and adds a new version after it: readers show the last one, the
name of the program that made the file stays in the one before. An honest
person may do it for privacy, so the document is to be checked, not accused.

A name that is only different proves little: some programs write their own when
they save. It counts when exiftool signed a version added since, as it saves nothing else.

Measured on 14,240 honest PDFs of the web, 2026-12-31: 12 names erased and 7
replaced (converters and publishers that sign their files with exiftool).
"""
from pathlib import Path

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.pdf_objects import find_eof_positions

CODE = "META_NAMES_ERASED"
MAX_VERSIONS = 20           # read before the last one, the most recent first
_EXIFTOOL = b"%BeginExifToolUpdate"


def earlier_names(pdf_path: str, producer: str | None, creator: str | None) -> tuple[str, str] | None:
    """Producer and Creator of the last version that named its software, when the file lost one of them.

    Example:
        A file exported by Inkscape, then "exiftool -all=":
            earlier_names(path, None, None) -> ("cairo 1.18.4", "Inkscape 1.4")
        A file with one version, or whose names were only completed -> None
    """
    raw = Path(pdf_path).read_bytes()
    if (producer or creator) and _EXIFTOOL not in raw:
        return None
    # "startxref" closes a real version: a line "%%EOF" added alone does not use up the count
    ends = [end for end in find_eof_positions(raw)[:-1] if b"startxref" in raw[max(0, end - 60):end]]
    for end in reversed(ends[-MAX_VERSIONS:]):
        try:
            with fitz.open(stream=raw[:end], filetype="pdf") as version:
                # Repaired: the cut fell inside an attached file, this is no version of this one
                metadata = {} if version.is_repaired else version.metadata or {}
        except (RuntimeError, ValueError):
            continue
        names = (metadata.get("producer") or "").strip(), (metadata.get("creator") or "").strip()
        if any(names) and _lost(producer, creator, names):
            return names if not (producer or creator) or _EXIFTOOL in raw[end:] else None
    return None


def _lost(producer: str | None, creator: str | None, earlier: tuple[str, str]) -> tuple[str, str] | None:
    """The first name the file no longer gives, creator before producer, and what is there now.

    Example:
        >>> _lost("Acme 2", None, ("cairo 1.18.4", "Inkscape 1.4"))
        ('Inkscape 1.4', '')
        >>> _lost("Acme 2", "Acme Portal", ("Acme 2", "")) is None      # a name was added
        True
    """
    for old, new in ((earlier[1], creator), (earlier[0], producer)):
        new = (new or "").strip()
        if old and old != new:
            return old, new
    return None


def erased_names_flag(producer: str | None, creator: str | None, earlier: tuple[str, str]) -> Flag:
    """The finding: which name the file held, and whether it was erased or replaced.

    Example:
        >>> erased_names_flag(None, None, ("cairo 1.18.4", "Inkscape 1.4")).details["kind"]
        'erased'
    """
    old, new = _lost(producer, creator, earlier)
    return Flag(
        severity="medium", code=CODE,
        message=f"An earlier version of the file names other software: {earlier}",
        details={"kind": "replaced" if new else "erased", "found": old[:60], "declared": new[:60]})
