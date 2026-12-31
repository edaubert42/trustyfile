"""When the parts of a file were built: its fonts, its colour profiles, the Adobe toolkit that wrote its XMP."""

import re
import struct
from collections.abc import Iterator
from datetime import datetime, timedelta
from itertools import islice
from urllib.parse import unquote

import fitz

MAX_PARTS = 60
MAX_BYTES = 100_000_000         # all the parts together, once decompressed: a small file can hold gigabytes
_FONT_RE = re.compile(r"/FontFile[23] (\d{1,8}) 0 R")
_FONT_NAME_RE = re.compile(r"/FontName ?/(?:[A-Z]{6}\+)?([^/<>\[\]() ]{1,60})")
_PROFILE_RE = re.compile(r"/(?:ICCBased|DestOutputProfile) (\d{1,8}) 0 R")
# 'Adobe XMP Core 9.1-c001 79.675d0f7, 2023/06/11-19:21:16'
_TOOLKIT_RE = re.compile(r"(Adobe XMP Core [\d.]{1,8})[^\"'<>]{0,40}, (\d{4})/(\d\d)/(\d\d)-")
_FONT_EPOCH = datetime(1904, 1, 1)


def font_date(font: bytes) -> datetime | None:
    """The day a TrueType or OpenType font was last built (its `head` table)."""
    if font[:4] not in (b"\0\1\0\0", b"OTTO", b"true"):
        return None
    for table in range(min(int.from_bytes(font[4:6], "big"), 60)):
        name, _, start, _ = struct.unpack(">4sIII", font[12 + 16 * table:28 + 16 * table])
        if name == b"head":
            return _FONT_EPOCH + timedelta(seconds=struct.unpack(">q", font[start + 28:start + 36])[0])
    return None


def profile_date(profile: bytes) -> datetime | None:
    """The day an ICC colour profile was made (its header)."""
    return datetime(*struct.unpack(">6H", profile[24:36])) if profile[36:40] == b"acsp" else None


def built_dates(doc: fitz.Document, objects: list[str], xmp: str) -> Iterator[tuple[datetime, str, str]]:
    """The date of each part: the date, "font", "colour profile" or "toolkit", its name."""
    fonts = {int(xref): (_FONT_NAME_RE.search(body) or ("", ""))[1] for body in objects if "/FontFile" in body for xref in _FONT_RE.findall(body)}
    profiles = {int(xref): "" for body in objects if "/ICCBased" in body or "/DestOutputProfile" in body for xref in _PROFILE_RE.findall(body)}
    size = 0
    for parts, place, read in ((fonts, "font", font_date), (profiles, "colour profile", profile_date)):
        for xref, name in islice(parts.items(), MAX_PARTS):
            if size > MAX_BYTES:
                break
            try:
                part = doc.xref_stream(xref) or b""
                size += len(part)
                date = read(part)
            except Exception:  # a broken part has no date
                continue
            if date:
                name = unquote(name.replace("#", "%"))      # "Open#20Sans"
                yield date, place, "" if "\ufffd" in name else name     # a name in another encoding than UTF-8
    for name, *day in _TOOLKIT_RE.findall(xmp):
        try:
            yield datetime(*map(int, day)), "toolkit", name
        except ValueError:
            continue
