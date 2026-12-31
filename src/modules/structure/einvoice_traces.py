"""
An e-invoice whose XML was taken out, or replaced.

A Factur-X invoice holds its amounts twice: on the page and in an attached XML. To
change the page unseen, the XML has to go or to be rewritten. The metadata may then
still announce the file, and the attachment may keep the checksum or the size of the
first one.

Not proof: some tools lose the attached files when they compress a PDF, and one may
rewrite an attachment without its checksum.
"""

import hashlib
import logging
import re
import zlib

import fitz

from src.models import Flag
from src.modules.shared.pdf_objects import reachable, read_objects, references

logger = logging.getLogger(__name__)

# In all the attached files together: 1 MB of a file can hold 1 GB.
MAX_BYTES = 50_000_000

_ANNOUNCED_RE = re.compile(r":DocumentFileName(?:>|\s*=\s*[\"'])([^<\"']{1,200})[<\"']")
# "/EF<</F 5 0 R>>", or "/EF 4 0 R" where object 4 is that dictionary.
_FILES_RE = re.compile(r"/EF\s*(<<[^<>]*>>|\d{1,8} \d{1,5} R)")
# 16 bytes, or their 32 digits written as a text: some honest tools do that.
_CHECKSUM_RE = re.compile(r"/CheckSum\s*[<(]([0-9A-Fa-f]{32})[>)]")
_SIZE_RE = re.compile(r"/Size (\d{1,12})\b(?! \d+ R)")


def _attached_files(doc: fitz.Document) -> list[tuple[bytes, bytes, str] | None]:
    """The files a reader can still open: content, content as stored, /Params.

    None for one that is not read: over the limit, or packed in an unusual way.
    A file taken out of the list stays in the PDF until a full rewrite: left out.
    Where there is a list, /AF alone does not keep a file in it: a Factur-X links
    its XML both ways, and removing the attachment may leave /AF behind.
    """
    catalog = doc.pdf_catalog()
    if doc.xref_get_key(catalog, "Names/EmbeddedFiles")[0] != "null":
        doc.xref_set_key(catalog, "AF", "null")  # in memory only: never saved
    objects = read_objects(doc)
    reached = reachable(objects, doc.xref_object(-1, compressed=True))
    found = {xref for number in reached for files in _FILES_RE.findall(objects[number]) for xref in references(files)}
    found |= {inner for xref in found & reached for inner in references(objects[xref])}
    left, files = MAX_BYTES, []
    for xref in sorted(xref for xref in found if xref in reached and doc.xref_is_stream(xref)):
        params = doc.xref_get_key(xref, "Params")[1]
        if params.endswith(" R"):
            params = "".join(objects[number] for number in references(params) if number < len(objects))
        data = stored = doc.xref_stream_raw(xref) or b""
        packed, how = (doc.xref_get_key(xref, key)[1].strip("[]") for key in ("Filter", "DecodeParms"))
        if packed != "null":
            data = _unpacked(stored, left) if (packed, how) == ("/FlateDecode", "null") else None
        files.append(None if data is None else (data, stored, params))
        left = max(left - len(data or b""), 1)
    return files


def _unpacked(stored: bytes, limit: int) -> bytes | None:
    """The content of a compressed file; None when it is broken or over the limit."""
    unpack = zlib.decompressobj()
    try:
        data = unpack.decompress(stored, limit)
    except zlib.error:
        return None
    return data if unpack.eof else None


def _is_replaced(params: str, data: bytes, stored: bytes) -> bool:
    """The checksum or the size written next to an attached file is not its own.

    Example:
        >>> _is_replaced("<</Size 12>>", b"<a/>", b"<a/>")
        True
    """
    checksum, size = _CHECKSUM_RE.search(params), _SIZE_RE.search(params)
    # Tools also count the compressed bytes, or the letters of the text.
    sizes = {len(data), len(stored), len(data.decode("utf-8", "ignore"))}
    return bool(checksum and checksum[1].lower() not in {hashlib.md5(part).hexdigest() for part in (data, stored)}
                or size and int(size[1]) not in sizes)


def _is_einvoice(data: bytes) -> bool:
    """An XML that speaks of an invoice or an order, in UTF-8 or UTF-16."""
    text = data.replace(b"\x00", b"")
    return (text[:20].lstrip(b"\xef\xbb\xbf\xff\xfe \r\n\t").startswith(b"<")
            and re.search(rb"Invoice|CrossIndustry|CreditNote|Order", text) is not None)


def check_einvoice_traces(pdf_path: str) -> list[Flag]:
    """STRUCT_EINVOICE_XML_MISSING or STRUCT_ATTACHMENT_REPLACED, critical and soft:
    the document leaves GENUINE, no further."""
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass:
                return []
            files = _attached_files(doc)
            names = [name.strip() for name in _ANNOUNCED_RE.findall(doc.get_xml_metadata() or "")]
    except Exception:  # a broken file: the other checks say so
        logger.debug("e-invoice traces: %s could not be read", pdf_path, exc_info=True)
        return []
    replaced = any(file and _is_replaced(file[2], file[0], file[1]) for file in files)
    announced = next(filter(None, names), None)
    if replaced:
        return [Flag(
            severity="critical",
            code="STRUCT_ATTACHMENT_REPLACED",
            message="An attached file does not have the checksum or the size the document gives it",
        )]
    if announced and all(file and not _is_einvoice(file[0]) for file in files):
        return [Flag(
            severity="critical",
            code="STRUCT_EINVOICE_XML_MISSING",
            message=f"The metadata announces an e-invoice file ({announced}), and none is attached",
            details={"announced": announced},
        )]
    return []
