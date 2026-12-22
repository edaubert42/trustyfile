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

import fitz

from src.models import Flag
from src.modules.pdf_objects import read_objects, references

logger = logging.getLogger(__name__)

_ANNOUNCED_RE = re.compile(r":DocumentFileName(?:>|\s*=\s*[\"'])\s*([^<\"']{1,200}?)\s*[<\"']")
_FILES_RE = re.compile(r"/EF\s*<<([^>]*)>>")
# 16 bytes, or their 32 digits written as a text: some honest tools do that.
_CHECKSUM_RE = re.compile(r"/CheckSum\s*[<(]([0-9A-Fa-f]{32})[>)]")
_SIZE_RE = re.compile(r"/Size (\d{1,12})\b(?! \d+ R)")


def _attached_files(objects: list[str]) -> list[int]:
    """The streams of the attached files, listed by the document or not."""
    found = {xref for body in objects for files in _FILES_RE.findall(body) for xref in references(files)}
    found |= {xref for xref, body in enumerate(objects) if re.search(r"/EmbeddedFile\b", body) and "/Length" in body}
    return sorted(xref for xref in found if xref < len(objects) and objects[xref])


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


def _is_xml(data: bytes) -> bool:
    """The file starts as an XML, in UTF-8 or UTF-16."""
    return data[:20].lstrip(b"\xef\xbb\xbf\xff\xfe\x00 \r\n\t").startswith(b"<")


def check_einvoice_traces(pdf_path: str) -> list[Flag]:
    """STRUCT_EINVOICE_XML_MISSING or STRUCT_ATTACHMENT_REPLACED, critical and soft:
    the document leaves GENUINE, no further."""
    replaced = has_xml = False
    try:
        with fitz.open(pdf_path) as doc:
            if doc.needs_pass:
                return []
            objects = read_objects(doc)
            for xref in _attached_files(objects):
                kind, params = doc.xref_get_key(xref, "Params")
                if kind == "xref":
                    params = "".join(objects[n] for n in references(params) if n < len(objects))
                data = doc.xref_stream(xref) or b""
                has_xml = has_xml or _is_xml(data)
                replaced = replaced or _is_replaced(params, data, doc.xref_stream_raw(xref) or b"")
            announced = _ANNOUNCED_RE.search(doc.get_xml_metadata() or "")
    except Exception:  # a broken file: the other checks say so
        logger.debug("e-invoice traces: %s could not be read", pdf_path, exc_info=True)
        return []
    if replaced:
        return [Flag(
            severity="critical",
            code="STRUCT_ATTACHMENT_REPLACED",
            message="An attached file does not have the checksum or the size the document gives it",
        )]
    if announced and not has_xml:
        return [Flag(
            severity="critical",
            code="STRUCT_EINVOICE_XML_MISSING",
            message=f"The metadata announces an e-invoice file ({announced[1]}), and no XML is attached",
            details={"announced": announced[1]},
        )]
    return []
