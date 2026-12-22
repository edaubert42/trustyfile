"""
Another version of the page, still inside the file (issue #196).

An editor that does not clean up leaves the earlier page behind: a page object
nothing leads to, a page content under a number that was used again, the original
attached or glued to the end. No reader shows it. Each one is put back in the
place of a page, read, and compared with what is shown.

Normal revisions are not looked at here: overlay.py compares them.

Measured on 228 honest documents, 2026-12-22: no flag.
"""

import io
import logging
import re
import zipfile
import zlib
from bisect import bisect
from collections import Counter
from collections.abc import Callable
from functools import partial

import fitz

from src.models import Flag
from src.modules.content import extract_invoice_reference
from src.modules.page_compare import MAX_WORK, page_changes

logger = logging.getLogger(__name__)

# More unlisted pages than this are a batch cut into files (one certificate per
# person, on the same model), not earlier versions of the page.
MAX_EARLIER_PAGES = 2
# Fewer words than this say nothing (a stamp, a page number).
MIN_WORDS = 8
# shortcut: a file can hold any number of leftovers; raise if a real one is missed.
MAX_PAGES, MAX_LEFTOVERS = 30, 20
MAX_ATTACHMENT_BYTES, MAX_CONTENT_BYTES = 20_000_000, 2_000_000

# Bounded: a signature is one run of thousands of digits, read again from each one.
_REF_RE = re.compile(r"(?<!\d)(\d{1,8}) \d{1,5} R\b")
_PAGE_RE = re.compile(r"/Type\s*/(?:Page|Template)\b")
_CONTENTS_RE = re.compile(rb"/Contents[\s\[]*(\d{1,8})\s")
_OBJ_RE = re.compile(rb"(?<!\d)(\d{1,8})\s+\d{1,5}\s+$")


def _objects(doc: fitz.Document) -> list[str]:
    """The source of every object, at its number ("" when it cannot be read)."""
    found = [""]
    for xref in range(1, doc.xref_length()):
        try:
            found.append(doc.xref_object(xref, compressed=True))
        except Exception:  # a broken object is not a leftover
            found.append("")
    return found


def _writes_text(content: bytes | None) -> bool:
    return bool(content) and b"BT" in content and (b"Tj" in content or b"TJ" in content)


def _reachable(objects: list[str], trailer: str) -> set[int]:
    """Object numbers a reader can reach from the trailer."""
    seen: set[int] = set()
    todo = [int(n) for n in _REF_RE.findall(trailer)]
    while todo:
        xref = todo.pop()
        if xref not in seen and 0 < xref < len(objects):
            seen.add(xref)
            todo += [int(n) for n in _REF_RE.findall(objects[xref])]
    return seen


def _other_contents(doc: fitz.Document, raw: bytes) -> list[tuple[int, int, bytes]]:
    """(page, object number, content) of each other definition of a content in use.

    Only when one revision defines the number twice. A normal revision ends with
    %%EOF before the number is used again.
    """
    places: dict[int, list[int]] = {}
    at = raw.find(b"obj")
    while at >= 0:
        # "endobj" has no number before it: no match.
        if match := _OBJ_RE.search(raw, max(0, at - 20), at):
            places.setdefault(int(match[1]), []).append(match.start())
        at = raw.find(b"obj", at + 3)
    if all(len(starts) == 1 for starts in places.values()):
        return []
    ends = [match.start() for match in re.finditer(b"%%EOF", raw)]
    found = []
    for number in range(min(len(doc), MAX_PAGES)):
        for xref in [*doc[number].get_contents(), *(form[0] for form in doc.get_page_xobjects(number))]:
            starts = places.get(xref, [])
            if len(starts) < 2:
                continue
            revisions = Counter(bisect(ends, start) for start in starts)
            shown = (doc.xref_stream(xref) or b"").strip()
            seen = {b"", shown}
            for start, end in zip(starts, [*starts[1:], len(raw)]):
                if len(found) == MAX_LEFTOVERS:
                    return found
                packed = _stream(raw, start, end) if revisions[bisect(ends, start)] > 1 else b""
                if packed in seen:
                    continue
                seen.add(packed)
                try:
                    content = zlib.decompressobj().decompress(packed, MAX_CONTENT_BYTES)
                except zlib.error:
                    content = packed
                if content.strip() != shown:
                    found.append((number, xref, content))
    return found


def _stream(raw: bytes, start: int, end: int) -> bytes:
    """The stream of the object written between start and end, as it is stored."""
    at = raw.find(b"stream", start, end)
    last = raw.find(b"endstream", at + 6, end)
    return raw[at + 6:last].strip(b"\r\n") if 0 <= at < last else b""


def _named_first(raw: bytes) -> set[int]:
    """The first content of the objects that have two /Contents: readers follow the second."""
    found = set()
    for match in _CONTENTS_RE.finditer(raw):
        second = raw.find(b"/Contents", match.end(), match.end() + 2000)
        if second >= 0 and raw.find(b"endobj", match.end(), second) < 0:
            found.add(int(match[1]))
    return found


def _named_templates(doc: fitz.Document, objects: list[str]) -> set[int]:
    """Object numbers of the pages a form keeps by name, to add them on demand."""
    value = doc.xref_get_key(doc.pdf_catalog(), "Names/Templates")[1]
    todo = [int(n) for n in _REF_RE.findall(value)]
    seen: set[int] = set()
    while todo:
        xref = todo.pop()
        if xref not in seen and 0 < xref < len(objects):
            seen.add(xref)
            if not _PAGE_RE.search(objects[xref]):  # a node of the name tree
                todo += [int(n) for n in _REF_RE.findall(objects[xref])]
    return {xref for xref in seen if _PAGE_RE.search(objects[xref])}


def _earlier_revisions(raw: bytes) -> tuple[set[int], set[int]] | None:
    """(page objects listed, objects reached) by the earlier revisions of the file.

    None when there are too many of them to read.
    """
    pages: set[int] = set()
    reached: set[int] = set()
    ends = [match.end() for match in re.finditer(b"%%EOF", raw)][:-1]
    if len(ends) > MAX_LEFTOVERS:
        return None
    for end in ends:
        try:
            with fitz.open(stream=raw[:end], filetype="pdf") as earlier:
                pages.update(earlier.page_xref(number) for number in range(len(earlier)))
                reached |= _reachable(_objects(earlier), earlier.xref_object(-1, compressed=True))
        except Exception as error:  # the first part of a linearized file, for one
            logger.info("Unreadable earlier revision: %s", error)
    return pages, reached


def _leftovers(doc: fitz.Document, raw: bytes, objects: list[str], revised: bool) -> tuple[list, list, list]:
    """Words of the pages, named templates and contents that no reader shows.

    What an earlier revision showed was removed by a normal save: left out.

    Args:
        doc: a copy opened for this, its pages are rewritten.
        revised: the file has normal revisions, which leave pages and contents behind.

    Returns:
        (pages, templates, contents). A content is (own, readings). `own`: a shown
        page names it, by its number or by a second /Contents key. The others are
        read on several pages: their fonts are those of their page, not known.
    """
    pages, templates, contents = [], [], []
    shown = [doc.page_xref(number) for number in range(len(doc))]
    reachable = _reachable(objects, doc.xref_object(-1, compressed=True))

    def read(number: int, **keys: str) -> list[tuple]:
        """The words of a shown page, once some of its keys are replaced."""
        kept = {key: doc.xref_get_key(shown[number], key)[1] for key in keys}
        for key, value in keys.items():
            doc.xref_set_key(shown[number], key, value)
        words = doc[number].get_text("words")
        for key, value in kept.items():
            doc.xref_set_key(shown[number], key, value)
        return words

    unlisted = [xref for xref, body in enumerate(objects)
                if _PAGE_RE.search(body) and xref not in shown]
    named = _named_templates(doc, objects)
    earlier = _earlier_revisions(raw) if revised else (set(), set())
    if earlier:
        listed, reached = earlier
        for xref in [xref for xref in unlisted if xref not in listed][:MAX_LEFTOVERS]:
            keys = {key: doc.xref_get_key(xref, key) for key in ("Contents", "Resources")}
            (templates if xref in named else pages).append(
                # A blank page has no content: not the one of the page it is read on.
                read(0, **{k: v[1] for k, v in keys.items() if k == "Contents" or v[0] != "null"}))
        # What an unlisted page draws was read with it.
        known = _reachable(objects, " ".join(objects[xref] for xref in unlisted)) | reachable | reached
        loose = [xref for xref, body in enumerate(objects)
                 if body and xref not in known and "/Subtype" not in body
                 and doc.xref_is_stream(xref) and _writes_text(doc.xref_stream(xref))]
        named_first = _named_first(raw)
        for xref in loose[:MAX_LEFTOVERS]:
            contents.append((xref in named_first,
                             [read(n, Contents=f"{xref} 0 R") for n in range(min(len(shown), 5))]))
    for number, xref, content in _other_contents(doc, raw):
        now = doc.xref_stream(xref)
        doc.update_stream(xref, content)
        contents.append((True, [doc[number].get_text("words")]))
        doc.update_stream(xref, now)
    return pages, templates, contents


def _readable(reads: list[Callable[[], bytes | None]]) -> list[bytes]:
    """What can be read: one broken attachment must not hide the others."""
    found = []
    for read in reads:
        try:
            found.append(read() or b"")
        except Exception as error:  # zipfile and MuPDF raise many kinds
            logger.info("Unreadable attachment: %s", error)
    return found


def _attachments(doc: fitz.Document, raw: bytes, objects: list[str]) -> list[bytes]:
    """Files attached to this one, listed or not, or in a ZIP glued to its end."""
    reads = []
    try:
        reads += [partial(doc.embfile_get, i) for i in range(doc.embfile_count())]
    except Exception as error:  # a broken list of attachments
        logger.info("Unreadable list of attachments: %s", error)
    for xref, body in enumerate(objects):
        if "/EF" in body:
            kind, value = doc.xref_get_key(xref, "EF/F")
            if kind == "xref":
                reads.append(partial(doc.xref_stream, int(value.split()[0])))
    found = _readable(reads)
    if raw.rfind(b"PK\x05\x06") > raw.rfind(b"%%EOF"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                found += _readable([partial(archive.read, item)
                                    for item in archive.infolist()[:MAX_LEFTOVERS]
                                    if item.file_size < MAX_ATTACHMENT_BYTES and not item.flag_bits & 1])
        except (zipfile.BadZipFile, NotImplementedError) as error:
            logger.info("Unreadable ZIP at the end of the file: %s", error)
    return list(dict.fromkeys(found))


def _flag(code: str, message: str, changes: list[dict]) -> Flag:
    return Flag(severity="critical", code=code, message=message, details={
        "old_value": changes[0]["old"], "new_value": changes[0]["new"], "instances": changes[:20]})


def check_other_versions(pdf_path: str, revised: bool) -> list[Flag]:
    """Compare the page with the other versions of it the file still holds.

    Args:
        pdf_path: Path to the PDF file.
        revised: The file has normal revisions (compared by overlay.py).

    Returns:
        At most one flag of each code, all critical:
          STRUCT_OTHER_PAGE_VERSION    the same page with other values
          STRUCT_HIDDEN_PAGE           a page with its own text, no longer listed,
                                       or the page of another document
          STRUCT_ATTACHED_OTHER_VERSION  the attached PDF has the same document
                                       number and other values
    """
    flags = []
    try:
        with open(pdf_path, "rb") as file:
            raw = file.read()
        with fitz.open(stream=raw, filetype="pdf") as doc:
            if not len(doc) or doc.needs_pass:
                return []
            shown = [doc[n].get_text("words") for n in range(min(len(doc), MAX_PAGES))]
            objects = _objects(doc)
            attachments = _attachments(doc, raw, objects)
            attached = [data for data in attachments if data[:1024].lstrip().startswith(b"%PDF")]
            text = "\n".join(doc[n].get_text() for n in range(len(shown))) if attached else ""
            # The objects of an attached PDF, or of one inside an attached mail or ZIP,
            # are not objects of this file. Not at the start: this file can be a
            # revision of the one attached to it.
            for data in attachments:
                if b" obj" in data:
                    raw = raw[:1] + raw[1:].replace(data, b" " * len(data))
            pages, templates, contents = _leftovers(doc, raw, objects, revised)

        compare = partial(page_changes, shown=shown, budget=[MAX_WORK])
        compared = [(words, *compare(words)) for words in pages if len(words) >= MIN_WORDS]
        # Another text, or other values: the copy of a shown page says nothing.
        compared = [read for read in compared if read[2] or read[3] or not read[1]]
        batch = len(compared) > MAX_EARLIER_PAGES
        # The page of another document is not an earlier version of this one.
        versions = [] if batch else [found for _, _, found, other in compared if not other]
        versions += [found for _, found, other in (compare(words) for words in templates)
                     if not other]
        # Of the readings of one content, the closest to a shown page has its fonts.
        drawn = [(own, *max(((words, *compare(words)) for words in readings), key=lambda read: read[1]))
                 for own, readings in contents]
        # Its own page names it: an earlier version, whatever changed.
        drawn = [(words, found, other and not own) for own, words, _, found, other in drawn
                 if len(words) >= MIN_WORDS]
        versions += [found for _, found, other in drawn if not other]
        changes = next((found for found in versions if found), None)
        if changes:
            flags.append(_flag("STRUCT_OTHER_PAGE_VERSION",
                               "The file still holds another version of the page, with other values", changes))
        hidden = [words for words, ratio, _, other in compared if batch or other or not ratio]
        hidden += [words for words, _, other in drawn if other]
        if hidden:
            flags.append(Flag(
                severity="critical", code="STRUCT_HIDDEN_PAGE",
                message=f"The file holds {len(hidden)} page(s) that the document no longer lists",
                details={"count": len(hidden), "text": " ".join(w[4] for w in hidden[0])[:120]}))

        reference = extract_invoice_reference(text)[0]
        for data in attached if reference else []:
            try:
                with fitz.open(stream=data, filetype="pdf") as other:
                    if other.needs_pass or extract_invoice_reference(
                            "\n".join(page.get_text() for page in other.pages(0, MAX_PAGES)))[0] != reference:
                        continue
                    changes = next((found for page in other.pages(0, MAX_PAGES)
                                    if (found := compare(page.get_text("words"))[1])), None)
            except Exception as error:
                logger.info("Unreadable attached PDF: %s", error)
                continue
            if changes:
                flags.append(_flag("STRUCT_ATTACHED_OTHER_VERSION",
                                   "The PDF attached to this one is the same document with other values", changes))
                break
    except Exception as error:
        logger.error(f"Error looking for other versions of the page: {error}")
    return flags
