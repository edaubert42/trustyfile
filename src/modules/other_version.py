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
from difflib import SequenceMatcher

import fitz

from src.models import Flag
from src.modules.content import extract_invoice_reference
from src.modules.span_conflict import is_placeholder

logger = logging.getLogger(__name__)

# Two texts are the same page from this share of common words. The versions
# measured share 0.92 or more; two different pages of one document, far less.
SAME_PAGE_MIN = 0.8
# More unlisted pages than this are a batch cut into files (one certificate per
# person, on the same model), not earlier versions of the page.
MAX_EARLIER_PAGES = 2
# Fewer words than this say nothing (a stamp, a page number).
MIN_WORDS = 8
# shortcut: a file can hold any number of leftovers; raise if a real one is missed.
MAX_PAGES, MAX_LEFTOVERS, MAX_WORDS = 30, 20, 2000
MAX_ATTACHMENT_BYTES = 20_000_000

# Bounded: a signature is one run of thousands of digits, read again from each one.
_REF_RE = re.compile(r"(?<!\d)(\d{1,8}) \d{1,5} R\b")
_PAGE_RE = re.compile(r"/Type\s*/(?:Page|Template)\b")
_OBJ_RE = re.compile(rb"(?<!\d)(\d{1,8})\s+\d{1,5}\s+$")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.S)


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


def _grouped(opcodes: list[tuple]) -> list[list[int]]:
    """The pieces that changed, those one common word apart read as one.

    An IBAN is several words, and two IBANs can share one of them.

    Example:
        >>> _grouped([("replace", 0, 1, 0, 1), ("equal", 1, 2, 1, 2), ("replace", 2, 5, 2, 5)])
        [[0, 5, 0, 5]]
    """
    found: list[list[int]] = []
    for kind, a, b, c, d in opcodes:
        if kind == "equal":
            continue
        if found and a - found[-1][1] <= 1:
            found[-1][1], found[-1][3] = b, d
        else:
            found.append([a, b, c, d])
    return found


def _changes(old: list[tuple], shown: list[list[tuple]]) -> tuple[float, list[dict]]:
    """How close `old` is to the closest shown page, and what differs there.

    Args:
        old, shown: words as get_text("words") gives them, `shown` per page.

    Returns:
        (share of common words, [{"page", "bbox", "old", "new"}, ...]), or (0, [])
        when no shown page is the same one.
    """
    best, found = 0.0, []
    before = [w[4] for w in old[:MAX_WORDS]]
    for number, words in enumerate(shown):
        words = words[:MAX_WORDS]
        match = SequenceMatcher(None, before, [w[4] for w in words], autojunk=False)
        if match.quick_ratio() < SAME_PAGE_MIN or match.ratio() < max(SAME_PAGE_MIN, best):
            continue
        best, found = match.ratio(), []
        for a, b, c, d in _grouped(match.get_opcodes()):
            was, now = " ".join(before[a:b]), " ".join(w[4] for w in words[c:d])
            # Text only added (a page number), a blank to fill in, letters whose
            # font is gone, or the same letters cut into other words.
            if (is_placeholder(was) or not was.isprintable()
                    or was.replace(" ", "") == now.replace(" ", "")):
                continue
            box = fitz.Rect()
            for word in words[c:d] or words[max(0, c - 1):c + 1]:
                box |= fitz.Rect(word[:4])
            found.append({"page": number, "bbox": tuple(box), "old": was, "new": now})
    return best, found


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
            for start, end in zip(starts, [*starts[1:], len(raw)]):
                if revisions[bisect(ends, start)] < 2:
                    continue
                stream = _STREAM_RE.search(raw, start, end)
                if not stream:
                    continue
                try:
                    content = zlib.decompressobj().decompress(stream[1], MAX_ATTACHMENT_BYTES)
                except zlib.error:
                    content = stream[1]
                if content.strip() != (doc.xref_stream(xref) or b"").strip():
                    found.append((number, xref, content))
    return found[:MAX_LEFTOVERS]


def _leftovers(doc: fitz.Document, raw: bytes, objects: list[str], revised: bool) -> tuple[list, list]:
    """Words of the pages and of the contents that the file holds and no reader shows.

    Args:
        doc: a copy opened for this, its pages are rewritten.
        revised: the file has normal revisions, which leave contents behind.
    """
    pages, contents = [], []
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
                if _PAGE_RE.search(body) and xref not in shown][:MAX_LEFTOVERS]
    for xref in unlisted:
        keys = {key: doc.xref_get_key(xref, key) for key in ("Contents", "Resources")}
        pages.append(read(0, **{k: v[1] for k, v in keys.items() if v[0] != "null"}))
    if not revised:
        # What an unlisted page draws was read with it.
        known = _reachable(objects, " ".join(objects[xref] for xref in unlisted)) | reachable
        loose = [xref for xref, body in enumerate(objects)
                 if body and xref not in known and "/Subtype" not in body
                 and doc.xref_is_stream(xref) and _writes_text(doc.xref_stream(xref))]
        for xref in loose[:MAX_LEFTOVERS]:
            # Its fonts are those of its page: which one is not known.
            contents += [read(n, Contents=f"{xref} 0 R") for n in range(min(len(shown), 5))]
    for number, xref, content in _other_contents(doc, raw):
        now = doc.xref_stream(xref)
        doc.update_stream(xref, content)
        contents.append(doc[number].get_text("words"))
        doc.update_stream(xref, now)
    return pages, contents


def _attached_pdfs(doc: fitz.Document, raw: bytes, objects: list[str]) -> list[bytes]:
    """PDFs attached to the file, listed or not, or in a ZIP glued to its end."""
    found = [doc.embfile_get(i) for i in range(doc.embfile_count())]
    for xref, body in enumerate(objects):
        if "/EF" in body:
            kind, value = doc.xref_get_key(xref, "EF/F")
            if kind == "xref":
                found.append(doc.xref_stream(int(value.split()[0])) or b"")
    if raw.rfind(b"PK\x05\x06") > raw.rfind(b"%%EOF"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                found += [archive.read(item) for item in archive.infolist()[:MAX_LEFTOVERS]
                          if item.file_size < MAX_ATTACHMENT_BYTES and not item.flag_bits & 1]
        except (zipfile.BadZipFile, NotImplementedError, zlib.error) as error:
            logger.info("Unreadable ZIP at the end of the file: %s", error)
    return [data for data in dict.fromkeys(found) if data[:1024].lstrip().startswith(b"%PDF")]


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
          STRUCT_HIDDEN_PAGE           a page with its own text, no longer listed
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
            attached = _attached_pdfs(doc, raw, objects)
            text = "\n".join(doc[n].get_text() for n in range(len(shown))) if attached else ""
            pages, contents = _leftovers(doc, raw, objects, revised)

        pages = [words for words in pages if len(words) >= MIN_WORDS]
        batch = len(pages) > MAX_EARLIER_PAGES
        changes = next((found for words in ([] if batch else pages) + contents
                        if len(words) >= MIN_WORDS and (found := _changes(words, shown)[1])), None)
        if changes:
            flags.append(_flag("STRUCT_OTHER_PAGE_VERSION",
                               "The file still holds another version of the page, with other values", changes))
        hidden = [words for words in pages if batch or not _changes(words, shown)[0]]
        if hidden:
            flags.append(Flag(
                severity="critical", code="STRUCT_HIDDEN_PAGE",
                message=f"The file holds {len(hidden)} page(s) that the document no longer lists",
                details={"count": len(hidden), "text": " ".join(w[4] for w in hidden[0])[:120]}))

        reference = extract_invoice_reference(text)[0]
        for data in attached if reference else []:
            with fitz.open(stream=data, filetype="pdf") as other:
                if other.needs_pass or extract_invoice_reference(
                        "\n".join(page.get_text() for page in other.pages(0, MAX_PAGES)))[0] != reference:
                    continue
                changes = next((found for page in other.pages(0, MAX_PAGES)
                                if (found := _changes(page.get_text("words"), shown)[1])), None)
            if changes:
                flags.append(_flag("STRUCT_ATTACHED_OTHER_VERSION",
                                   "The PDF attached to this one is the same document with other values", changes))
                break
    except Exception as error:
        logger.error(f"Error looking for other versions of the page: {error}")
    return flags
