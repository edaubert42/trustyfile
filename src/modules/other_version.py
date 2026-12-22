"""
Another version of the page, still inside the file (issue #196).

An editor that does not clean up leaves the earlier page behind: a page object
nothing leads to, a page content under a number that was used again, the original
attached or glued to the end. No reader shows it. Each one is put back in the
place of a page, read, and compared with what is shown.

Normal revisions are not looked at here: overlay.py compares them.

Measured on 228 honest documents, 2026-12-22: no flag.
"""

import calendar
import io
import logging
import re
import zipfile
import zlib
from bisect import bisect
from collections import Counter
from collections.abc import Callable
from difflib import SequenceMatcher
from functools import partial

import fitz

from src.models import Flag
from src.modules.content import FRENCH_MONTHS, extract_invoice_reference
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
_MONTHS = "|".join(sorted(map(re.escape, [*FRENCH_MONTHS, *calendar.month_name[1:]]), key=len, reverse=True))
# 12/05/2026, 2026-05-12, 05/2026, 12 mai 2026, May 12, 2026, mai 2026. A year alone is
# not one: a group of an IBAN looks the same.
_DATE_RE = re.compile(
    r"(?<![\d./-])(?:\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}/(?:19|20)\d\d)(?![./-]?\d)"
    rf"|\b(?:\d{{1,2}}(?:er)? )?(?:{_MONTHS}) (?:\d{{1,2}}, )?(?:19|20)\d\d\b", re.IGNORECASE)
_PAGE_RE = re.compile(r"/Type\s*/(?:Page|Template)\b")
# One object with two contents: readers follow the second one.
_TWO_CONTENTS_RE = re.compile(
    rb"/Contents[\s\[]*(\d{1,8})\s+\d{1,5}\s+R(?:(?!endobj).){0,2000}?/Contents\b", re.DOTALL)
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


def _cut_numbers(old: list[tuple], new: list[tuple], opcodes: list[tuple]) -> list[tuple]:
    """The same opcodes, a number that lost or gained its first digits read as replaced.

    "1 200,00" is two words: with or without its "1" it is another value, not a
    text that was only removed or added. A quantity in the column before is far
    from the amount: not its first digits.

    Args:
        old, new: words as get_text("words") gives them.
        opcodes: from SequenceMatcher, on the text of these words.
    """
    def cut(words: list[tuple], start: int, end: int) -> bool:
        """The words start..end finish with the first digits of the word that follows."""
        if start == end or end == len(words):
            return False
        first, rest = words[end - 1], words[end]
        return bool(re.fullmatch(r"\d{1,3}", first[4]) and re.match(r"\d{3}(?!\d)", rest[4])
                    and 0 <= rest[0] - first[2] < (rest[3] - rest[1]) / 2)

    found = []
    for kind, a, b, c, d in opcodes:
        if kind == "delete" and cut(old, a, b) or kind == "insert" and cut(new, c, d):
            # The word that follows is a common one: take it in on both sides.
            kind, b, d = "replace", b + 1, d + 1
        found.append((kind, a, b, c, d))
    return found


def _grouped(opcodes: list[tuple]) -> list[list[int]]:
    """The pieces that changed, those one common word apart read as one.

    An IBAN is several words, and two IBANs can share one of them. A piece where
    words were only removed says no other value: left out.

    Example:
        >>> _grouped([("replace", 0, 1, 0, 1), ("equal", 1, 2, 1, 2), ("replace", 2, 5, 2, 5)])
        [[0, 5, 0, 5]]
        >>> _grouped([("equal", 0, 4, 0, 4), ("delete", 4, 6, 4, 4)])
        []
    """
    found: list[list[int]] = []
    only_removed: list[bool] = []  # one per piece of `found`
    for kind, a, b, c, d in opcodes:
        if kind == "equal":
            continue
        if found and a - found[-1][1] <= 1:
            found[-1][1], found[-1][3] = b, d
            only_removed[-1] = only_removed[-1] and kind == "delete"
        else:
            found.append([a, b, c, d])
            only_removed.append(kind == "delete")
    return [piece for piece, removed in zip(found, only_removed) if not removed]


def _is_name(words: list[str]) -> bool:
    """Every word is a capitalised word without a digit.

    Example:
        >>> _is_name(["Camille", "DUPRE-MOREL"]), _is_name(["1", "200,00"])
        (True, False)
    """
    return bool(words) and all(
        word[0].isupper() and re.sub(r"[-'’.]", "", word).isalpha() for word in words)


def _renamed(before: list[str], now: list[str], opcodes: list[tuple]) -> bool:
    """A name stands where another name was: the page of someone else.

    Read piece by piece, before _grouped joins a name to the number next to it.
    A bank code is written like a name, and changes with a swapped IBAN.
    """
    return any(kind == "replace" and _is_name(before[a:b]) and _is_name(now[c:d])
               and not {"BIC", "SWIFT"} & set(before[max(0, a - 2):a])
               for kind, a, b, c, d in opcodes)


def _other_document(before: list[str], now: list[str], opcodes: list[tuple]) -> bool:
    """The page of someone else, or another one of a series (invoices, payslips).

    A name, the document number or a date stands where another one was.
    """
    if _renamed(before, now, opcodes):
        return True
    was, text = " ".join(before), " ".join(now)
    numbers = extract_invoice_reference(was)[0], extract_invoice_reference(text)[0]
    if all(numbers) and numbers[0] != numbers[1]:
        return True
    dates, others = ([match[0].lower() for match in _DATE_RE.finditer(t)] for t in (was, text))
    return len(dates) == len(others) and dates != others


def _changes(old: list[tuple], shown: list[list[tuple]]) -> tuple[float, list[dict], bool]:
    """How close `old` is to the closest shown page, and what differs there.

    Args:
        old, shown: words as get_text("words") gives them, `shown` per page.

    Returns:
        (share of common words, [{"page", "bbox", "old", "new"}, ...], it is
        another document), or (0, [], False) when no shown page is the same one.
    """
    best, found, other = 0.0, [], False
    old = old[:MAX_WORDS]
    before = [w[4] for w in old]
    for number, words in enumerate(shown):
        words = words[:MAX_WORDS]
        match = SequenceMatcher(None, before, [w[4] for w in words], autojunk=False)
        if match.quick_ratio() < SAME_PAGE_MIN or match.ratio() < max(SAME_PAGE_MIN, best):
            continue
        best, found = match.ratio(), []
        other = _other_document(before, [w[4] for w in words], match.get_opcodes())
        for a, b, c, d in _grouped(_cut_numbers(old, words, match.get_opcodes())):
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
    return best, found, other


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


def _listed_before(raw: bytes) -> set[int]:
    """Page objects that an earlier revision of the file listed."""
    found: set[int] = set()
    ends = [match.end() for match in re.finditer(b"%%EOF", raw)][:-1]
    for end in ends[-MAX_LEFTOVERS:]:
        try:
            with fitz.open(stream=raw[:end], filetype="pdf") as earlier:
                found.update(earlier.page_xref(number) for number in range(len(earlier)))
        except Exception as error:  # the first part of a linearized file, for one
            logger.info("Unreadable earlier revision: %s", error)
    return found


def _leftovers(doc: fitz.Document, raw: bytes, objects: list[str], revised: bool) -> tuple[list, list, list]:
    """Words of the pages, named templates and contents that no reader shows.

    A page listed by an earlier revision was removed by a normal save: left out.

    Args:
        doc: a copy opened for this, its pages are rewritten.
        revised: the file has normal revisions, which leave contents behind.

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
    removed = _listed_before(raw) if revised else set()
    for xref in [xref for xref in unlisted if xref not in removed][:MAX_LEFTOVERS]:
        keys = {key: doc.xref_get_key(xref, key) for key in ("Contents", "Resources")}
        (templates if xref in named else pages).append(
            # A blank page has no content: not the one of the page it is read on.
            read(0, **{k: v[1] for k, v in keys.items() if k == "Contents" or v[0] != "null"}))
    if not revised:
        # What an unlisted page draws was read with it.
        known = _reachable(objects, " ".join(objects[xref] for xref in unlisted)) | reachable
        loose = [xref for xref, body in enumerate(objects)
                 if body and xref not in known and "/Subtype" not in body
                 and doc.xref_is_stream(xref) and _writes_text(doc.xref_stream(xref))]
        named_first = {int(number) for number in _TWO_CONTENTS_RE.findall(raw)}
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


def _attached_pdfs(doc: fitz.Document, raw: bytes, objects: list[str]) -> list[bytes]:
    """PDFs attached to the file, listed or not, or in a ZIP glued to its end."""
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
            attached = _attached_pdfs(doc, raw, objects)
            text = "\n".join(doc[n].get_text() for n in range(len(shown))) if attached else ""
            # The objects of an attached file are not objects of this one. Not at
            # the start: this file can be a revision of the one attached to it.
            for data in attached:
                raw = raw[:1] + raw[1:].replace(data, b" " * len(data))
            pages, templates, contents = _leftovers(doc, raw, objects, revised)

        compared = [(words, *_changes(words, shown)) for words in pages if len(words) >= MIN_WORDS]
        # Another text, or other values: the copy of a shown page says nothing.
        compared = [read for read in compared if read[2] or read[3] or not read[1]]
        batch = len(compared) > MAX_EARLIER_PAGES
        # The page of another document is not an earlier version of this one.
        versions = [] if batch else [found for _, _, found, other in compared if not other]
        versions += [found for _, found, other in (_changes(words, shown) for words in templates)
                     if not other]
        # Of the readings of one content, the closest to a shown page has its fonts.
        drawn = [(own, *max(((words, *_changes(words, shown)) for words in readings), key=lambda read: read[1]))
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
                                    if (found := _changes(page.get_text("words"), shown)[1])), None)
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
