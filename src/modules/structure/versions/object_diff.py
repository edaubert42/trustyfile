"""
What changed between two versions of a PDF, object by object: pages, metadata, and the tool that saved it.
"""

import difflib
import logging
import re

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def _find_page_content_xrefs(doc: fitz.Document) -> dict[int, int]:
    """
    Build a mapping from content stream xref → page number.

    Each page in a PDF has a /Contents key pointing to one or more content
    stream objects. We need this mapping so that when we detect a modified
    content stream, we know which page it belongs to.

    Args:
        doc: An open PyMuPDF document

    Returns:
        Dict mapping xref number → 1-based page number.
        Example: {5: 1, 8: 2} means xref 5 is page 1's content stream.
    """
    content_to_page = {}

    for page_num in range(len(doc)):
        page = doc[page_num]
        # page.xref is the xref of the page object itself
        page_xref = page.xref

        try:
            # Get the page object definition to find /Contents references
            page_obj = doc.xref_object(page_xref)

            # /Contents can be a single reference: /Contents 5 0 R
            # or an array: /Contents [5 0 R 6 0 R]
            # We extract all referenced xref numbers

            # Pattern for single reference: /Contents N 0 R
            single = re.search(r'/Contents\s+(\d+)\s+0\s+R', page_obj)
            if single:
                content_to_page[int(single.group(1))] = page_num + 1

            # Pattern for array: /Contents [ N 0 R M 0 R ... ]
            array_match = re.search(r'/Contents\s*\[([^\]]+)\]', page_obj)
            if array_match:
                for ref in re.finditer(r'(\d+)\s+0\s+R', array_match.group(1)):
                    content_to_page[int(ref.group(1))] = page_num + 1

        except Exception:
            continue

    return content_to_page


def _detect_tool(doc: fitz.Document) -> str:
    """
    Detect the software tool used to create or modify a PDF version.

    We check two sources:
    1. XMP Toolkit (x:xmptk) — reveals the LAST editor that touched the file.
       Adobe Acrobat always writes this even if it doesn't change Producer.
    2. Producer/Creator metadata — the tool that generated the PDF.

    If XMP toolkit is present AND differs from Producer, we show both
    (e.g. "Apache FOP → Adobe Acrobat") to make the editing chain clear.

    Args:
        doc: An open PyMuPDF document

    Returns:
        Human-readable tool name, e.g. "Apache FOP Version 0.95"
        or "Apache FOP Version 0.95 → modified with Adobe Acrobat"
    """
    meta = doc.metadata
    producer = meta.get("producer", "") or ""
    creator = meta.get("creator", "") or ""
    base_tool = producer or creator or "Unknown"

    # Look for XMP toolkit — reveals the real last editor
    xmptk = ""
    try:
        for xref in range(1, doc.xref_length()):
            try:
                obj = doc.xref_object(xref)
                if obj and '/Subtype /XML' in obj:
                    stream = doc.xref_stream(xref)
                    if stream:
                        xmp_text = stream.decode('utf-8', errors='replace')
                        match = re.search(r'x:xmptk="([^"]+)"', xmp_text)
                        if match:
                            xmptk = match.group(1)
                    break
            except Exception:
                continue
    except Exception:
        pass

    if not xmptk:
        return base_tool

    # Check if XMP toolkit reveals a different editor than Producer
    # Map known XMP toolkit signatures to short names
    xmptk_lower = xmptk.lower()
    detected_editor = None
    if "adobe" in xmptk_lower:
        detected_editor = "Adobe Acrobat"
    elif "microsoft" in xmptk_lower:
        detected_editor = "Microsoft Office"
    elif "nitro" in xmptk_lower:
        detected_editor = "Nitro PDF"
    elif "foxit" in xmptk_lower:
        detected_editor = "Foxit PDF Editor"

    if not detected_editor:
        return base_tool

    # If the producer already mentions the same editor, no need to show both
    if detected_editor.split()[0].lower() in (producer or "").lower():
        return base_tool

    return f"{base_tool} → modified with {detected_editor}"


def compare_versions_by_objects(raw_bytes: bytes, eof_positions: list[int]) -> list[dict]:
    """
    Compare individual PDF objects between consecutive versions.

    This is "Approach B" for modification history. Instead of extracting
    full-page text (which fails when editors rewrite all objects), we:

    1. Open version N and version N+1 as separate PDFs
    2. Compare every xref object string between them
    3. For modified content stream objects, extract text and produce a diff

    This catches changes that page-level text extraction misses, because
    we're comparing the raw PDF objects that PyMuPDF decompresses for us.

    Args:
        raw_bytes: The raw bytes of the PDF file
        eof_positions: List of %%EOF positions (from find_eof_positions)

    Returns:
        List of diffs, same format as diff_versions() plus optional object_changes:
        [
            {
                "from_version": 1,
                "to_version": 2,
                "changes": [{"page": 1, "removed": [...], "added": [...]}],
                "object_changes": [
                    {"xref": 5, "page": 1, "type": "content_stream",
                     "removed": [...], "added": [...]},
                ]
            }
        ]
    """
    diffs = []

    for i in range(len(eof_positions) - 1):
        # Truncate raw bytes to get version N and version N+1
        old_bytes = raw_bytes[:eof_positions[i]]
        new_bytes = raw_bytes[:eof_positions[i + 1]]

        try:
            old_doc = fitz.open(stream=old_bytes, filetype="pdf")
        except Exception as e:
            logger.debug(f"Could not open version {i + 1}: {e}")
            # Can't open the old version — skip this pair
            diffs.append({
                "from_version": i + 1,
                "to_version": i + 2,
                "changes": [],
                "object_changes": [],
            })
            continue

        # From here on, old_doc must always be closed — wrap the rest of this
        # iteration in try/finally so any exception or `continue` still closes it.
        try:
            try:
                new_doc = fitz.open(stream=new_bytes, filetype="pdf")
            except Exception as e:
                logger.debug(f"Could not open version {i + 2}: {e}")
                diffs.append({
                    "from_version": i + 1,
                    "to_version": i + 2,
                    "changes": [],
                    "object_changes": [],
                })
                continue

            # new_doc opened successfully — it too must always be closed.
            try:
                _diff_entry = _compare_version_pair(old_doc, new_doc, i)
            finally:
                new_doc.close()
        finally:
            old_doc.close()

        diffs.append(_diff_entry)

    return diffs


def _compare_version_pair(old_doc: fitz.Document, new_doc: fitz.Document, i: int) -> dict:
    """Compare an already-open (old_doc, new_doc) version pair.

    Extracted from compare_versions_by_objects() so the caller can guarantee
    both documents are closed via try/finally regardless of how this returns.
    """
    # Skip linearization stubs: if a version has 0 pages, it's not a
    # real document version — it's just a PDF header/linearization hint.
    # Comparing it would show ALL text as "added", which is meaningless.
    if len(old_doc) == 0 or len(new_doc) == 0:
        logger.debug(
            f"Skipping version pair {i+1}->{i+2}: "
            f"old has {len(old_doc)} pages, new has {len(new_doc)} pages "
            f"(likely a linearization stub)"
        )
        return {
            "from_version": i + 1,
            "to_version": i + 2,
            "changes": [],
            "object_changes": [],
        }

    # =====================================================================
    # Part 1: Page-level text diff using get_text()
    # =====================================================================
    # PyMuPDF's get_text() is much more reliable than parsing raw content
    # streams ourselves. It handles font encoding, kerning, positioning,
    # etc. We use it here because both truncated PDFs opened successfully.
    changes = []
    all_pages = max(len(old_doc), len(new_doc))

    for page_idx in range(all_pages):
        old_text = ""
        new_text = ""

        if page_idx < len(old_doc):
            old_text = old_doc[page_idx].get_text("text").strip()
        if page_idx < len(new_doc):
            new_text = new_doc[page_idx].get_text("text").strip()

        if old_text == new_text:
            continue  # No changes on this page

        # Diff the page text line by line
        # Filter out whitespace-only lines BEFORE diffing.
        # PDF text extraction often has inconsistent blank lines between
        # versions (extra spaces, empty lines). If we include them,
        # the diff shows surrounding unchanged text as "moved", which
        # is noisy. We only want to see lines with real content changes.
        old_lines = [l for l in old_text.splitlines() if l.strip()]
        new_lines = [l for l in new_text.splitlines() if l.strip()]

        # Also normalize whitespace within lines: collapse multiple
        # spaces into one. PDF editors often change internal spacing
        # without changing the visible text (e.g. "Paypal  " vs "Paypal").
        old_normalized = [' '.join(l.split()) for l in old_lines]
        new_normalized = [' '.join(l.split()) for l in new_lines]

        matcher = difflib.SequenceMatcher(None, old_normalized, new_normalized)

        removed = []
        added = []
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == 'equal':
                continue
            elif op == 'delete':
                # Use original lines (not normalized) for display
                removed.extend(old_lines[i1:i2])
            elif op == 'insert':
                added.extend(new_lines[j1:j2])
            elif op == 'replace':
                removed.extend(old_lines[i1:i2])
                added.extend(new_lines[j1:j2])

        if removed or added:
            changes.append({
                "page": page_idx + 1,
                "removed": removed,
                "added": added,
            })

    # =====================================================================
    # Part 2: Object-level change inventory (metadata for detailed view)
    # =====================================================================
    # This tells us WHICH objects were modified (fonts, images, streams...)
    # but we don't use it for the text diff — get_text() handles that above.
    object_changes = []
    content_to_page = _find_page_content_xrefs(new_doc)
    old_content_to_page = _find_page_content_xrefs(old_doc)
    for xref, page in old_content_to_page.items():
        if xref not in content_to_page:
            content_to_page[xref] = page

    max_xref = max(old_doc.xref_length(), new_doc.xref_length())

    for xref in range(1, max_xref):
        try:
            old_obj = old_doc.xref_object(xref) if xref < old_doc.xref_length() else ""
            new_obj = new_doc.xref_object(xref) if xref < new_doc.xref_length() else ""
        except Exception:
            continue

        if old_obj == new_obj:
            continue

        # Classify the modified object
        page_num = content_to_page.get(xref)
        check_str = new_obj or old_obj
        obj_type = "unknown"
        if page_num and ('/Length' in check_str or not check_str):
            obj_type = "content_stream"
        elif '/Font' in check_str:
            obj_type = "font"
        elif '/Image' in check_str or '/XObject' in check_str:
            obj_type = "image"
        elif '/Type /Page' in check_str:
            obj_type = "page_definition"
        elif '/Catalog' in check_str:
            obj_type = "catalog"
        elif '/Info' in check_str:
            obj_type = "metadata"

        object_changes.append({
            "xref": xref,
            "page": page_num,
            "type": obj_type,
        })

    # Detect the tool used for each version before the caller closes both docs
    from_tool = _detect_tool(old_doc)
    to_tool = _detect_tool(new_doc)

    return {
        "from_version": i + 1,
        "to_version": i + 2,
        "from_tool": from_tool,
        "to_tool": to_tool,
        "changes": changes,
        "object_changes": object_changes,
    }
