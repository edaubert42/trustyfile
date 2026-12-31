"""
The history of a PDF, for the results page: its versions, and the text that changed from one to the next.
"""

import difflib
import logging

import fitz  # PyMuPDF

from src.modules.shared.pdf_objects import find_eof_positions
from src.modules.structure.versions.object_diff import compare_versions_by_objects

logger = logging.getLogger(__name__)


def extract_text_per_version(raw_bytes: bytes, eof_positions: list[int]) -> list[dict]:
    """
    Extract text from each version of the PDF by truncating at each %%EOF.

    For each version, we:
    1. Slice the raw bytes up to that version's %%EOF
    2. Open the truncated bytes with PyMuPDF
    3. Extract text from every page

    Args:
        raw_bytes: The raw bytes of the PDF file
        eof_positions: List of %%EOF positions (from find_eof_positions)

    Returns:
        List of dicts, one per version:
        [
            {"version": 1, "pages": {"1": "text on page 1", "2": "text on page 2"}},
            {"version": 2, "pages": {"1": "modified text on page 1"}},
        ]

        Returns fewer entries if some versions can't be opened (corrupted truncation).
    """
    versions = []

    for i, end_pos in enumerate(eof_positions):
        version_num = i + 1
        truncated = raw_bytes[:end_pos]

        try:
            # Open the truncated bytes as a PDF
            # fitz.open() accepts a bytes stream with filetype="pdf"
            doc = fitz.open(stream=truncated, filetype="pdf")

            # doc is now open — guarantee it's closed on every path below,
            # including exceptions raised while reading pages.
            try:
                # Skip versions with 0 pages — these are linearization stubs
                # (small PDF headers that don't contain any real content).
                # Comparing them would show ALL text as "added", which is useless.
                if len(doc) == 0:
                    logger.debug(f"Skipping version {version_num}: 0 pages (linearization stub)")
                    continue

                pages_text = {}
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    text = page.get_text("text").strip()
                    pages_text[str(page_num + 1)] = text

                versions.append({
                    "version": version_num,
                    "pages": pages_text,
                })
            finally:
                doc.close()

        except Exception as e:
            # Some truncations may not produce a valid PDF
            # (e.g., the %%EOF might be inside a comment or string)
            # We skip those silently
            logger.debug(f"Could not open version {version_num}: {e}")
            continue

    return versions


def diff_versions(versions: list[dict]) -> list[dict]:
    """
    Compare consecutive versions and produce a human-readable diff.

    For each pair of versions (N, N+1), we compare the text on each page
    and report what changed: added lines, removed lines, modified lines.

    Uses Python's difflib to compute the differences.

    Args:
        versions: List from extract_text_per_version()

    Returns:
        List of diffs:
        [
            {
                "from_version": 1,
                "to_version": 2,
                "changes": [
                    {
                        "page": 1,
                        "removed": ["old line 1", "old line 2"],
                        "added": ["new line 1"],
                    }
                ]
            }
        ]

        Empty list if there's only 1 version (no edits).
    """

    diffs = []

    for i in range(len(versions) - 1):
        old = versions[i]
        new = versions[i + 1]

        changes = []

        # Get all page numbers from both versions
        all_pages = sorted(
            set(old["pages"].keys()) | set(new["pages"].keys()),
            key=lambda p: int(p)
        )

        for page in all_pages:
            old_text = old["pages"].get(page, "")
            new_text = new["pages"].get(page, "")

            if old_text == new_text:
                continue  # No changes on this page

            # Split into lines for difflib
            old_lines = old_text.splitlines()
            new_lines = new_text.splitlines()

            # unified_diff gives us a clear view of what changed
            # We use SequenceMatcher for more control
            matcher = difflib.SequenceMatcher(None, old_lines, new_lines)

            removed = []
            added = []

            for op, i1, i2, j1, j2 in matcher.get_opcodes():
                if op == 'equal':
                    continue  # Lines are the same, skip
                elif op == 'delete':
                    # Lines present in old but not in new
                    removed.extend(old_lines[i1:i2])
                elif op == 'insert':
                    # Lines present in new but not in old
                    added.extend(new_lines[j1:j2])
                elif op == 'replace':
                    # Lines changed from old to new
                    removed.extend(old_lines[i1:i2])
                    added.extend(new_lines[j1:j2])

            if removed or added:
                changes.append({
                    "page": int(page),
                    "removed": removed,
                    "added": added,
                })

        diffs.append({
            "from_version": old["version"],
            "to_version": new["version"],
            "changes": changes,
        })

    return diffs


def get_modification_history(pdf_path: str) -> dict:
    """
    Main function: extract the full modification history of a PDF.

    Combines all the steps:
    1. Read raw bytes
    2. Find %%EOF positions (= versions)
    3. Extract text from each version
    4. Diff consecutive versions

    Args:
        pdf_path: Path to the PDF file

    Returns:
        dict with:
        - version_count: int (number of versions)
        - versions: list of version text data
        - diffs: list of changes between versions
        - error: str if something went wrong

    Example:
        >>> history = get_modification_history("edited_invoice.pdf")
        >>> history["version_count"]
        3
        >>> for diff in history["diffs"]:
        ...     for change in diff["changes"]:
        ...         print(f"Page {change['page']}: removed {change['removed']}")
    """
    try:
        with open(pdf_path, 'rb') as f:
            raw_bytes = f.read()

        # Step 1: Find all versions
        eof_positions = find_eof_positions(raw_bytes)

        if len(eof_positions) <= 1:
            return {
                "version_count": 1,
                "versions": [],
                "diffs": [],
                "message": "No modification history (single version PDF)"
            }

        # Step 2: Try Approach B first (object-level comparison)
        # This works even when editors like Adobe Acrobat rewrite all objects
        approach_b_diffs = []
        try:
            approach_b_diffs = compare_versions_by_objects(raw_bytes, eof_positions)
        except Exception as e:
            logger.debug(f"Approach B (object-level) failed: {e}")

        # Check if Approach B found any text changes
        approach_b_has_text = any(
            diff.get("changes") for diff in approach_b_diffs
        )

        if approach_b_has_text:
            # Approach B found meaningful text diffs — use them
            logger.debug("Using Approach B (object-level comparison) for modification history")
            return {
                "version_count": len(eof_positions),
                "versions": [],  # Not needed when using Approach B
                "diffs": approach_b_diffs,
            }

        # Step 3: Fall back to Approach A (full-page text extraction + diff)
        # This works well for simple cases where truncated PDFs are readable
        logger.debug("Falling back to Approach A (text extraction) for modification history")
        versions = extract_text_per_version(raw_bytes, eof_positions)

        if len(versions) <= 1:
            # Neither approach could extract text — but we still know there are
            # multiple versions. Return Approach B results (may have object_changes
            # even without text diffs)
            if approach_b_diffs:
                return {
                    "version_count": len(eof_positions),
                    "versions": [],
                    "diffs": approach_b_diffs,
                }
            return {
                "version_count": len(eof_positions),
                "versions": [],
                "diffs": [],
                "message": "Multiple versions detected but could not extract text from earlier versions"
            }

        # Approach A text diff
        diffs = diff_versions(versions)

        return {
            "version_count": len(eof_positions),
            "versions": versions,
            "diffs": diffs,
        }

    except Exception as e:
        logger.error(f"Error extracting modification history: {e}")
        return {
            "version_count": 0,
            "versions": [],
            "diffs": [],
            "error": str(e),
        }
